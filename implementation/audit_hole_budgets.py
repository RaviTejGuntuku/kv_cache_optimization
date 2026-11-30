"""Audit declared value-wire limits with production preparation/context admission.

This is an admission audit, not an adversarial completion or semantic-quality test.
Each policy is explicit; schemas and collection/key/recursion limits are unchanged.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from implementation.adversarial_context60 import MODELS, POLICY, VOCAB_ROOT, immutable
from implementation.context_admission import ContextAdmissionError
from implementation import feature60_experiment as feature
from implementation import resident_experiment as resident
from implementation.prepared_schema import PreparedSchema
from implementation.prompt_model_catalog import pinned_revision


def summarize_certificate(certificate):
    fields = ('status', 'required_context_tokens', 'context_limit', 'initial_prefix_tokens',
              'maximum_holes', 'maximum_path_tokens', 'maximum_independent_hole_tokens')
    result = {k: certificate[k] for k in fields}
    holes = certificate.get('per_hole_bounds', [])
    result['largest_hole'] = max(holes, key=lambda h: h['question_tokens'] + h['answer_tokens'], default=None)
    return result


def reference_sizes(value, path=''):
    """Diagnostic sizes only: schema-specific bounds can override policy defaults."""
    from implementation.run_semantic_tasks import exact_json
    if isinstance(value, dict):
        return [r for k,v in value.items() for r in reference_sizes(v,path+'/'+str(k))]
    if isinstance(value, list):
        return [r for i,v in enumerate(value) for r in reference_sizes(v,path+'/'+str(i))]
    return [dict(path=path, wire_bytes=len(exact_json(value).encode()))]


def audit_task(task, tokenizer, model, window, vocab_path, vocab_size, limit):
    policy = dict(POLICY, max_value_bytes=limit)
    handle = None
    started = time.monotonic()
    row = dict(id=task['id'], policy=policy, reference_scalars_over_default=[r for r in reference_sizes(task.get('reference')) if r['wire_bytes'] > limit], reference_size_note='Size diagnostic only; schema minimum/maximum and finite domains may override this default. Not a reachability proof.')
    try:
        handle = PreparedSchema.prepare(task['schema'], vocab_path, tokenizer, vocab_size,
            completion_policy=policy, mask_mode=2, measure_mass=False)
        row['prepare_seconds'] = time.monotonic() - started
        try:
            certificate = handle.preflight_context(resident.instruction(task), context_limit=window,
                mode='independent', model_id=model, schema_context='omit')
            row['status'] = 'admitted'
        except ContextAdmissionError as error:
            certificate = error.certificate
            row['status'] = 'execution_configuration_rejected'
        row['certificate'] = summarize_certificate(certificate)
    except Exception as error:
        row.update(status='preparation_failure', error=repr(error))
    finally:
        if handle is not None:
            handle.close()
    row['seconds'] = time.monotonic() - started
    return row


def reference_reachability(task, limit):
    """Native constructor replay; references never enter a model prompt."""
    import tempfile
    from implementation.completion_certificate import certify_artifact
    from implementation.sequential_run import prepare_strict_source
    from implementation.runtime_session import RuntimeSession
    from implementation.run_semantic_tasks import exact_json, parse_final
    from implementation.probe_generation import lookup, MISSING, steer, canonical_wire, numeric_probe_wire, equal
    from implementation.schema_validation import validator_for
    task = {**task, 'reference': parse_final(exact_json(task['reference']))}
    policy = dict(POLICY, max_value_bytes=limit)
    prepared = prepare_strict_source(task['schema'], '', completion_policy=policy)
    if prepared['compiled']['status'] != 'compiled':
        return dict(id=task['id'], status='preparation_failure', error=prepared['compiled'])
    artifact = certify_artifact(prepared['compiled']['artifact'], policy)['artifact']
    count = 0
    last_path = None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'plan.json'
        path.write_text(exact_json(artifact))
        with RuntimeSession(path, semantic=True) as runtime:
            while True:
                request = runtime.receive()
                if request['status'] != 'need_input':
                    result = request
                    break
                last_path = request['path']
                if request.get('local_frontier'):
                    target = lookup(task['reference'], last_path)
                    answer = exact_json({'missing': True}) if target is MISSING else canonical_wire(target)
                else:
                    target = steer(task['reference'], request)
                    wire = numeric_probe_wire(target,request) if request.get('response_codec') == 'json_number_text' else canonical_wire(target) if 'excluded_wires' in request else exact_json(target)
                    answer = wire if request.get('response_codec') in ('json_number_text','json_object_text','json_value_text') else target
                runtime.send(answer)
                count += 1
    reached = result['status'] == 'success' and equal(result.get('value'), task['reference'])
    valid = result['status'] == 'success' and validator_for(task['schema']).is_valid(result.get('value'))
    return dict(id=task['id'], status='reference_reachable' if reached and valid else 'reference_not_reached',
        reference_equal=reached, schema_valid=valid, holes=count, last_path=last_path,
        runtime_status=result['status'], error=result.get('code'), message=result.get('message'),
        scope='Native constructor replay only; tokenizer mask reachability is not tested.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', default=','.join(MODELS))
    parser.add_argument('--limits', default='256,128,512,1024')
    parser.add_argument('--ids')
    parser.add_argument('--reference-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer, AutoConfig
    tasks = feature.selected_tasks(ids=args.ids)
    models = args.models.split(',')
    limits = [int(s) for s in args.limits.split(',')]
    if args.reference_only:
        for limit in limits:
            for task in tasks:
                target = args.output/'references'/str(limit)/(task['id']+'.json')
                if target.exists():
                    row = json.loads(target.read_text())
                else:
                    try:
                        row = reference_reachability(task, limit)
                    except Exception as error:
                        row = dict(id=task['id'], status='reference_probe_error', error=repr(error))
                    immutable(target, row)
                print('REFERENCE',limit,task['id'],row['status'],flush=True)
        return
    manifest = dict(protocol='hole-budget-admission-v1', task_ids=[t['id'] for t in tasks],
        task_manifest_sha256=feature.TASK_SHA, models=models, value_wire_limits=limits,
        base_policy=POLICY, context_mode='independent', schema_context='omit',
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Admission only. No generated output, adversarial success or semantic-quality claim.')
    path = args.output/'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError('IMMUTABLE_AUDIT_CONFIGURATION_CHANGED')
    else:
        immutable(path, manifest)
    for tag in models:
        model = MODELS[tag]
        tokenizer = AutoTokenizer.from_pretrained(model, revision=pinned_revision(model), local_files_only=True)
        config = AutoConfig.from_pretrained(model, revision=pinned_revision(model), local_files_only=True)
        vocab_path = VOCAB_ROOT/tag/'vocabulary.json'
        vocab_size = len(json.loads(vocab_path.read_text())['vocabulary'])
        for limit in limits:
            outcomes = Counter()
            for index, task in enumerate(tasks):
                target = args.output/tag/str(limit)/(task['id']+'.json')
                if target.exists():
                    row = json.loads(target.read_text())
                else:
                    row = audit_task(task, tokenizer, model, config.max_position_embeddings,
                        vocab_path, vocab_size, limit)
                    immutable(target, row)
                outcomes[row['status']] += 1
                print(tag, limit, index+1, len(tasks), task['id'], row['status'],
                      row.get('certificate', {}).get('required_context_tokens'), flush=True)
            print('SUMMARY', tag, limit, dict(outcomes), flush=True)


if __name__ == '__main__':
    main()
