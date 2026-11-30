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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', default=','.join(MODELS))
    parser.add_argument('--limits', default='256,128,512,1024')
    parser.add_argument('--ids')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer, AutoConfig
    tasks = feature.selected_tasks(ids=args.ids)
    models = args.models.split(',')
    limits = [int(s) for s in args.limits.split(',')]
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
