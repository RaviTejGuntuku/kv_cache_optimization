"""CPU refusal-to-terminate feedback using production compiler/runtime/masks.

No model weights, retries, output repair, or schema weakening. The selector
refuses closing-token transitions and EOS; the controller takes over only when
no allowed nonterminating transition remains. Native masks reserve completion
space before the limit, rather than injecting EOS after an invalid prefix.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile
import time

from implementation.aot_masks import PreparedMasks, key
from implementation.live_comparison import HoleMasks
from implementation.run_semantic_tasks import compile_schema, exact_json, parse_json, COMPILER, RUNTIME
from implementation.runtime_session import RuntimeSession
from implementation.schema_validation import validator_for


from implementation.completion_control import terminates, select_refusing


class FeedbackMasks(PreparedMasks):
    """Use the sealed production registry, exposing native sessions to the driver."""
    def make_native(self, spec, tokens, decision):
        domain = self.domain(spec)
        prepared = self.specs[key(spec)]
        extra = {}
        if spec['kind'] in ('string', 'number', 'dfa'):
            cap = decision.get('max_value_bytes', prepared['max_value_bytes'])
            if cap > prepared['max_value_bytes']:
                raise RuntimeError('BYTE_BOUND_EXCEEDS_PREPARED_DOMAIN')
            extra['max_value_bytes'] = cap
        if decision.get('excluded_wires'):
            extra['excluded_wires'] = decision['excluded_wires']
        self.serial += 1
        session = 'feedback-' + str(self.serial)
        state = self.client.command(op='start', id=session, domain=domain,
                                    max_tokens=tokens, **extra)
        return session, state


def fill_hole(masks, decision, vocabulary, eos, rng):
    budget = masks.token_allowance(decision)
    (session, state), kind = masks.make_value(decision, budget)
    steps = []
    try:
        while state['status'] == 'pending':
            wire = bytes(state['wire_bytes'])
            allowed = state['allowed']
            selection = select_refusing(allowed, wire, vocabulary, eos, decision, rng)
            token = selection['token']
            steps.append(dict(selection, remaining_tokens=state['remaining_tokens'],
                              allowed_count=len(allowed)))
            state = masks.client.command(op='accept', id=session, token=token,
                                         position=state['position'], generation=state['generation'])
        if state['status'] != 'complete':
            raise RuntimeError('HOLE_COMPLETION_FAILED: ' + str(state))
        wire = bytes(state['wire_bytes']).decode('utf-8')
        answer = parse_json(wire)
        errors = []
        if decision['kind'] not in ('CHOICE', 'PRESENCE', 'COUNT') and 'schema_constraints' in decision:
            errors = [e.message for e in validator_for(decision['schema_constraints']).iter_errors(answer)]
        return dict(path=decision['path'], kind=kind, token_budget=budget,
                    wire=wire, local_errors=errors, steps=steps)
    finally:
        masks.client.command(op='cancel', id=session, generation=state['generation'])


def run_case(case, compiled, vocab_path, vocabulary, eos, seeds, policy):
    records = []
    if compiled['status'] != 'compiled':
        status = ('preparation_failure' if compiled.get('code') in
                  ('RESOURCE_PROFILE_UNAVAILABLE', 'RESOURCE_CAPACITY_UNAVAILABLE', 'NO_INSTANCE_WITHIN_LIMITS','EMPTY_WITHIN_GENERATION_DOMAIN')
                  else 'compiler_rejection')
        return [dict(id=case['id'], status=status, detail=compiled)]
    holes = HoleMasks(vocab_path, None, len(vocabulary), max_value_bytes=policy['max_value_bytes'])
    try:
        try:
            print(f"  {case['id']}: preparing certified masks", flush=True)
            masks = FeedbackMasks(compiled, holes, policy, 2, False)
        except (ValueError, RuntimeError) as error:
            return [dict(id=case['id'], status='preparation_failure', detail=str(error))]
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)/'artifact.json'
            artifact.write_text(exact_json(masks.artifact))
            for seed in seeds:
                print(f"  {case['id']}: seed {seed} starting", flush=True)
                start = time.perf_counter()
                trace = []
                row = dict(id=case['id'], seed=seed, trace=trace, certificate=masks.manifest)
                rng = random.Random(seed)
                try:
                    with RuntimeSession(artifact) as runtime:
                        while True:
                            decision = runtime.receive()
                            if decision['status'] != 'need_input':
                                row['result'] = decision
                                break
                            if len(trace) >= masks.manifest['max_holes']:
                                raise RuntimeError('DERIVED_HOLE_BOUND_EXCEEDED')
                            hole = fill_hole(masks, decision, vocabulary, eos, rng)
                            trace.append(hole)
                            if len(trace) % 25 == 0:
                                print(f"  {case['id']}: seed {seed}, {len(trace)} holes completed", flush=True)
                            if hole['local_errors']:
                                raise RuntimeError('LOCAL_CONSTRAINT_VIOLATION')
                            answer = parse_json(hole['wire'])
                            if decision.get('response_codec') in ('json_number_text','json_object_text','json_value_text'):
                                answer = hole['wire']
                            runtime.send(answer)
                    if row['result']['status'] == 'success':
                        errors = [e.message for e in validator_for(case['schema']).iter_errors(row['result']['value'])]
                        row.update(status='invalid_output' if errors else 'valid_completion', validation_errors=errors)
                    else:
                        row['status'] = 'runtime_failure'
                except (ValueError, RuntimeError, KeyError) as error:
                    row.update(status='execution_failure', detail=str(error))
                row.update(seconds=time.perf_counter()-start,
                           generated_tokens=sum(len(h['steps']) for h in trace),
                           forced_tokens=sum(s['actor']=='runtime' for h in trace for s in h['steps']))
                records.append(row)
                print(f"  {case['id']}: seed {seed} {row['status']}, "
                      f"{len(trace)} holes, {row['generated_tokens']} tokens", flush=True)
    finally:
        holes.close()
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--vocabulary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--ids', nargs='*')
    p.add_argument('--value-bytes', type=int, default=32)
    a = p.parse_args()
    config = json.loads(a.vocabulary.read_text())
    vocabulary = [v.encode() if isinstance(v,str) else bytes(v) for v in config['vocabulary']]
    tasks = json.loads(a.tasks.read_text())
    tasks = tasks if isinstance(tasks,list) else tasks['tasks']
    if a.ids:
        tasks = [t for t in tasks if t['id'] in a.ids]
    policy = dict(max_value_bytes=a.value_bytes, max_items=4, max_properties=4,
                  max_key_bytes=24, max_recursive_calls=8, max_json_depth=3)
    result = dict(policy='termination-refusing-random-v1', model_inference=False,
                  vocabulary_path=str(a.vocabulary), vocabulary_sha256=hashlib.sha256(a.vocabulary.read_bytes()).hexdigest(),
                  compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),
                  runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
                  mask_server_sha256=hashlib.sha256(RUNTIME.with_name('mask-server').read_bytes()).hexdigest(),
                  tasks_sha256=hashlib.sha256(a.tasks.read_bytes()).hexdigest(),
                  limits=policy, seeds=a.seeds, records=[])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)/'schema.json'
        for i, case in enumerate(tasks):
            print(f"[{i+1}/{len(tasks)}] {case['id']}: compiling", flush=True)
            source.write_text(exact_json(case['schema']))
            start = time.perf_counter()
            compiled = compile_schema(source, 'schema',
                dict(significant_digits=6,min_order=-4,max_order=4),
                {k: policy[k] for k in ("max_recursive_calls", "max_value_bytes", "max_items", "max_properties", "max_key_bytes")}, use_cache=False)
            compile_seconds = time.perf_counter()-start
            records = run_case(case, compiled, a.vocabulary, vocabulary, config['eos_id'], range(a.seeds), policy)
            for row in records:
                row['compile_seconds'] = compile_seconds
            result['records'].extend(records)
            a.output.write_text(exact_json(result)+'\n')
            print('  '+', '.join(r['status'] for r in records), flush=True)
    from collections import Counter
    print(dict(Counter(r['status'] for r in result['records'])), flush=True)

if __name__ == '__main__':
    main()
