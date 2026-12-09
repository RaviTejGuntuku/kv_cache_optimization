"""Synthetic four-arm smoke; disjoint from the 960 scheduled cells."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--session-deadline', type=float, required=True)
    p.add_argument('--max-hole-tokens', type=int)
    p.add_argument('--context-headroom-tokens',type=int,default=0)
    a = p.parse_args()
    from implementation.prompt_optimization_tacc import LocalEvaluator
    from implementation.prompt_template_bundle import load_template_bundle
    from implementation.original60_deterministic_comparison import run
    from implementation.headroom_replay import write_immutable
    args = SimpleNamespace(model=a.model, output=a.output, session_deadline=a.session_deadline,
        generation_seconds=120, seed=0, strict_determinism=True, weight_precision='bf16',
        stage='compare', systems=['ours','xgrammar_any_order','llguidance','unconstrained'],
        semantic_scoring='revised60-facts-v1',max_hole_tokens=a.max_hole_tokens,
        context_headroom_tokens=a.context_headroom_tokens)
    a.output.mkdir(parents=True, exist_ok=False)
    task = dict(id='synthetic-schemamason-smoke', input={'kind':'extraction', 'prompt_or_description':'Return the record: color is blue, count is 2.'},
        schema={'type':'object','properties':{'color':{'enum':['red','blue']},
            'count':{'type':'integer','minimum':0,'maximum':3}},
            'required':['color','count'],'additionalProperties':False},
        reference={'color':'blue','count':2})
    from implementation.experiment1_gpu import instruction
    assert instruction(task)
    bundle = load_template_bundle(Path('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json'))
    ev = LocalEvaluator(args)
    try:
        run(ev, [task], bundle)
        rows = {s: json.loads((a.output/'evaluations'/f'{task["id"]}__{s}'/'result.json').read_text()) for s in args.systems}
        checks = {}
        if a.max_hole_tokens:
            cert=rows['ours'].get('generation',{}).get('context_certificate',{})
            checks['token_policy_admitted']=cert.get('hole_budget_unit')=='tokens'
            checks['hole_token_caps']=all(len(c['output_ids'])<=a.max_hole_tokens for c in rows['ours']['calls'])
        prompts = [rows[s]['calls'][0]['input_ids'] for s in args.systems[1:]]
        checks['baseline_prompt_ids_equal'] = all(ids == prompts[0] for ids in prompts)
        checks['all_schema_valid'] = all(r.get('schema_valid') is True for r in rows.values())
        checks['synthetic_facts'] = all(json.loads(r['output']) == task['reference'] for r in rows.values())
        checks['trace_every_output_position'] = all(len(c.get('token_events', [])) == len(c['output_ids']) for r in rows.values() for c in r['calls'])
        checks['direct_timing_windows'] = all('warm_compilation_to_fulfillment_seconds' in r['timing'] and 'cold_generation_with_static_artifact_seconds' in r['timing'] for r in rows.values())
        checks['forced_paths_exercised'] = all(rows[s].get('inserted_tokens', 0) > 0 for s in ('xgrammar_any_order','llguidance'))
        checks['vanilla_zero_mass'] = all(e['removed_mass'] == 0 for c in rows['unconstrained']['calls'] for e in c['token_events'])
        checks['greedy_no_reasoning'] = all(r['decoding']=='greedy' and not r['reasoning'] and not r['sampling']['do_sample'] for r in rows.values())
        checks['scorer_policy'] = all(r['semantic_score']['scoring_policy']=='revised60-facts-v1' for r in rows.values())
        startup = json.loads((a.output/'startup.json').read_text())
        expected = {'torch':'2.9.0+cu128','transformers':'4.57.1','xgrammar':'0.2.8','llguidance':'1.9.1'}
        checks['pinned_software'] = all(startup['versions'][k]==v for k,v in expected.items())
        checks['strict_determinism'] = startup['determinism']['deterministic_algorithms'] and not startup['determinism']['tf32']
        # A small separate synthetic probe measures the incremental trace cost.
        # Both sides retain the same existing GPU-event instrumentation.
        from implementation import resident_experiment as resident
        probe_rows = []
        for index in range(4):
            for traced in ((False, True) if index % 2 == 0 else (True, False)):
                cls = ev.session_type if traced else resident.timed_session_class(ev.backend)
                session = cls(ev.model, ev.tokenizer, ev.model_id, generation_seconds=120, instrument=True)
                session.config.update(resident.sampling_config('greedy'))
                ev.backend.seed_phase(0)
                session.sync()
                before = time.monotonic()
                call = session.generate(prompts[0], 32, phase='final')
                session.sync()
                probe_rows.append(dict(traced=traced, seconds=time.monotonic()-before,
                                       output_ids=call['output_ids']))
                session.cache = session.logits = None
        checks['trace_probe_same_tokens'] = all(r['output_ids']==probe_rows[0]['output_ids'] for r in probe_rows)
        write_immutable(a.output/'trace-overhead.json', dict(probes=probe_rows,
            boundary='same prompt, fresh KV, bounded synthetic generation; both sides use GPU events',
            order='counterbalanced; first pair is warmup; raw timings retained'))
        gate_checks = {k:v for k,v in checks.items() if k != 'synthetic_facts'}
        write_immutable(a.output/'smoke-checks.json', dict(checks=checks, gate_checks=gate_checks, passed=all(gate_checks.values()),
            scope='Synthetic smoke only; no scheduled cell attempted', finished_at=time.time()))
        print(json.dumps(checks), flush=True)
        if not all(gate_checks.values()):
            raise RuntimeError('GPU_SMOKE_GATE_FAILED')
    finally:
        ev.close()


if __name__ == '__main__':
    main()
