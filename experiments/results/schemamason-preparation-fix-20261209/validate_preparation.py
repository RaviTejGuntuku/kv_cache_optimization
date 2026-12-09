"""GPU-host CPU preparation check; raw evidence only, no analysis on the pod."""
import argparse
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--expected', type=Path, required=True)
    args = parser.parse_args()
    while not (args.results / 'smoke/smoke-checks.json').exists():
        if (args.results / 'worker.exit.json').exists():
            raise RuntimeError('Worker exited before smoke passed')
        time.sleep(5)
    assert json.loads((args.results / 'smoke/smoke-checks.json').read_text())['passed']
    from transformers import AutoTokenizer, AutoConfig
    from implementation.prepared_schema import PreparedSchema
    from implementation.prompt_model_catalog import PINS
    from implementation.context_admission import ContextAdmissionError
    from implementation.prompt_template_bundle import load_template_bundle
    from implementation.experiment1_gpu import instruction
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=PINS[args.model], local_files_only=True)
    config = AutoConfig.from_pretrained(args.model, revision=PINS[args.model], local_files_only=True)
    tasks = json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())
    tasks = tasks if isinstance(tasks, list) else tasks['tasks']
    expected = json.loads(args.expected.read_text())
    bundle = load_template_bundle(Path('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json'))
    rows = []
    for task_id, reference in expected.items():
        task = next(t for t in tasks if t['id'] == task_id)
        started = time.perf_counter()
        handle = PreparedSchema.prepare(task['schema'], args.results / 'smoke/vocabulary.json',
            tokenizer, config.vocab_size, max_hole_tokens=4096, context_headroom_tokens=8)
        seconds = time.perf_counter() - started
        try:
            try:
                certificate = handle.preflight_context(instruction(task), context_limit=config.max_position_embeddings,
                    mode='preserve', model_id=args.model, template_bundle=bundle)
                admitted = True
            except ContextAdmissionError as error:
                certificate, admitted = error.certificate, False
            assert certificate['hole_budget_unit'] == 'tokens'
            assert certificate['required_context_tokens'] == reference['required_context_tokens']
            assert admitted == reference['admitted']
            rows.append(dict(id=task_id, prepare_seconds=seconds, admitted=admitted,
                             certificate=certificate, timings=handle.timings))
            print(task_id, seconds, admitted, 'TOKEN_BOUND_MATCH', flush=True)
        finally:
            handle.close()
    # Benchmark release criterion only: never turn slow preparation into an
    # admission refusal or change the compiler's supported language.
    passed = all(row['prepare_seconds'] < 120 for row in rows)
    with (args.results / 'preparation-pilot.json').open('x') as output:
        json.dump(dict(passed=passed, model=args.model, rows=rows,
                       release_max_prepare_seconds=120), output)
    if not passed:
        raise RuntimeError('Preparation performance release gate failed')


if __name__ == '__main__':
    main()
