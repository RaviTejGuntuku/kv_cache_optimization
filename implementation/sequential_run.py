"""Compile a schema and run one sequential conversation; no repairs or retries."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import time

from implementation.headroom_replay_ours import prepare_ours
from implementation.run_semantic_tasks import exact_json, parse_json


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schema', type=Path, required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--source', type=Path, help='UTF-8 extraction/context source')
    p.add_argument('--output', type=Path, required=True, help='New result file; never overwritten')
    p.add_argument('--model')
    p.add_argument('--revision', help='Pinned model revision; required for generation')
    p.add_argument('--mask-mode', type=int, choices=(0, 1, 2), default=2)
    p.add_argument('--no-mask-mass', action='store_true')
    p.add_argument('--answer-tokens', type=int, default=16384, help='Aggregate answer budget; 0 means context-limited')
    p.add_argument('--request-seconds', type=float, default=600)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--compile-only', action='store_true')
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.answer_tokens < 0 or args.request_seconds <= 0:
        p.error('Token budget must be nonnegative and request seconds positive')
    if not args.compile_only and (not args.model or not args.revision):
        p.error('Generation requires --model and --revision')
    schema = parse_json(args.schema.read_text())
    source = args.source.read_text() if args.source else ''
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve before any model work. An interrupted attempt is never rerun silently.
    with args.output.open('x') as output:
        record = dict(protocol='sequential-holes-v1', mask_mode=args.mask_mode,
                      measure_mass=not args.no_mask_mass, seed=args.seed,
                      model=args.model, revision=args.revision, retries=0,
                      answer_tokens=args.answer_tokens or None, request_seconds=args.request_seconds,
                      schema_sha256=hashlib.sha256(args.schema.read_bytes()).hexdigest(),
                      status='started')
        output.write(exact_json(record)+'\n')
        output.flush()
        session = None
        try:
            prepared = prepare_ours(schema, args.task, args.schema.stem)
            prepared['case']['source'] = source
            record['compilation'] = {k: v for k, v in prepared['compiled'].items() if k != 'artifact'}
            if prepared['compiled']['status'] != 'compiled':
                record['status'] = 'compiler_rejection'
            elif args.compile_only:
                record['status'] = 'compiled'
            else:
                import torch
                import xgrammar
                from transformers import AutoModelForCausalLM, AutoTokenizer
                from benchmarking.grammar_headroom import structured_generation_session as backend
                from implementation.unlimited_session import unlimited_session_class
                from implementation.live_comparison import HoleMasks
                from implementation.headroom_replay import export_vocabulary
                from implementation.sequential_holes import generate_sequential
                if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                    raise RuntimeError('Requires exactly one visible authorized CUDA GPU')
                tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
                model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                    dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 'cuda:0'}).eval()
                session = unlimited_session_class(backend)(model, tokenizer, args.model,
                    time.monotonic()+args.request_seconds, instrument=True)
                session.config.update(do_sample=True, temperature=.6, top_p=.95, top_k=20, min_p=None)
                backend.seed_phase(args.seed)
                with tempfile.TemporaryDirectory() as directory:
                    vocabulary = Path(directory)/'vocabulary.json'
                    info = xgrammar.TokenizerInfo.from_huggingface(tokenizer,
                        vocab_size=model.config.vocab_size, stop_token_ids=list(session.eos))
                    export_vocabulary(info, tokenizer, session.eos, vocabulary)
                    holes = HoleMasks(vocabulary, tokenizer, model.config.vocab_size, max_value_bytes=32768)
                    try:
                        record['generation'] = generate_sequential(session, prepared, holes,
                            final_budget=args.answer_tokens or None, mask_mode=args.mask_mode,
                            measure_mass=not args.no_mask_mass)
                        record['status'] = record['generation']['result']['status']
                    finally:
                        holes.close()
        except Exception as error:
            record.update(status=getattr(error, 'status', 'runtime_failure'),
                          error_type=type(error).__name__, error=str(error))
        finally:
            if session is not None:
                record.update(calls=session.calls, work=session.counters)
            output.seek(0)
            output.write(exact_json(record)+'\n')
            output.truncate()
    print(exact_json(dict(status=record['status'], output=str(args.output))))


if __name__ == '__main__':
    main()
