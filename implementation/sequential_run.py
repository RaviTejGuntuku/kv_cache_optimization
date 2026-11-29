"""Compile a schema and run one sequential conversation; no repairs or retries."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import time

from implementation.headroom_replay_ours import prepare_ours, NUMERIC_PROFILE
from implementation.run_semantic_tasks import compile_schema, exact_json, parse_json
from implementation.completion_certificate import (
    DEFAULT_POLICY, CompletionUncertified, bound_schema, certify_artifact, policy_values,
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schema', type=Path, required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--source', type=Path, help='UTF-8 extraction/context source')
    p.add_argument('--output', type=Path, required=True, help='New result file; never overwritten')
    p.add_argument('--model')
    p.add_argument('--revision', help='Pinned model revision; required for generation')
    p.add_argument('--mask-mode', type=int, choices=(0, 1, 2), default=2)
    p.add_argument('--reasoning', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--reasoning-tokens', type=int, default=None, help='Optional per-hole reasoning cap; default uses context/time limits')
    p.add_argument('--no-mask-mass', action='store_true')
    p.add_argument('--legacy-budgets', action='store_true', help='Opt out of strict AOT completion preparation')
    p.add_argument('--answer-tokens', type=int, default=None,
                   help='Legacy aggregate budget (default 16384); strict mode accepts only 0 or omission')
    p.add_argument('--request-seconds', type=float, default=600)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--compile-only', action='store_true')
    return p


def prepare_strict_source(schema, instruction, task_id='sequential', *, completion_policy=None):
    """Compile unchanged source without a document-budget filter on alternatives.

    Keep the original schema for prompts and final validation. Static certification
    alone does not claim tokenizer reachability; generation links masks separately.
    """
    # Local completion defaults are applied after schema normalization, never
    # injected into predicates or other nonmonotone schema positions.
    policy = policy_values(completion_policy)
    effective = bound_schema(schema, policy)
    case = dict(id=task_id, schema=schema, task=instruction, source='',
                effective_generation_schema=effective, max_output_bytes=None,
                numeric_profile=dict(NUMERIC_PROFILE),
                generation_limits={key: policy[key] for key in
                                   ('max_recursive_calls', 'max_value_bytes', 'max_items',
                                    'max_properties', 'max_key_bytes')})
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'schema.json'
        path.write_text(exact_json(effective))
        compiled = compile_schema(path, 'schema', case['numeric_profile'],
                                  case['generation_limits'], use_cache=False)
    prepared = dict(case=case, compiled=compiled)
    if compiled['status'] == 'compiled':
        try:
            if compiled.get('compilation_limit_failures'):
                raise CompletionUncertified('Compiler discarded alternatives at its implementation ceiling')
            certification = certify_artifact(compiled['artifact'], policy)
            prepared['completion_certificate'] = certification['certificate']
            case['max_output_bytes'] = certification['certificate']['max_document_bytes']
        except CompletionUncertified as error:
            prepared['preparation_error'] = dict(status='error', code=error.code, path=error.path,
                                                message=str(error), phase='static_completion_certification')
    prepared['compile_seconds'] = time.perf_counter() - started
    return prepared


def main():
    p = parser()
    args = p.parse_args()
    if args.reasoning_tokens is not None and args.reasoning_tokens <= 0:
        p.error('Reasoning token budget must be positive')
    if (args.answer_tokens is not None and args.answer_tokens < 0) or args.request_seconds <= 0:
        p.error('Token budget must be nonnegative and request seconds positive')
    if not args.legacy_budgets and args.answer_tokens not in (None, 0):
        p.error('Strict completion has no aggregate answer budget; omit --answer-tokens or use --legacy-budgets')
    answer_tokens = ((16384 if args.answer_tokens is None else args.answer_tokens) or None) if args.legacy_budgets else None
    if not args.compile_only and (not args.model or not args.revision):
        p.error('Generation requires --model and --revision')
    schema = parse_json(args.schema.read_text())
    source = args.source.read_text() if args.source else ''
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve before any model work. An interrupted attempt is never rerun silently.
    with args.output.open('x') as output:
        record = dict(protocol='sequential-holes-v1', mask_mode=args.mask_mode,
                      measure_mass=not args.no_mask_mass, seed=args.seed,
                      reasoning_enabled=args.reasoning, reasoning_tokens=args.reasoning_tokens,
                      model=args.model, revision=args.revision, retries=0,
                      answer_tokens=answer_tokens, request_seconds=args.request_seconds,
                      strict_preparation=not args.legacy_budgets,
                      completion_policy=None if args.legacy_budgets else dict(DEFAULT_POLICY),
                      schema_sha256=hashlib.sha256(args.schema.read_bytes()).hexdigest(),
                      status='started')
        output.write(exact_json(record)+'\n')
        output.flush()
        session = None
        try:
            prepare = prepare_ours if args.legacy_budgets else prepare_strict_source
            prepared = prepare(schema, args.task, args.schema.stem)
            prepared['case']['source'] = source
            if not args.legacy_budgets:
                record['effective_generation_schema'] = prepared['case']['effective_generation_schema']
                record['completion_certificate'] = prepared.get('completion_certificate')
                record['tokenizer_linked'] = False
            record['compilation'] = {k: v for k, v in prepared['compiled'].items() if k != 'artifact'}
            if prepared['compiled']['status'] != 'compiled':
                record['status'] = ('preparation_failure' if prepared['compiled'].get('code') in ('RESOURCE_PROFILE_UNAVAILABLE', 'RESOURCE_CAPACITY_UNAVAILABLE', 'NO_INSTANCE_WITHIN_LIMITS', 'EMPTY_WITHIN_GENERATION_DOMAIN')
                                    else 'compiler_rejection')
            elif prepared.get('preparation_error'):
                record['status'] = 'preparation_failure'
                record['preparation_error'] = prepared['preparation_error']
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
                            final_budget=answer_tokens, mask_mode=args.mask_mode,
                            measure_mass=not args.no_mask_mass, strict=not args.legacy_budgets,
                            reasoning=args.reasoning, reasoning_budget=args.reasoning_tokens)
                        if not args.legacy_budgets:
                            record['tokenizer_linked'] = record['generation'].get('completion_manifest') is not None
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
