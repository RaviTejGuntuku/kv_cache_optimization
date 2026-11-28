"""Measure baseline schema translation, separately from decoding and conformance.

Run after audit_headroom_compilation; each backend gets the identical source bytes.
Timeouts are measurement limits, not declarations that a schema is unsupported.
"""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def translate(system, path, tokenizer_path=None):
    schema = Path(path).read_text()
    if tokenizer_path:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    if system.startswith('xgrammar'):
        import xgrammar
        if tokenizer_path:
            info = xgrammar.TokenizerInfo.from_huggingface(
                tokenizer, vocab_size=len(tokenizer), stop_token_ids=[tokenizer.eos_token_id])
            compiler = xgrammar.GrammarCompiler(info, max_threads=1, cache_enabled=False)
            compiler.compile_json_schema(schema, strict_mode=False, any_order=system.endswith('any'))
        else:
            xgrammar.Grammar.from_json_schema(
                schema, strict_mode=False, any_order=system.endswith('any'))
    else:
        import llguidance
        grammar = llguidance.LLMatcher.grammar_from_json_schema(
            schema, defaults='{"lenient":false,"coerce_one_of":false}')
        if tokenizer_path:
            import llguidance.hf
            info = llguidance.hf.from_tokenizer(tokenizer, n_vocab=len(tokenizer), eos_token=tokenizer.eos_token_id)
            matcher = llguidance.LLMatcher(info, grammar)
            print(json.dumps(dict(warnings=matcher.get_grammar_warnings())))
            if matcher.is_error():
                raise ValueError(matcher.get_error())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--tokenizer', type=Path, help='Also construct the tokenizer-specific grammar/matcher on CPU')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a fresh output directory')
    rows = [json.loads(line) for line in (args.compiler_audit/'results.jsonl').read_text().splitlines()]
    args.output.mkdir(parents=True)
    metadata = dict(scope='Schema translation only; no token masks or model generation',
                    compiler_audit=str(args.compiler_audit),
                    versions={s: version(s) for s in ['xgrammar', 'llguidance']},
                    timeout_seconds=args.timeout,
                    timing_scope='Fresh Python process including imports and schema translation; not isolated compilation latency',
                    xgrammar_options=dict(strict_mode=False, any_whitespace=True),
                    llguidance_options=dict(lenient=False, coerce_one_of=False),
                    unconstrained='Not applicable: unconstrained decoding has no schema compiler',
                    warning='Translation success does not establish constraint enforcement')
    if args.tokenizer:
        metadata.update(scope='Tokenizer-specific grammar/matcher construction; no model generation',
                        tokenizer=str(args.tokenizer), tokenizer_hashes={
                            name: hashlib.sha256((args.tokenizer/name).read_bytes()).hexdigest()
                            for name in ['tokenizer.json', 'tokenizer_config.json']})
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    counts = {}
    with (args.output/'results.jsonl').open('w') as output:
        for system in ['xgrammar-fixed', 'xgrammar-any', 'llguidance']:
            counts[system] = Counter()
            for index, row in enumerate(rows):
                schema = ROOT/row['schema_path']
                assert hashlib.sha256(schema.read_bytes()).hexdigest() == row['schema_sha256']
                start = time.perf_counter()
                try:
                    process = subprocess.run(
                        [sys.executable, '-m', 'implementation.audit_headroom_baselines',
                         '--worker', system, str(schema)] + ([str(args.tokenizer)] if args.tokenizer else []), capture_output=True,
                        text=True, timeout=args.timeout)
                    status = ('constructed' if args.tokenizer else 'translated') if process.returncode == 0 else 'backend_error'
                    diagnostic = process.stderr + process.stdout
                except subprocess.TimeoutExpired:
                    status, diagnostic = 'timeout', 'Measurement time limit exceeded'
                result = dict(id=row['id'], schema_sha256=row['schema_sha256'], system=system,
                              status=status, elapsed_seconds=time.perf_counter()-start,
                              diagnostic=diagnostic, our_compiler_result=row['compiler_result'])
                output.write(json.dumps(result)+'\n')
                output.flush()
                counts[system][status] += 1
                print(f'{system} {index+1}/{len(rows)} {row["id"]}: {status}', flush=True)
    (args.output/'summary.json').write_text(json.dumps(counts, indent=2)+'\n')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        translate(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        main()
