"""Compare final-output acceptance through both engines' real Qwen token masks on CPU."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from .audit_xgrammar_schema_stress import SPEC, rewrite_backreferences
from .schema_stress_protocol import compiler_schema


AUDIT = Path('experiments/results/20261109__xgrammar_schema_audit')
MODEL = 'Qwen/Qwen3-8B'
REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'


def candidates(task_id):
    variant = 'finite-backreference' if task_id == 'benchmark-stress-38' else 'raw'
    row = json.loads((AUDIT / (task_id + '__' + variant + '.json')).read_text())
    probes = row['probes']
    trivial = json.loads((AUDIT / 'trivial_value_checks.json').read_text())
    probes += next(r['probes'] for r in trivial if r['task_id'] == task_id)
    for item in probes:
        texts = list(dict.fromkeys([item['text']] + (
            [item['schema_order']['text']] if 'schema_order' in item else [])))
        yield dict(label=item['label'], oracle_valid=item['oracle_valid'],
                   oracle_keywords=item['oracle_keywords'], texts=texts)


def xgrammar_replay(compiled, tokens, vocab_size):
    import xgrammar as xgr
    matcher = xgr.GrammarMatcher(compiled)
    mask = xgr.allocate_token_bitmask(1, vocab_size)
    for offset, token in enumerate(tokens):
        matcher.fill_next_token_bitmask(mask)
        if not ((int(mask[0, token // 32].item()) >> (token % 32)) & 1):
            return dict(accepted=False, blocked_token_offset=offset, blocked_token_id=token)
        if not matcher.accept_token(token):
            raise AssertionError('XGrammar mask and matcher disagree')
    return dict(accepted=True)


def llguidance_replay(tokenizer, grammar, tokens):
    import llguidance
    matcher = llguidance.LLMatcher(tokenizer, grammar)
    for offset, token in enumerate(tokens):
        bias = matcher.compute_logit_bias()
        if matcher.is_error():
            raise RuntimeError(matcher.get_error())
        if bias[token] != 200:
            return dict(accepted=False, blocked_token_offset=offset, blocked_token_id=token)
        matcher.consume_token(token)
        if matcher.is_error():
            raise AssertionError('llguidance mask and matcher disagree: ' + matcher.get_error())
    if not matcher.is_stopped():
        raise AssertionError('llguidance did not stop after EOS')
    return dict(accepted=True)


def main():
    import llguidance
    import llguidance.hf
    import xgrammar as xgr
    from transformers import AutoConfig, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tasks', help='Comma-separated IDs for a smoke test')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    eos = tokenizer.eos_token_id
    lltokenizer = llguidance.hf.from_tokenizer(tokenizer, n_vocab=config.vocab_size, eos_token=eos)
    xinfo = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=config.vocab_size,
                                            stop_token_ids=[eos])
    xcompiler = xgr.GrammarCompiler(xinfo, max_threads=1, cache_enabled=False)
    tasks = json.loads((SPEC / 'tasks.json').read_text())
    if args.tasks:
        tasks = [t for t in tasks if t['task_id'] in args.tasks.split(',')]
    metadata = dict(model=MODEL, revision=REVISION, vocab_size=config.vocab_size, gpu_used=False,
                    xgrammar=importlib.metadata.version('xgrammar'),
                    llguidance=importlib.metadata.version('llguidance'),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    schema_policy='format annotations removed; finite literal backreferences expanded identically',
                    xgrammar_options=dict(strict_mode=False, any_order=False),
                    llguidance_strict_options=dict(lenient=False, coerce_one_of=False),
                    llguidance_relaxed_options=dict(lenient=True, coerce_one_of=True))
    (args.output / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    for task in tasks:
        task_id = task['task_id']
        original = json.loads(Path(task['schema_path']).read_text())
        schema, edits = rewrite_backreferences(compiler_schema(original))
        result = dict(task_id=task_id, source_id=task['source_id'], edits=edits, engines={})
        prepared = list(candidates(task_id))
        for item in prepared:
            item['tokenizations'] = [tokenizer.encode(text, add_special_tokens=False) + [eos]
                                     for text in item['texts']]
        for engine in ['llguidance_strict', 'llguidance_relaxed', 'xgrammar']:
            started = time.monotonic()
            print('START', task_id, engine, flush=True)
            entry = dict(available=False, probes=[])
            try:
                if engine == 'xgrammar':
                    compiled = xcompiler.compile_json_schema(schema, strict_mode=False, any_order=False)
                    replay = lambda ids: xgrammar_replay(compiled, ids, config.vocab_size)
                else:
                    relaxed = engine.endswith('relaxed')
                    grammar = llguidance.LLMatcher.grammar_from_json_schema(
                        json.dumps(schema), defaults=json.dumps(dict(lenient=relaxed, coerce_one_of=relaxed)))
                    matcher = llguidance.LLMatcher(lltokenizer, grammar)
                    warnings = matcher.get_grammar_warnings()
                    entry['warnings'] = warnings
                    if matcher.is_error() or (warnings and not relaxed):
                        raise ValueError(matcher.get_error() or str(warnings))
                    replay = lambda ids: llguidance_replay(lltokenizer, grammar, ids)
                entry['available'] = True
                entry['compile_seconds'] = time.monotonic() - started
                for item in prepared:
                    serializations = []
                    for text, ids in zip(item['texts'], item['tokenizations']):
                        serializations.append(dict(text=text, tokens=len(ids), **replay(ids)))
                    entry['probes'].append(dict(label=item['label'], oracle_valid=item['oracle_valid'],
                        oracle_keywords=item['oracle_keywords'],
                        accepted=any(s['accepted'] for s in serializations), serializations=serializations))
            except Exception as error:
                entry['error'] = str(error)
            entry['seconds'] = time.monotonic() - started
            result['engines'][engine] = entry
            (args.output / (task_id + '.json')).write_text(json.dumps(result, indent=2) + '\n')
            print('DONE', task_id, engine, 'available', entry['available'], 'probes', len(entry['probes']),
                  'seconds', round(entry['seconds'], 2), entry.get('error', ''), flush=True)


if __name__ == '__main__':
    main()
