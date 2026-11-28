"""CPU audit of the handwritten pack; compilation is not a coverage claim.

Uses frozen benchmark examples solely as evaluator probes, never as generation
inputs. No model weights, GPU work, decoding patch, schema compiler, or repair.
"""
import argparse
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import warnings

from jsonschema.validators import validator_for

from .audit_xgrammar_schema_stress import order_instance
from .compare_schema_masks import llguidance_replay, xgrammar_replay
from .structured_generation_manual import PROGRAMS, load_patterns, load_program, load_schema

SPEC = Path('experiments/specs/20261108__schema_stress_24')
MODEL = 'Qwen/Qwen3-8B'
REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
X_OPTIONS = dict(strict_mode=False, any_order=False)
LL_OPTIONS = dict(lenient=False, coerce_one_of=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
        separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2) + '\n')


@contextlib.contextmanager
def capture_diagnostics():
    """Capture Python warnings and native compiler writes to stdout/stderr."""
    result = {}
    buffer = io.StringIO()
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    with tempfile.TemporaryFile(mode='w+b') as native:
        try:
            os.dup2(native.fileno(), 1)
            os.dup2(native.fileno(), 2)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                        yield result
                finally:
                    result['python_warnings'] = [dict(category=w.category.__name__, message=str(w.message)) for w in caught]
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            for fd in saved:
                os.close(fd)
            native.seek(0)
            result['native_stdout_stderr'] = native.read().decode('utf-8', errors='replace')
            result['python_stdout_stderr'] = buffer.getvalue()


def oracle_result(validator, value):
    errors = list(validator.iter_errors(value))
    return dict(valid=not errors, error_count=len(errors), errors=[dict(
        keyword=e.validator, path=list(e.absolute_path), schema_path=list(e.absolute_schema_path),
        message=e.message) for e in errors])


def supplemental_cases(task_id, examples):
    """Small handwritten evaluator witnesses for specifically exposed requirements."""
    base = copy.deepcopy(examples['valid'][0])
    cases = []
    if task_id == 'benchmark-stress-12':
        base['forsendelse']['avsender']['organisasjon']['organisasjonsnummer'] = '1' * 10
        cases.append(('orgnumber_length_intersection', base, False))
    elif task_id == 'benchmark-stress-20':
        event = {'Type':'transient','RelativeTime':0,'Parameters':{'Intensity':0,'Frequency':0}}
        def frame(value):
            return {'Metadata':{'Version':2},'PatternList':[{'AbsoluteTime':0,'Pattern':[value]}]}
        cases.append(('tiny_transient', frame(copy.deepcopy(event)), True))
        bad=copy.deepcopy(event);bad['Parameters']['Frequency']=-51
        cases.append(('transient_frequency_lower_bound',frame(bad),False))
        bad=copy.deepcopy(event);bad['Duration']=49
        cases.append(('transient_duration_const',frame(bad),False))
        continuous={'Type':'continuous','RelativeTime':0,'Duration':1,'Parameters':{
            'Intensity':0,'Frequency':0,'Curve':[{'Time':0,'Intensity':0,'Frequency':0} for _ in range(4)]}}
        cases.append(('tiny_continuous',frame(copy.deepcopy(continuous)),True))
        bad=copy.deepcopy(continuous);bad['Parameters']['Curve'].pop()
        cases.append(('continuous_curve_min_items',frame(bad),False))
        unicode_value=frame(copy.deepcopy(event));unicode_value['extra']={'é':chr(127)}
        cases.append(('open_unicode_and_del',unicode_value,True))
    elif task_id == 'benchmark-stress-25':
        tiny={'name':'list','timestamp':'','version':{'major':0,'minor':0,'patch':0},
            'tokens':[{'chainId':1,'address':'0x'+'0'*40,'decimals':0,'name':'','symbol':''}]}
        bad=copy.deepcopy(tiny);bad['name']='a'*31
        cases.append(('name_length_intersection',bad,False))
        unicode_value=copy.deepcopy(tiny);unicode_value['name']='é'
        cases.append(('unicode_word_pattern',unicode_value,True))
        bad=copy.deepcopy(tiny);bad['keywords']=['x','x']
        cases.append(('keyword_uniqueness',bad,False))
        bad=copy.deepcopy(tiny);bad['tokens'][0]['extensions']={'bad-key':0}
        cases.append(('extension_property_name',bad,False))
    elif task_id == 'benchmark-stress-30':
        base['redis']=[{'key':'x','endpoints':[{'host':'x','port':0}]}]
        cases.append(('nonasserting_format_oneof_is_unsatisfiable',base,False))
    elif task_id == 'benchmark-stress-32':
        bad=copy.deepcopy(base);bad['yearList']=bad['yearList'][:2]
        cases.append(('minimum_year_count',bad,False))
        unicode_value=copy.deepcopy(base);unicode_value['minTotalCredits']='١'
        cases.append(('unicode_decimal_digit_pattern',unicode_value,True))
        unicode_value=copy.deepcopy(base);unicode_value['sequenceInfo']['program']='é'
        cases.append(('unicode_word_pattern',unicode_value,True))
    elif task_id == 'benchmark-stress-35':
        pojo={'pojo':{'field':'user_id'}}
        json_entry={'json':{'field':'contexts','jsonPath':'$','schemaCriterion':'iglu:a/b/c/1-0-0'}}
        bad=copy.deepcopy(base);bad['parameters']['pii']=[dict(pojo,**json_entry)]
        cases.append(('presence_exclusive_item',bad,False))
        unicode_value=copy.deepcopy(base);unicode_value['name']='é';unicode_value['vendor']=chr(127)
        entry=copy.deepcopy(json_entry);entry['json']['jsonPath']+="\n";entry['json']['schemaCriterion']+="\n"
        unicode_value['parameters']['pii']=[entry]
        cases.append(('pattern_final_lf_unicode_del',unicode_value,True))
        bad=copy.deepcopy(base);entry=copy.deepcopy(json_entry);entry['json']['jsonPath']='x'
        bad['parameters']['pii']=[entry]
        cases.append(('jsonpath_dollar_prefix',bad,False))
        bad=copy.deepcopy(base);entry=copy.deepcopy(json_entry);entry['json']['schemaCriterion']='iglu:a/b/1-0-0'
        bad['parameters']['pii']=[entry]
        cases.append(('criterion_missing_component',bad,False))
    elif task_id == 'benchmark-stress-37':
        cases.append(('structured_schema_unique_items',{'fields':[{'name':'x','type':'string',
            'constraints':{'enum':['x','x']}}]},False))
    return cases


def prepared_probes(task, original, backend, tokenizer):
    examples = json.loads(Path(task['examples_path']).read_text())
    cases = [('valid-' + str(i), value, True) for i, value in enumerate(examples['valid'])]
    cases += [('invalid-' + str(i), value['instance'], False) for i, value in enumerate(examples['invalid'])]
    cases += [('trivial-' + str(i), value, False) for i, value in enumerate([{}, [], None, '', 0, False])]
    cases = [(label,value,expected,'frozen_core') for label,value,expected in cases]
    cases += [('targeted-'+label,value,expected,'handwritten_targeted') for label,value,expected in supplemental_cases(task['task_id'],examples)]
    source_validator = validator_for(original)(original)
    backend_validator = validator_for(backend)(backend)
    probes = []
    for label, value, expected, group in cases:
        row = dict(label=label, probe_group=group, dataset_expected_valid=expected,
            original_oracle=oracle_result(source_validator, value),
            backend_input_oracle=oracle_result(backend_validator, value), serializations=[])
        row['validator_agreement'] = row['original_oracle']['valid'] == row['backend_input_oracle']['valid']
        ordered = order_instance(value, [backend], backend)
        seen = set()
        for ordering, candidate in [('source_order', value), ('backend_property_order', ordered)]:
            for spelling, ensure_ascii in [('ascii_escapes', True), ('literal_unicode_del_escaped', False)]:
                variant = dict(ordering=ordering, spelling=spelling)
                try:
                    text = json.dumps(candidate, ensure_ascii=ensure_ascii, separators=(',', ':'), allow_nan=False)
                    if not ensure_ascii:
                        text = text.replace(chr(127), r'\u007f')
                    if text in seen:
                        continue
                    seen.add(text)
                    decoded = json.loads(text)
                    variant.update(text=text, decoded_value_preserved=canonical_sha(decoded) == canonical_sha(value))
                    if not variant['decoded_value_preserved']:
                        raise ValueError('Serialization changed decoded data')
                    text.encode('utf-8')
                    tokens = tokenizer.encode(text, add_special_tokens=False)
                    roundtrip = tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
                    variant.update(tokenizer_roundtrip_ok=roundtrip == text,
                        token_count=len(tokens), token_ids=tokens)
                    if roundtrip != text:
                        variant['tokenizer_decoded_text'] = roundtrip
                except Exception as error:
                    variant['serialization_error'] = type(error).__name__ + ': ' + str(error)
                row['serializations'].append(variant)
        probes.append(row)
    return probes


def diagnostic_warnings(diag, library_warnings=None):
    text = '\n'.join([diag.get('native_stdout_stderr', ''), diag.get('python_stdout_stderr', ''),
        *[w['message'] for w in diag.get('python_warnings', [])], str(library_warnings or '')])
    return dict(diagnostics=diag, library_warnings=library_warnings,
        ignored_assertion_warning_lines=[line for line in text.splitlines()
            if any(word in line.lower() for word in ['ignor', 'not supported', 'unsupported', 'not implemented', 'skip'])])


def recognize_xgrammar(compiled, text, eos):
    import xgrammar as xgr
    matcher = xgr.GrammarMatcher(compiled)
    prefix = matcher.accept_string(text)
    complete = bool(prefix and matcher.is_completed())
    return dict(accepted=bool(complete and matcher.accept_token(eos)), prefix_accepted=prefix,
        completed_before_eos=complete, method='native_accept_string_plus_completion_and_eos; not_token_mask_replay')


def recognize_llguidance(info, grammar, token_ids, eos):
    import llguidance
    matcher = llguidance.LLMatcher(info, grammar, log_level=0)
    success = matcher.consume_tokens(token_ids + [eos])
    return dict(accepted=bool(success and not matcher.is_error() and matcher.is_stopped()),
        consumed_without_error=bool(success), stopped=matcher.is_stopped(),
        accepting=matcher.is_accepting(), stop_reason=str(matcher.stop_reason()),
        rejection=matcher.get_error().split('<state>')[0].strip() if matcher.is_error() else None,
        method='native_bulk_qwen_token_consume_through_eos; not_token_mask_replay')


def focus_mask_probes(task_id, probes, entry, replay, token_cap):
    """Small actual Qwen next-token-mask checks, separate from bulk acceptance."""
    selected = []
    positive = [p for p in probes if p['original_oracle']['valid']]
    negative = [p for p in probes if not p['original_oracle']['valid']]
    plan = [('valid', positive), ('invalid_or_exposed_failure', negative)]
    rejected_valid = [p for p in positive if p.get('false_negative_on_tested_spellings')]
    if rejected_valid:
        plan.append(('valid_rejected_by_recognizer', rejected_valid))
    for label, candidates in plan:
        if not candidates:
            continue
        # Prefer an exposed accepted invalid value, otherwise the shortest negative.
        exposed = [p for p in candidates if p.get('accepted', False)] if label.startswith('invalid') else []
        pool = exposed or candidates
        if label.startswith('invalid') and task_id == 'benchmark-stress-43' and not exposed:
            regression = [p for p in pool if p['label'] == 'invalid-2']
            pool = regression or pool
        variants = [(p, s) for p in pool for s in p['serializations']
            if s.get('tokenizer_roundtrip_ok') and 'serialization_error' not in s]
        if not variants:
            continue
        # For a valid value prefer a spelling accepted by the recognizer, if any.
        accepted = [(p, s) for p, s in variants if s.get('recognition', {}).get('accepted')]
        if accepted and (label == 'valid' or exposed):
            variants = accepted
        if label == 'valid_rejected_by_recognizer':
            ordered = [pair for pair in variants if pair[1]['ordering'] == 'backend_property_order']
            variants = ordered or variants
        probe, spelling = min(variants, key=lambda pair: pair[1]['token_count'])
        row = dict(label=label, source_probe=probe['label'], text=spelling['text'],
            oracle_valid=probe['original_oracle']['valid'], tokens=spelling['token_count'],
            spelling=spelling['spelling'], ordering=spelling['ordering'])
        if row['tokens'] > token_cap:
            row.update(status='SKIPPED_TOKEN_CAP', cap=token_cap)
        else:
            started = time.monotonic()
            try:
                row.update(status='REPLAYED', **replay(spelling['token_ids']))
            except Exception as error:
                row.update(status='REPLAY_ERROR', error=type(error).__name__ + ': ' + str(error))
            row['seconds'] = time.monotonic() - started
        selected.append(row)
    entry['focused_qwen_token_masks'] = selected


def main():
    import llguidance
    import llguidance.hf
    import xgrammar as xgr
    from transformers import AutoConfig, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--tasks', help='Comma-separated numeric IDs for a smoke audit')
    parser.add_argument('--mask-tasks', default='20,32,35')
    parser.add_argument('--mask-token-cap', type=int, default=256)
    parser.add_argument('--no-token-masks', action='store_true')
    parser.add_argument('--lmql-only', action='store_true', help='Refresh authoring compilation after LMQL-only source changes')
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output or Path('experiments/results') / (stamp + '__structured_generation_manual_preflight')
    output.mkdir(parents=True, exist_ok=False)
    snapshots = output / 'inputs'
    snapshots.mkdir()
    progress_path = output / 'progress.jsonl'

    def progress(stage, **data):
        row = dict(utc=datetime.now(timezone.utc).isoformat(), stage=stage, **data)
        line = json.dumps(row)
        with progress_path.open('a') as stream:
            stream.write(line + '\n')
        print(line, flush=True)

    tasks = json.loads((SPEC / 'tasks.json').read_text())
    if args.tasks:
        selected = {'benchmark-stress-' + number for number in args.tasks.split(',')}
        tasks = [task for task in tasks if task['task_id'] in selected]
    tracked = [SPEC / 'tasks.json', PROGRAMS.parent / 'schema_rewrites.json', Path(__file__)]
    tracked += [Path(__file__).with_name(name) for name in ['structured_generation_manual.py', 'compare_schema_masks.py', 'audit_xgrammar_schema_stress.py']]
    tracked += list(Path(__file__).parent.glob('manual_lmql_*.py'))
    frozen = []
    for task in tasks:
        original, backend, ledger = load_schema(task)
        tracked += [Path(task['schema_path']), Path(task['examples_path'])]
        tracked += [Path(edit['path']) for edit in ledger]
        tracked += [p for p in [PROGRAMS / (task['task_id'] + suffix)
            for suffix in ['.lmql', '.patterns.json']] if p.exists()]
        write_json(snapshots / (task['task_id'] + '.original.schema.json'), original)
        write_json(snapshots / (task['task_id'] + '.backend.schema.json'), backend)
        frozen.append((task, original, backend, ledger))
    hashes = {str(path): sha(path) for path in sorted(set(tracked))}
    for path in sorted(set(tracked)):
        if path.suffix in ['.py', '.lmql'] or path.name.endswith('.patterns.json'):
            target = snapshots / 'authoring' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), gpu_used=False,
        model_weights_loaded=False, model=MODEL, revision=REVISION, source_hashes=hashes,
        versions={name: importlib.metadata.version(name) for name in
            ['jsonschema', 'xgrammar', 'llguidance', 'lmql', 'transformers', 'torch']},
        xgrammar_options=X_OPTIONS, llguidance_options=LL_OPTIONS,
        oracle_format_checker=None, task_count=len(tasks), lmql_only=args.lmql_only,
        descriptions=['Native compilation is separate from faithful enforcement.',
            'Recognizer/bulk-token acceptance is not next-token-mask replay.',
            'Finite validator agreement is not a proof of schema equivalence.',
            'A rejected serialization does not prove that its decoded value has no admitted spelling.',
            'The original source is always the independent oracle; manual equivalence arguments stay in the edit ledger.',
            'Missing handwritten inputs are AUTHORING_PENDING, not library unsupported.'])
    write_json(output / 'manifest.json', manifest)
    progress('initializing_cached_tokenizer', output=str(output), tasks=len(tasks))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    eos = tokenizer.eos_token_id
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=config.vocab_size, stop_token_ids=[eos])
    xcompiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
    llinfo = llguidance.hf.from_tokenizer(tokenizer, n_vocab=config.vocab_size, eos_token=eos)
    summary = dict(tasks=[], probe_count=0, supplemental_probe_count=0, validator_disagreements=0, gpu_used=False)
    focus = {'benchmark-stress-' + n for n in args.mask_tasks.split(',')}
    for task, original, backend, ledger in frozen:
        task_id = task['task_id']
        started = time.monotonic()
        progress('task_start', task_id=task_id)
        probes = prepared_probes(task, original, backend, tokenizer)
        row = dict(task_id=task_id, edit_ledger=ledger,
            original_schema_sha256=task['schema_sha256'], backend_schema_canonical_sha256=canonical_sha(backend),
            semantic_probes=probes, engines={})
        disagreements = sum(not p['validator_agreement'] for p in probes)
        core_count=sum(p['probe_group']=='frozen_core' for p in probes)
        row['validator_agreement'] = dict(total=len(probes), frozen_core=core_count, supplemental=len(probes)-core_count, disagreements=disagreements)
        summary['probe_count'] += core_count
        summary['supplemental_probe_count'] += len(probes)-core_count
        summary['validator_disagreements'] += disagreements
        entry = dict(status='AUTHORING_PENDING')
        diag = {}
        try:
            with capture_diagnostics() as diag:
                source, query, program_hash = load_program(task_id)
                patterns, patterns_hash = load_patterns(task_id)
            entry.update(status='NATIVE_COMPILABLE', program_sha256=program_hash,
                patterns_sha256=patterns_hash, pattern_constant_count=len(patterns),
                compiler_warnings=query.study_compiler_warnings,
                coverage_claim='authored_and_compiled_only; no_generation_or_semantic_coverage_inferred')
        except Exception as error:
            pending = 'not prepared' in str(error) or isinstance(error, FileNotFoundError)
            entry.update(status='AUTHORING_PENDING' if pending else 'COMPILE_REJECTED',
                error=type(error).__name__ + ': ' + str(error))
        entry['diagnostics'] = diag
        row['engines']['lmql'] = entry
        progress('lmql_done', task_id=task_id, status=entry['status'])
        for engine in ([] if args.lmql_only else ['xgrammar', 'llguidance_strict']):
            progress('compile_start', task_id=task_id, engine=engine)
            entry = dict(status='COMPILE_REJECTED', probes=[])
            diag = {}
            compile_started = time.monotonic()
            try:
                with capture_diagnostics() as diag:
                    if engine == 'xgrammar':
                        grammar = xgr.Grammar.from_json_schema(backend, **X_OPTIONS)
                        grammar_text = str(grammar)
                        compiled = xcompiler.compile_grammar(grammar)
                        library_warnings = None
                    else:
                        grammar_text = llguidance.LLMatcher.grammar_from_json_schema(json.dumps(backend), defaults=json.dumps(LL_OPTIONS))
                        matcher = llguidance.LLMatcher(llinfo, grammar_text, log_level=0)
                        library_warnings = matcher.get_grammar_warnings()
                        if matcher.is_error():
                            raise ValueError(matcher.get_error())
                entry.update(status='NATIVE_COMPILABLE', compile_seconds=time.monotonic() - compile_started,
                    **diagnostic_warnings(diag, library_warnings))
                grammar_file = output / (task_id + '__' + engine + '.grammar.txt')
                grammar_file.write_text(grammar_text)
                entry.update(grammar_file=str(grammar_file), grammar_sha256=sha(grammar_file))
                for probe in probes:
                    item = {key: value for key, value in probe.items() if key != 'serializations'}
                    item['serializations'] = []
                    for spelling in probe['serializations']:
                        result = dict(spelling)
                        if result.get('tokenizer_roundtrip_ok') and 'serialization_error' not in result:
                            try:
                                result['recognition'] = (recognize_xgrammar(compiled, result['text'], eos)
                                    if engine == 'xgrammar' else recognize_llguidance(llinfo, grammar_text, result['token_ids'], eos))
                            except Exception as error:
                                result['recognition'] = dict(accepted=False, recognition_error=type(error).__name__ + ': ' + str(error))
                        item['serializations'].append(result)
                    item['accepted'] = any(s.get('recognition', {}).get('accepted', False) for s in item['serializations'])
                    item['false_positive'] = item['accepted'] and not item['original_oracle']['valid']
                    item['false_negative_on_tested_spellings'] = not item['accepted'] and item['original_oracle']['valid']
                    entry['probes'].append(item)
                entry['false_positives'] = [p['label'] for p in entry['probes'] if p['false_positive']]
                entry['false_negatives_on_tested_spellings'] = [p['label'] for p in entry['probes'] if p['false_negative_on_tested_spellings']]
                entry['enforcement_status'] = ('EXPOSED_FALSE_POSITIVE' if entry['false_positives'] else
                    'IGNORED_ASSERTIONS_WARNING' if entry['ignored_assertion_warning_lines'] else
                    'EXPOSED_REJECTION_OF_VALID_PROBE' if entry['false_negatives_on_tested_spellings'] else 'NO_MISMATCH_IN_FINITE_PROBES')
                if (task_id in focus or entry['false_positives']) and not args.no_token_masks:
                    progress('focused_masks_start', task_id=task_id, engine=engine)
                    replay = (lambda ids: xgrammar_replay(compiled, ids + [eos], config.vocab_size)) if engine == 'xgrammar' else (
                        lambda ids: llguidance_replay(llinfo, grammar_text, ids + [eos]))
                    focus_mask_probes(task_id, entry['probes'], entry, replay, args.mask_token_cap)
            except Exception as error:
                entry.update(error=type(error).__name__ + ': ' + str(error), diagnostics=diag)
                if entry['status'] == 'NATIVE_COMPILABLE':
                    entry['enforcement_status'] = 'CPU_PROBE_ERROR'
            entry['seconds'] = time.monotonic() - compile_started
            row['engines'][engine] = entry
            progress('engine_done', task_id=task_id, engine=engine, status=entry['status'],
                false_positives=entry.get('false_positives'),
                false_negatives=entry.get('false_negatives_on_tested_spellings'), seconds=round(entry['seconds'], 3))
        row['seconds'] = time.monotonic() - started
        write_json(output / (task_id + '.json'), row)
        summary['tasks'].append(dict(task_id=task_id, validator_agreement=row['validator_agreement'],
            engines={key: {field: value.get(field) for field in ['status', 'enforcement_status', 'false_positives', 'false_negatives_on_tested_spellings']}
                for key, value in row['engines'].items()}))
    summary['changed_sources_during_audit'] = [path for path, digest in hashes.items()
        if not Path(path).exists() or sha(path) != digest]
    summary['input_snapshot_stable'] = not summary['changed_sources_during_audit']
    summary['status'] = 'STALE_INPUT_SNAPSHOT' if not summary['input_snapshot_stable'] else 'COMPLETED_CPU_AUDIT'
    write_json(output / 'summary.json', summary)
    progress('finished', status=summary['status'], probes=summary['probe_count'],
        validator_disagreements=summary['validator_disagreements'], supplemental_probes=summary['supplemental_probe_count'], output=str(output))


if __name__ == '__main__':
    main()
