"""Local incremental table and on-demand token trace; no full-prefix export."""
import argparse
from functools import lru_cache
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import re
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from transformers import AutoTokenizer
from benchmarking.grammar_headroom.parser import annotate, RULES


OPTIMIZATION_COHORTS = {
    'initial': '20261129_original60_json_stream',
    'boundary_v2': '20261129_original60_boundary_v2',
    'prompt_v3': '20261129_original60_prompt_v3',
    'semantic_questions': '20261129_original60_semantic_questions',
    'semantic_maps': '20261129_original60_semantic_maps',
    'semantic_questions_pilot': '20261129_original60_semantic_questions_pilot',
}


def optimization_report_path(cohort, relative):
    """Resolve only whitelisted cohorts and JSON reports inside their own root."""
    if cohort not in OPTIMIZATION_COHORTS:
        return None
    directory = (Path('experiments/results') / OPTIMIZATION_COHORTS[cohort] / 'report').resolve()
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory) or path.suffix != '.json' or not path.is_file():
        return None
    return path


def replay_model_calls(root, attempt, *, offset=0, limit=25, index=None):
    """Read saved model inputs verbatim; never rebuild missing prompts or traces."""
    if not re.fullmatch(r'[0-9a-f]{24}', attempt):
        raise ValueError('Invalid attempt identity')
    if offset < 0 or not 1 <= limit <= 50 or (index is not None and index < 0):
        raise ValueError('Invalid call page or index')
    path = Path(root) / 'attempts' / (attempt + '.json')
    record = json.loads(path.read_text())
    if record.get('attempt_id') != attempt:
        raise ValueError('Stored attempt identity mismatch')
    calls = record.get('calls') or []
    traces = record.get('trace') or []
    associated = {}
    cursor = 0
    for call_index, call in enumerate(calls):
        if cursor < len(traces) and traces[cursor].get('call') == call:
            associated[call_index] = traces[cursor]
            cursor += 1
    def metadata(call_index):
        call = calls[call_index]
        trace = associated.get(call_index)
        packet = (trace or {}).get('packet') or {}
        hole = call.get('hole') or {}
        stats = hole.get('prompt_stats') or (trace or {}).get('prompt_stats') or {}
        phase = call.get('phase')
        label = 'Initial reasoning' if phase == 'reasoning' else (
            'Hole generation' if phase == 'final' and record.get('system') == 'ours' else
            'Document generation' if phase == 'final' else 'Recorded model call')
        return dict(index=call_index, phase=phase, label=label,
            input_tokens=len(call['input_ids']) if isinstance(call.get('input_ids'), list) else None,
            output_tokens=len(call['output_ids']) if isinstance(call.get('output_ids'), list) else None,
            finish_reason=call.get('finish_reason'), seconds=call.get('seconds'),
            input_text_recorded=isinstance(call.get('input_text'), str),
            output_text_recorded=isinstance(call.get('text'), str),
            target=hole.get('target', packet.get('target')),
            breakpoint=hole.get('kind', packet.get('breakpoint')),
            hole_index=hole.get('index'),
            target_source='saved call.hole' if 'target' in hole else 'saved trace.packet' if 'target' in packet else None,
            prompt_stats={key:stats[key] for key in ['version', 'prompt_characters', 'prompt_bytes',
                'section_characters', 'chat_template_input_tokens', 'prompt_tokens',
                'reasoning_policy', 'task_schema_policy', 'truncated'] if key in stats},
            decision_id=packet.get('decision_id'), trace_available=trace is not None)
    result = dict(attempt_id=attempt, task_id=record.get('task_id'), model=record.get('model'),
        system=record.get('system'), prompt_interface=record.get('prompt_interface'), attempt_status=record.get('status'),
        attempt_stop_reason=record.get('stop_reason'), total=len(calls), source=str(path),
        scope='Exact saved call input_text and text; no prompt reconstruction. Token counts are lengths of saved token-ID lists. A missing finish reason is not inferred from the attempt outcome.')
    if index is not None:
        if index >= len(calls):
            raise IndexError('Call index outside saved call list')
        result.update(metadata=metadata(index), call=calls[index])
        trace = associated.get(index)
        result['hole_trace'] = None if trace is None else {
            key:trace[key] for key in ['prompt', 'wire', 'mask_kind', 'prompt_stats'] if key in trace}
    else:
        result.update(offset=offset, limit=limit,
            calls=[metadata(i) for i in range(offset, min(offset+limit, len(calls)))],
            next_offset=offset+limit if offset+limit < len(calls) else None)
    return result


def concise_context_comparison(root, original_attempt=None):
    """Separate authorized implementation cohort; never alters primary totals."""
    root = Path(root)
    directory = root / '20261127_concise_context_rerun'
    manifest_path = directory / 'selection-manifest.json'
    if not manifest_path.exists():
        return dict(available=False, cases=[], finalized=0)
    manifest = json.loads(manifest_path.read_text())
    def read_attempt(directory, identity):
        if not re.fullmatch(r'[0-9a-f]{24}', identity):
            raise ValueError('Invalid selected attempt identity')
        path = directory / 'attempts' / (identity + '.json')
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        if record.get('attempt_id') != identity:
            raise ValueError('Stored cohort attempt identity mismatch')
        return record
    def summary(record, cohort):
        if record is None:
            return None
        return {**{key:record.get(key) for key in ['attempt_id', 'task_id', 'model', 'revision', 'system',
            'status', 'schema_valid', 'stop_reason', 'timings', 'reasoning_tokens', 'final_tokens',
            'budgets', 'prompt_interface', 'binary_sha256', 'code_sha256', 'experiment_id']},
            'calls_cohort':cohort}
    cases = []
    for case in manifest['cases']:
        identity = case['original_attempt_id']
        if original_attempt is not None and identity != original_attempt:
            continue
        old = read_attempt(root / '20261127_headroom44_replay', identity)
        if old is None:
            raise ValueError('Selected original attempt is missing')
        if case.get('original_sha256'):
            path = root / '20261127_headroom44_replay/attempts' / (identity + '.json')
            if hashlib.sha256(path.read_bytes()).hexdigest() != case['original_sha256']:
                raise ValueError('Selected original artifact hash mismatch')
        for key in ['task_id', 'model', 'revision', 'system', 'schema_sha256']:
            if key in case and case[key] != old.get(key):
                raise ValueError('Selected case differs from original ' + key)
        current_id = case['attempt_id']
        if current_id == identity:
            raise ValueError('Rerun must have a separate attempt identity')
        current = read_attempt(directory, current_id)
        if current is not None:
            if current.get('primary_attempt_id') != identity:
                raise ValueError('Rerun primary reference mismatch')
            for key in ['task_id', 'model', 'revision', 'system', 'schema_sha256']:
                if current.get(key) != old.get(key):
                    raise ValueError('Rerun differs from original ' + key)
        row = dict(original_attempt_id=identity, planned_attempt_id=current_id,
            original=summary(old, 'primary'), current=summary(current, 'concise-context'))
        if original_attempt is not None:
            for label, record in [('original', old), ('current', current)]:
                if record is not None:
                    row[label].update({key:record.get(key) for key in ['output', 'partial_output',
                        'compiler_error_code', 'our_compile_result', 'our_result', 'errors']})
        cases.append(row)
    if original_attempt is not None and not cases:
        raise ValueError('Original attempt is not selected for this cohort')
    return dict(available=True, manifest=manifest, cases=cases,
        finalized=sum(case['current'] is not None for case in cases),
        scope='Separate substantive implementation cohort: concise prompts and compiler prompt-contract metadata. Selected context-limit failures are rerun once; these results do not replace or pool with primary attempts, and are not a pure prompt-only causal comparison. Validity shown here is the saved validator outcome.')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--catalog',action='store_true');ap.add_argument('--port',type=int,default=8769);a=ap.parse_args();root=a.data.resolve()
    @lru_cache(maxsize=4)
    def tokenizer(model,revision):return AutoTokenizer.from_pretrained(model,revision=revision,local_files_only=True)
    @lru_cache(maxsize=2)
    def trace(attempt,study=''):
        from benchmarking.grammar_headroom.study_catalog import RUNS
        if a.catalog and study not in RUNS:raise ValueError('Unknown study')
        source=root/study if a.catalog else root
        paths=list(source.glob('*/attempts/'+attempt+'/final.json'))
        if len(paths)!=1:raise ValueError('Unknown attempt')
        p=paths[0];record=json.loads(p.read_text())
        steps=[]
        if record['condition'].get('provider'):
            for line in (p.parent/'events.jsonl').read_text().splitlines():
                event=json.loads(line);delta=None
                if event.get('type')=='response.output_text.delta':delta=event['delta']
                if event.get('type')=='content_block_delta' and event.get('delta',{}).get('type')=='text_delta':delta=event['delta']['text']
                if delta is not None:steps.append(dict(step=len(steps),text=delta,kind='API text chunk; token/attention/KV state unavailable'))
            return record,steps
        with gzip.open(p.parent/'steps.jsonl.gz','rt') as f:
            steps=[json.loads(line) for line in f]
        return record,steps
    class Handler(BaseHTTPRequestHandler):
        def review_json(self, value, status=200):
            content=json.dumps(value,ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(content)))
            self.end_headers();self.wfile.write(content)

        def do_POST(self):
            if urlparse(self.path).path not in ('/api/feature60-review/review','/api/best-prompt-review/review'):
                self.send_error(404);return
            # Local review writes must originate from this viewer, not another site.
            origin=self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{a.port}',f'http://localhost:{a.port}'):
                self.send_error(403);return
            try:
                from benchmarking.grammar_headroom import feature60_review as review
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=65536:raise ValueError('Invalid request size')
                value=json.loads(self.rfile.read(length))
                if urlparse(self.path).path=='/api/best-prompt-review/review':
                    from benchmarking.grammar_headroom.best_prompt_source_review import save
                    self.review_json(save(value))
                else:
                    self.review_json(review.save_review(value))
            except (ValueError,KeyError,OSError,TypeError) as error:
                self.review_json({'error':str(error)},400)

        def do_GET(self):
            u=urlparse(self.path)
            if u.path=='/api/best-prompt-review/reviews':
                from benchmarking.grammar_headroom.best_prompt_source_review import load
                self.review_json(load());return
            if u.path.startswith('/api/feature60-review/'):
                try:
                    from benchmarking.grammar_headroom import feature60_review as review
                    endpoint=u.path.rsplit('/',1)[-1];q=parse_qs(u.query)
                    cohort=q.get('cohort',['earlier'])[0]
                    if endpoint=='index':value=review.index(cohort=cohort)
                    elif endpoint=='detail':value=review.detail(q.get('id',[''])[0],cohort=cohort)
                    elif endpoint=='export':value=review.export_reviews(cohort=cohort)
                    elif endpoint=='trace':value=review.trace(q.get('id',[''])[0],int(q.get('step',['0'])[0]),offset=int(q.get('offset',['0'])[0]),limit=int(q.get('limit',['100'])[0]),cohort=cohort)
                    else:self.send_error(404);return
                    self.review_json(value)
                except (ValueError,KeyError,OSError,TypeError,IndexError) as error:
                    self.review_json({'error':str(error)},400)
                return
            if u.path=='/':
                content=Path('tools/grammar_headroom_viewer/followup.html').read_bytes();kind='text/html'
            elif u.path=='/feature60-review':
                content=Path('tools/grammar_headroom_viewer/feature60-review.html').read_bytes();kind='text/html'
            elif u.path=='/best-prompt-review':
                content=Path('tools/grammar_headroom_viewer/best-prompt-review.html').read_bytes();kind='text/html'
            elif u.path=='/best-prompt-review-data.json':
                content=Path('experiments/results/20261201_best_prompt_review/report.json').read_bytes();kind='application/json'
            elif u.path.startswith('/best-prompt-review-data/'):
                directory=Path('experiments/results/20261201_best_prompt_review').resolve()
                path=(directory/u.path.split('/',2)[2]).resolve()
                if not path.is_relative_to(directory) or path.suffix!='.json' or not path.is_file():
                    self.send_error(404);return
                content=path.read_bytes();kind='application/json'
            elif u.path=='/schema.js':
                content=Path('tools/grammar_headroom_viewer/schema.js').read_bytes();kind='application/javascript'
            elif u.path=='/schema-coverage':
                content=Path('tools/grammar_headroom_viewer/schema-coverage.html').read_bytes();kind='text/html'
            elif u.path=='/expanded-comparison':
                content=Path('tools/grammar_headroom_viewer/expanded-comparison.html').read_bytes();kind='text/html'
            elif u.path=='/reasoning-timeouts':
                content=Path('tools/grammar_headroom_viewer/reasoning-timeouts.html').read_bytes();kind='text/html'
            elif u.path=='/feature60-live-results' or u.path.startswith('/feature60-live-report/'):
                directory=Path('experiments/results/20261130_short_context60_comparison/report').resolve()
                relative='index.html' if u.path=='/feature60-live-results' else u.path.split('/',2)[2]
                path=(directory/relative).resolve()
                kinds={'.html':'text/html; charset=utf-8','.json':'application/json',
                       '.png':'image/png','.svg':'image/svg+xml'}
                if not path.is_relative_to(directory) or path.suffix not in kinds or not path.is_file():
                    self.send_error(404);return
                content=path.read_bytes();kind=kinds[path.suffix]
            elif u.path=='/feature60-results' or u.path.startswith('/feature60-report/'):
                directory=Path('experiments/results/20261130_feature60_comparison/report').resolve()
                relative='index.html' if u.path=='/feature60-results' else u.path.split('/',2)[2]
                path=(directory/relative).resolve()
                kinds={'.html':'text/html; charset=utf-8','.json':'application/json',
                       '.png':'image/png','.svg':'image/svg+xml'}
                if not path.is_relative_to(directory) or path.suffix not in kinds or not path.is_file():
                    self.send_error(404);return
                content=path.read_bytes();kind=kinds[path.suffix]
            elif u.path=='/gepa-results' or u.path.startswith('/gepa-report/'):
                directory=Path('experiments/results/20261130_prompt_gepa/report').resolve()
                relative='index.html' if u.path=='/gepa-results' else u.path.split('/',2)[2]
                path=(directory/relative).resolve()
                kinds={'.html':'text/html; charset=utf-8','.json':'application/json','.jsonl':'text/plain; charset=utf-8'}
                if not path.is_relative_to(directory) or path.suffix not in kinds or not path.is_file():
                    self.send_error(404);return
                content=path.read_bytes();kind=kinds[path.suffix]
            elif u.path=='/optimization-original60':
                content=Path('tools/grammar_headroom_viewer/optimization-original60.html').read_bytes();kind='text/html'
            elif u.path=='/prompt-mode-results':
                path=Path('experiments/results/20261129_prompt_modes/report/index.html')
                if not path.is_file():
                    self.send_error(404, 'Prompt-mode report not generated yet');return
                content=path.read_bytes();kind='text/html; charset=utf-8'
            elif u.path=='/feature-coverage60':
                content=Path('experiments/specs/feature_coverage60_candidate/index.html').read_bytes();kind='text/html; charset=utf-8'
            elif u.path.startswith('/prompt-mode-report/'):
                directory=Path('experiments/results/20261129_prompt_modes/report').resolve()
                path=(directory/u.path.split('/',2)[2]).resolve()
                if not path.is_relative_to(directory) or path.suffix not in ('.html','.json') or not path.is_file():
                    self.send_error(404);return
                content=path.read_bytes();kind='text/html; charset=utf-8' if path.suffix=='.html' else 'application/json'
            elif u.path.startswith('/optimization-original60-report/'):
                cohort=parse_qs(u.query).get('cohort',['initial'])[0]
                path=optimization_report_path(cohort, u.path.split('/',2)[2])
                if path is None:
                    self.send_error(404);return
                content=path.read_bytes();kind='application/json'
            elif u.path=='/schemamason-results' or u.path.startswith('/schemamason-report/'):
                directory=Path('experiments/results/schemamason-20261208/analysis').resolve()
                filename='index.html' if u.path=='/schemamason-results' else u.path.split('/',2)[2]
                path=(directory/filename).resolve()
                kinds={'.html':'text/html; charset=utf-8','.png':'image/png','.svg':'image/svg+xml','.json':'application/json','.csv':'text/csv','.md':'text/plain; charset=utf-8','.zip':'application/zip'}
                if not path.is_relative_to(directory) or path.suffix not in kinds or not path.is_file():
                    self.send_error(404);return
                content=path.read_bytes();kind=kinds[path.suffix]
            elif u.path=='/targeted60-results':
                content=Path('tools/grammar_headroom_viewer/targeted60-results.html').read_bytes();kind='text/html'
            elif u.path.startswith('/targeted60-report/'):
                directory=Path('experiments/results/20261129_targeted60_l40s/report').resolve()
                path=(directory/u.path.split('/',2)[2]).resolve()
                kinds={'.json':'application/json','.png':'image/png','.csv':'text/csv','.html':'text/html; charset=utf-8'}
                if not path.is_relative_to(directory) or path.suffix not in kinds or not path.is_file():
                    self.send_error(404);return
                content=path.read_bytes();kind=kinds[path.suffix]
            elif u.path=='/experiment1-results':
                content=Path('tools/grammar_headroom_viewer/experiment1-results.html').read_bytes();kind='text/html'
            elif u.path.startswith(('/experiment1-report/', '/experiment1-optimized-report/', '/reasoning-timeout-report/')):
                optimized=u.path.startswith('/experiment1-optimized-report/')
                directory=Path('experiments/results')/('20261128_reasoning_timeout_diagnostic' if u.path.startswith('/reasoning-timeout-report/') else '20261128_experiment1_optimized' if optimized else '20261128_experiment1_runpod')/'report'
                filename=u.path.split('/',2)[2]
                path=(directory/filename).resolve()
                kinds={'.json':'application/json','.png':'image/png','.svg':'image/svg+xml'}
                if not path.is_relative_to(directory.resolve()) or path.suffix not in kinds or not path.is_file():
                    self.send_error(404);return
                content=path.read_bytes();kind=kinds[path.suffix]
            elif u.path=='/experiment-inspector':
                content=Path('tools/grammar_headroom_viewer/experiment-inspector.html').read_bytes();kind='text/html'
            elif u.path in ('/experiment-inspector-data', '/experiment-inspector-slow', '/experiment-inspector-schemas.zip'):
                from benchmarking.grammar_headroom import experiment_inspector as inspector
                query=parse_qs(u.query)
                try:
                    if u.path=='/experiment-inspector-schemas.zip':
                        content=inspector.schema_bundle();kind='application/zip'
                    else:
                        if u.path=='/experiment-inspector-slow':
                            payload=inspector.slow(root,index=int(query['index'][0]) if 'index' in query else None,
                                                   document=query.get('document',[None])[0])
                        elif 'task' in query:
                            payload=inspector.detail(query['task'][0])
                            if query.get('download')==['schema']:payload=payload['effective_schema']
                        else:payload=inspector.catalog()
                        content=inspector.dumps(payload).encode();kind='application/json'
                except (ValueError,KeyError,IndexError) as error:
                    self.send_error(400,str(error));return
                except OSError as error:
                    self.send_error(404,str(error));return
            elif u.path=='/headroom-charts.js':
                content=Path('tools/grammar_headroom_viewer/headroom-charts.js').read_bytes();kind='application/javascript'
            elif u.path=='/headroom-replay':
                content=Path('tools/grammar_headroom_viewer/headroom-replay.html').read_bytes();kind='text/html'
            elif u.path=='/headroom-replay-data':
                report=root/'20261127_headroom44_replay/comparison-summary.json'
                content=report.read_bytes() if report.exists() else b'{}';kind='application/json'
            elif u.path=='/headroom-replay-calls':
                query=parse_qs(u.query)
                try:
                    cohort=query.get('cohort',['primary'])[0]
                    directories={'primary':'20261127_headroom44_replay','concise-context':'20261127_concise_context_rerun'}
                    if cohort not in directories:raise ValueError('Unknown calls cohort')
                    payload=replay_model_calls(root/directories[cohort], query.get('attempt',[''])[0],
                        offset=int(query.get('offset',['0'])[0]), limit=int(query.get('limit',['25'])[0]),
                        index=int(query['index'][0]) if 'index' in query else None)
                    content=json.dumps(payload,ensure_ascii=True).encode();kind='application/json'
                except FileNotFoundError:
                    self.send_error(404, 'No saved final attempt');return
                except (ValueError, IndexError) as error:
                    self.send_error(400, str(error));return
            elif u.path=='/headroom-concise-context':
                try:
                    identity=parse_qs(u.query).get('original',[None])[0]
                    content=json.dumps(concise_context_comparison(root,identity),ensure_ascii=True).encode();kind='application/json'
                except (ValueError, KeyError, OSError) as error:
                    self.send_error(400, str(error));return
            elif u.path=='/headroom-compiler-coverage':
                from experiments.analysis.headroom_replay_report import compiler_coverage
                try:
                    content=json.dumps(compiler_coverage(root/'20261127_implementation_completion')).encode();kind='application/json'
                except (ValueError, OSError) as error:
                    self.send_error(503, str(error));return
            elif u.path=='/headroom-replay-postfix':
                identity=parse_qs(u.query).get('attempt',[''])[0]
                directory=root/'20261127_headroom44_replay/post-fix'
                verification=json.loads((directory/'verification.json').read_text())
                result=next((r for r in verification['results'] if r['attempt_id']==identity),None)
                if result is None:self.send_error(404);return
                record=json.loads((directory/'attempts'/f'{identity}.json').read_text())
                content=json.dumps(dict(result=result,phase=record['phase'],output=record.get('output'),
                    partial_output=record.get('partial_output'),timings=record.get('timings'),
                    budgets=record.get('budgets'),stop_reason=record.get('stop_reason'),
                    binary_sha256=record.get('binary_sha256'))).encode();kind='application/json'
            elif u.path=='/headroom-replay-schema':
                identity=parse_qs(u.query).get('task',[''])[0]
                manifest=json.loads(Path('experiments/specs/headroom44_202012/tasks.json').read_text())
                task=next((t for t in manifest['tasks'] if t['id']==identity),None)
                if task is None:self.send_error(404);return
                original=task['upstream_record']['schema']
                content=json.dumps(dict(task=task,original_schema=original,
                    original_schema_text=json.dumps(original,indent=2),
                    effective_schema_text=json.dumps(task['schema'],indent=2))).encode();kind='application/json'
            elif u.path=='/expanded-comparison-data':
                from benchmarking.grammar_headroom.expanded_comparison_view import overview,detail,exact_json
                try:
                    task=parse_qs(u.query).get('task',[''])[0]
                    content=exact_json(detail(task) if task else overview()).encode();kind='application/json'
                except (ValueError,KeyError,OSError):
                    self.send_error(404);return
            elif u.path=='/gpu-comparison':
                content=Path('tools/grammar_headroom_viewer/gpu-comparison.html').read_bytes();kind='text/html'
            elif u.path=='/gpu-comparison-data':
                from benchmarking.grammar_headroom.gpu_comparison_view import overview,detail,exact_json
                try:
                    task=parse_qs(u.query).get('task',[''])[0]
                    content=exact_json(detail(task) if task else overview()).encode();kind='application/json'
                except (ValueError,KeyError,OSError):
                    self.send_error(404);return
            elif u.path=='/json-features':
                content=Path('tools/grammar_headroom_viewer/json-features.html').read_bytes();kind='text/html'
            elif u.path=='/continuations':
                content=Path('tools/grammar_headroom_viewer/continuations.html').read_bytes();kind='text/html'
            elif u.path in ['/continuation-results','/continuation-schema','/continuation-artifact']:
                from benchmarking.grammar_headroom.continuation_results import report, schema_details, FOLLOWUP, ARTIFACTS
                if not a.catalog:self.send_error(404);return
                q=parse_qs(u.query)
                try:
                    if u.path=='/continuation-artifact':
                        filename=q.get('file',[''])[0]
                        if filename not in ARTIFACTS:self.send_error(404);return
                        content=(root/FOLLOWUP/'analysis/combined_outcomes'/filename).read_bytes();kind=ARTIFACTS[filename]
                    else:
                        data=report(root) if u.path=='/continuation-results' else schema_details(root,q.get('task',[''])[0])
                        content=json.dumps(data).encode();kind='application/json'
                except (ValueError,KeyError,OSError):
                    self.send_error(404);return
            elif u.path=='/latest.json':
                if a.catalog:
                    from benchmarking.grammar_headroom.study_catalog import load_catalog
                    content=json.dumps(load_catalog(root)).encode()
                else:
                    p=root/'latest.json';content=p.read_bytes() if p.exists() else b'{"rows":[],"finalized_attempts":0}'
                kind='application/json'
            elif u.path=='/grammar':
                content=json.dumps(RULES).encode();kind='application/json'
            elif u.path=='/scores':
                p=root/'fence-stripped-analysis.json'
                content=p.read_bytes() if p.exists() else b'{"rows":[]}' ;kind='application/json'
            elif u.path=='/study-artifact':
                from benchmarking.grammar_headroom.study_catalog import catalog_runs
                q=parse_qs(u.query);study=q.get('study',[''])[0];filename=q.get('file',[''])[0]
                kinds={'performance.png':'image/png','performance.pdf':'application/pdf',
                       'timing.png':'image/png','timing.pdf':'application/pdf',
                       'attempts.csv':'text/csv','summary.json':'application/json',
                       'stage_timings.csv':'text/csv','cohort_summary.json':'application/json',
                       'hardware_attempts.csv':'text/csv','hardware_groups.json':'application/json',
                       'hardware_timing.png':'image/png','hardware_timing.pdf':'application/pdf',
                       'schema_latency.png':'image/png','schema_latency.pdf':'application/pdf',
                       'schema_timing_primary.png':'image/png','schema_timing_primary.pdf':'application/pdf',
                       'schema_timing_warm.png':'image/png','schema_timing_warm.pdf':'application/pdf'}
                if not a.catalog or study not in catalog_runs(root) or filename not in kinds:
                    self.send_error(404);return
                path=root/study/'analysis'/filename
                if not path.is_file():self.send_error(404);return
                content=path.read_bytes();kind=kinds[filename]
            elif u.path=='/study-details':
                from benchmarking.grammar_headroom.study_catalog import read_study_details
                q=parse_qs(u.query)
                try:
                    if not a.catalog:
                        raise ValueError('Requires study catalog')
                    content=json.dumps(read_study_details(root,q.get('study',[''])[0],q.get('attempt',[''])[0])).encode()
                    kind='application/json'
                except (ValueError,KeyError,OSError):
                    self.send_error(404);return
            elif u.path=='/trace':
                try:
                    q=parse_qs(u.query);attempt=q['attempt'][0]
                    if any(c not in '0123456789abcdef-' for c in attempt):raise ValueError('Invalid attempt')
                    record,steps=trace(attempt,q.get('study',[''])[0])
                    if not steps:raise ValueError('No decode steps were recorded; see attempt diagnostics')
                    index=max(0,min(int(q.get('step',['0'])[0]),len(steps)-1))
                    model=record['condition']['model'];ids=record.get('output_ids',[])[:index]
                    prefix=''.join(s['text'] for s in steps[:index+1]) if record['condition'].get('provider') else tokenizer(model['id'],model['revision']).decode(ids,skip_special_tokens=False)
                    content=json.dumps(dict(prefix=prefix,step=steps[index],step_count=len(steps),parser=annotate(prefix))).encode();kind='application/json'
                except (ValueError,KeyError,OSError) as error:
                    self.send_error(400,str(error));return
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind+'; charset=utf-8')
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(content)))
            self.end_headers();self.wfile.write(content)
        def log_message(self,*args):pass
    print('Viewer http://127.0.0.1:'+str(a.port),flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()


if __name__=='__main__':main()
