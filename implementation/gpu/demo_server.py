"""Real three-arm streaming demo. Bind loopback; expose only through SSH."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace
import uuid

SYSTEMS = ('unconstrained', 'xgrammar_any_order', 'ours')
ROOT = Path(__file__).resolve().parents[2]


def validate_request(data):
    from jsonschema.validators import validator_for
    if not isinstance(data, dict) or not isinstance(data.get('prompt'), str) or not data['prompt'].strip():
        raise ValueError('Enter a nonempty prompt.')
    if len(data['prompt']) > 65536:
        raise ValueError('Prompt exceeds 65,536 characters.')
    schema = data.get('schema')
    if not isinstance(schema, (dict, bool)):
        raise ValueError('Schema must be a JSON object or boolean.')
    validator_for(schema).check_schema(schema)
    def refs(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k in ('$ref', '$dynamicRef') and isinstance(v, str) and not v.startswith('#'):
                    raise ValueError('This demo supports local schema references only.')
                refs(v)
        elif isinstance(value, list):
            for v in value:
                refs(v)
    refs(schema)
    budget = data.get('max_hole_tokens', 4096)
    if type(budget) is not int or not 1 <= budget <= 4096:
        raise ValueError('Hole token limit must be an integer from 1 to 4096, including EOS.')
    return dict(prompt=data['prompt'], schema=schema, max_hole_tokens=budget)


def validation(schema, output):
    from implementation.schema_validation import validator_for
    from implementation.run_semantic_tasks import parse_json
    try:
        value = parse_json(output)
        errors = [dict(path=list(e.path), schema_path=list(e.schema_path),
                       keyword=e.validator, message=e.message)
                  for e in validator_for(schema).iter_errors(value)]
        return dict(json_valid=True, schema_valid=not errors, errors=errors)
    except (ValueError, TypeError) as exc:
        return dict(json_valid=False, schema_valid=False, errors=[dict(message=str(exc))])


def examples():
    flight = json.loads((ROOT / 'docs/flight_motivating_example/task.json').read_text())
    items = [dict(id=flight['id'], title='Holiday flight change',
                  prompt=flight['input']['prompt_or_description'], schema=flight['schema'],
                  note='Presentation example. The live outcome is not predetermined.')]
    corpus = json.loads((ROOT / 'experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
    for task_id, title in [('M-eval-267', 'Vessel inspection'), ('M-eval-286', 'Kombucha batch'), ('M-eval-290', 'Cheese fermentation')]:
        task = next(t for t in corpus if t['id'] == task_id)
        items.append(dict(id=task_id, title=title, schema=task['schema'],
                          prompt=task['input']['prompt_or_description'],
                          note='Selected after observing a historical Qwen3-8B XGrammar schema failure. A new live run may differ.'))
    return items


class Demo:
    def __init__(self, args):
        from implementation.prompt_optimization_tacc import LocalEvaluator
        from implementation.prompt_template_bundle import load_template_bundle
        self.root = args.output
        self.root.mkdir(parents=True, exist_ok=False)
        self.lock = threading.Lock()
        self.evaluator = LocalEvaluator(SimpleNamespace(model=args.model, output=self.root,
            stage='compare', strict_determinism=True, seed=0, weight_precision='bf16',
            generation_seconds=300, session_deadline=float('inf')))
        self.bundle = load_template_bundle(ROOT / 'experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
        self.metadata = json.loads((self.root / 'startup.json').read_text())

    def run(self, request, run_id, events):
        from implementation import resident_experiment as resident
        from implementation.targeted60_experiment import prepare
        from implementation.headroom_replay import write_immutable
        from implementation.schemamason_telemetry import finish
        ev = self.evaluator
        folder = self.root / 'runs' / run_id
        folder.mkdir(parents=True)
        write_immutable(folder / 'request.json', request)
        started = time.monotonic()
        with (folder / 'events.jsonl').open('x') as raw:
            def emit(kind, **data):
                event = dict(event=kind, run_id=run_id, elapsed=time.monotonic()-started, **data)
                raw.write(json.dumps(event, default=str) + '\n')
                raw.flush()
                events.put(event)
            try:
                emit('run', model=ev.model_id, revision=ev.revision, systems=SYSTEMS,
                     metadata=self.metadata, execution='serial', live=True)
                task = dict(id=run_id, input=dict(kind='extraction', prompt_or_description=request['prompt']), schema=request['schema'])
                baselines = resident.BaselineArtifacts(ev.tokenizer, ev.model.config.vocab_size, ev.eos)
                for system in SYSTEMS:
                    artifact = None
                    arm_start = time.monotonic()
                    emit('phase', system=system, phase='compiling')
                    class StreamingSession(ev.session_type):
                        def prefix(self, ids):
                            emit('phase', system=system, phase='generating', call_id=len(self.calls)-1)
                            return super().prefix(ids)

                        def trace_token(self, call, token, **kwargs):
                            super().trace_token(call, token, **kwargs)
                            emit('text', system=system, call_id=len(self.calls)-1,
                                 text=ev.tokenizer.decode([i for i in call['output_ids'] if i not in self.eos], skip_special_tokens=False),
                                 origin=kwargs.get('origin', 'model_selected'),
                                 scope='hole_answer' if system == 'ours' else 'document')
                    try:
                        artifact, prep = prepare(task, system, baselines, ev.vocabulary, ev.tokenizer,
                            ev.model.config.vocab_size, max_hole_tokens=request['max_hole_tokens'], context_headroom_tokens=8)
                        write_immutable(folder / (system + '-preparation.json'), prep)
                        emit('prepared', system=system, seconds=prep['preparation_seconds'], status=prep['status'])
                        if prep['status'] != 'prepared':
                            row = dict(prep, generation_ran=False, output='')
                        else:
                            row = resident.evaluate(task, system, artifact, baselines, ev.model,
                                ev.tokenizer, ev.backend, StreamingSession, 300, 0,
                                interface='semantic_questions' if system == 'ours' else 'questions',
                                decoding='greedy', schema_context='omit' if system == 'ours' else 'include',
                                model_id=ev.model_id, model_revision=ev.revision, weight_precision='bf16',
                                template_bundle=self.bundle if system == 'ours' else None,
                                baseline_forced_tokens=system == 'xgrammar_any_order', request_started_at=arm_start)
                            finish(row, ev.tokenizer)
                        row['system'] = system
                        row['independent_validation'] = validation(task['schema'], row['output']) if row.get('output') else None
                        write_immutable(folder / (system + '-result.json'), row)
                        emit('result', system=system, status=row['status'], output=row.get('output', ''),
                             validation=row['independent_validation'], error=row.get('error'),
                             generation_ran=row.get('generation_ran'), timing=row.get('timing', {}),
                             preparation_seconds=prep['preparation_seconds'], total_seconds=time.monotonic()-arm_start)
                    except Exception as exc:
                        row = dict(system=system, status='error', error=str(exc), error_type=type(exc).__name__)
                        write_immutable(folder / (system + '-error.json'), row)
                        emit('result', **row)
                    finally:
                        if system == 'ours' and artifact is not None:
                            artifact.close()
                        if system.startswith('xgrammar'):
                            baselines.compilers[system] = None
                emit('done')
            except Exception as exc:
                emit('error', message=str(exc))
            finally:
                events.put(None)
                self.lock.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='Qwen/Qwen3-8B')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--port', type=int, default=8788)
    args = parser.parse_args()
    demo = Demo(args)
    class Handler(BaseHTTPRequestHandler):
        def json_response(self, value, status=200):
            data = json.dumps(value, default=str).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/api/health':
                return self.json_response(dict(ready=True, busy=demo.lock.locked(), **demo.metadata))
            if self.path == '/api/examples':
                return self.json_response(examples())
            if self.path == '/api/recorded-examples':
                return self.json_response(json.loads((ROOT / 'docs/flight_motivating_example/fallback-comparison.json').read_text()))
            if self.path == '/':
                content = (ROOT / 'tools/schemamason_demo/index.html').read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return
            self.send_error(404)

        def do_POST(self):
            if self.path != '/api/run':
                return self.json_response(dict(error='Not found'), 404)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 1048576:
                    raise ValueError('Request must be at most 1 MiB.')
                request = validate_request(json.loads(self.rfile.read(length)))
            except Exception as exc:
                return self.json_response(dict(error=str(exc)), 400)
            if not demo.lock.acquire(blocking=False):
                return self.json_response(dict(error='GPU is busy. Wait for the active request to finish.'), 409)
            run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + uuid.uuid4().hex[:8]
            events = queue.Queue()
            threading.Thread(target=demo.run, args=(request, run_id, events), daemon=True).start()
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('X-Accel-Buffering', 'no')
            self.end_headers()
            try:
                while True:
                    try:
                        event = events.get(timeout=5)
                    except queue.Empty:
                        self.wfile.write(b': heartbeat\n\n')
                        self.wfile.flush()
                        continue
                    if event is None:
                        break
                    self.wfile.write(('data: ' + json.dumps(event, default=str) + '\n\n').encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # The GPU worker continues and preserves its raw run.

    print('DEMO_READY http://127.0.0.1:' + str(args.port), flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
