"""CPU diagnostic: compiled once, identical answers, replay vs retained execution.

This isolates native handoff overhead. It is not learned-model or serving throughput.
"""
import argparse
import hashlib
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path
from jsonschema import Draft202012Validator
from implementation.run_semantic_tasks import RUNTIME, compile_schema, exact_json, invoke
from implementation.runtime_session import RuntimeSession


def measure(artifact, path, mode):
    answers = []
    digest = hashlib.sha256()
    answer_file = path.parent / 'answers.json'
    started = time.perf_counter()
    session = RuntimeSession(path) if mode == 'interactive' else None
    try:
        while True:
            if session:
                result = session.receive()
            else:
                answer_file.write_text(exact_json(answers))
                result = invoke(RUNTIME, path, answer_file)
            digest.update(exact_json(result).encode())
            if result['status'] != 'need_input':
                break
            assert result['kind'] == 'CHOICE'
            assert result['options'] == [False, True]
            answers.append(0)
            if session:
                session.send(0)
    finally:
        if session:
            session.close()
    elapsed = time.perf_counter() - started
    assert result['status'] == 'success', result
    assert result['value'] == [False] * len(answers)
    assert Draft202012Validator(artifact['source_schema']).is_valid(result['value'])
    return dict(mode=mode, seconds=elapsed, holes=len(answers),
                event_sha256=digest.hexdigest(), schema_valid=True,
                native_processes=1 if session else len(answers)+1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sizes', type=int, nargs='+', default=[16,64,128])
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    assert args.repeats > 0 and all(0 < n <= 10000 for n in args.sizes)
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for size in args.sizes:
            schema = dict(type='array',items=dict(enum=[False,True]),minItems=size,maxItems=size)
            schema_file = root/'schema.json'
            schema_file.write_text(exact_json(schema))
            compiled = compile_schema(schema_file,8*size+2)
            assert compiled['status'] == 'compiled', compiled
            artifact = compiled['artifact']
            path = root/'artifact.json'
            path.write_text(exact_json(artifact))
            for repeat in range(args.repeats):
                pair = []
                modes = ['replay','interactive'] if repeat%2==0 else ['interactive','replay']
                for mode in modes:
                    row = dict(repeat=repeat,**measure(artifact,path,mode))
                    pair.append(row)
                    rows.append(row)
                assert pair[0]['event_sha256'] == pair[1]['event_sha256']
    summary = {str(n):{mode:statistics.median(r['seconds'] for r in rows
                 if r['holes']==n and r['mode']==mode) for mode in ['replay','interactive']}
               for n in args.sizes}
    report = dict(scope='CPU diagnostic handoff, not model/serving throughput',
                  platform=platform.platform(),runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
                  source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                 for name in ['benchmark_runtime_session.py','runtime_session.py']},
                  rows=rows,median_seconds=summary)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
