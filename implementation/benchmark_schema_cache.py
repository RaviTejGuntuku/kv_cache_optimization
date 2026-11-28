"""Measure cold compilation versus a process-local schema-cache hit, without GPU.

Each task starts with an empty cache; the second call must return the same exact
artifact. A private compiler snapshot prevents concurrent builds changing a run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time
from implementation import run_semantic_tasks as driver
from implementation.task_manifest import load_manifest


PROFILE = dict(significant_digits=16, min_order=-12, max_order=12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('experiments/specs/mvp_first_results_15.json'))
    parser.add_argument('--compiler', type=Path, default=driver.COMPILER)
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    tasks = manifest['tasks']
    if args.tasks:
        unknown = set(args.tasks) - {t['id'] for t in tasks}
        if unknown:
            parser.error('Unknown task ids: ' + ', '.join(sorted(unknown)))
        tasks = [task for task in tasks if task['id'] in args.tasks]
    compiler_bytes = args.compiler.read_bytes()
    report = dict(scope='CPU compiler/cache wall time only; single samples, not GPU request latency. '
                        'Cold means empty process-local schema cache; OS file caches are not flushed.',
                  manifest=str(args.manifest), manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  compiler_source_path=str(args.compiler), compiler_sha256=hashlib.sha256(compiler_bytes).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cache_source_sha256=hashlib.sha256(Path(driver.__file__).with_name('schema_cache.py').read_bytes()).hexdigest(),
                  platform=platform.platform(), python=platform.python_version(),
                  max_output_bytes=8192, numeric_profile=PROFILE,
                  generation_limits='compiler default: max_recursive_calls=128', rows=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='schema-cache-benchmark-') as directory:
        directory = Path(directory)
        snapshot = directory / 'compile.exe'
        snapshot.write_bytes(compiler_bytes)
        snapshot.chmod(0o700)
        original_compiler = driver.COMPILER
        driver.COMPILER = snapshot
        try:
            for task in tasks:
                print('START', task['id'], flush=True)
                schema = directory / 'schema.json'
                schema.write_text(driver.exact_json(task['schema']))
                driver.COMPILED_SCHEMA_CACHE.clear()
                started = time.perf_counter()
                first = driver.compile_schema(schema, 8192, PROFILE)
                cold_seconds = time.perf_counter() - started
                cold_stats = driver.COMPILED_SCHEMA_CACHE.info()
                started = time.perf_counter()
                second = driver.compile_schema(schema, 8192, PROFILE)
                hit_seconds = time.perf_counter() - started
                hit_stats = driver.COMPILED_SCHEMA_CACHE.info()
                assert first == second, task['id']
                first_wire = driver.exact_json(first)
                assert first_wire == driver.exact_json(second), task['id']
                row = dict(id=task['id'], schema_sha256=task['schema_sha256'],
                           source_bytes_sha256=hashlib.sha256(schema.read_bytes()).hexdigest(),
                           status=first['status'], cold_seconds=cold_seconds,
                           second_seconds=hit_seconds, second_was_hit=hit_stats['hits'] == 1,
                           exact_results_equal=True, result_sha256=hashlib.sha256(first_wire.encode()).hexdigest(),
                           cold_cache=cold_stats, second_cache=hit_stats)
                if first['status'] != 'compiled':
                    row['diagnostic'] = first
                report['rows'].append(row)
                args.output.write_text(json.dumps(report, indent=2) + '\n')
                print('DONE', task['id'], row['status'], f'cold={cold_seconds:.6f}s',
                      f'second={hit_seconds:.6f}s', f"hit={row['second_was_hit']}", flush=True)
        finally:
            driver.COMPILER = original_compiler
            driver.COMPILED_SCHEMA_CACHE.clear()
    lines = ['# Schema compilation cache measurement', '', report['scope'], '',
             'Every successful second call returns an exactly equal serialized result. Timings include compiler/source hashing and artifact serialization or deserialization; initial calls also include launching and executing the native compiler.', '',
             f"Compiler SHA256: `{report['compiler_sha256']}`. Byte budget: 8192; numeric profile: `{PROFILE}`.", '',
             '| Task | Status | Cold (ms) | Second (ms) | Cache hit |',
             '|---|---|---:|---:|---|']
    for row in report['rows']:
        lines.append(f"| {row['id']} | {row['status']} | {row['cold_seconds']*1000:.2f} | {row['second_seconds']*1000:.2f} | {row['second_was_hit']} |")
    lines.extend(['', 'Each task uses a fresh cache. These samples do not measure cross-schema mask reuse, generation, concurrent load, or persistent disk caching.', ''])
    args.output.with_suffix('.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
