"""Frozen v24 smoke pass after the existing same-policy baseline process exits."""
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

root = Path('/root/kv_cache_research/v24-38cec031-snapshot')
baseline_root = Path('/root/kv_cache_research/draft7-v21-snapshot')
baseline_process = Path('/proc/58472')
output = root / 'full-conformance.json'
assert not output.exists()
assert (root / 'cpu-smoke.log').read_text().rstrip().endswith('OK')
print('WAIT for pinned baseline process 58472', flush=True)
while baseline_process.exists():
    try:
        command = (baseline_process / 'cmdline').read_bytes()
    except FileNotFoundError:
        break
    if b'implementation.live_comparison' not in command:
        raise RuntimeError('Baseline PID no longer identifies the expected process')
    time.sleep(5)
baseline = json.loads((baseline_root / 'experiments/results/pilot_20261126_draft7/baselines-conformance.json').read_text())
assert len(baseline['results']) == 96
assert baseline['completion_policy'] == 'conformance_only'
env = dict(os.environ, HF_HOME='/workspace/huggingface', HF_HUB_OFFLINE='1',
           TVM_FFI_DISABLE_TORCH_C_DLPACK='1',
           SCHEMA_RUNTIME=str(root / 'implementation/build-linux/schema-runtime'))
log = (root / 'hole-server.log').open('w')
server = subprocess.Popen(
    ['python', '-u', '-m', 'implementation.gpu.hole_server', '--model', 'Qwen/Qwen3-8B',
     '--revision', 'b968826d9c46dd6066d109eabc6255188de91218',
     '--vocabulary', '/root/kv_cache_research/interface-v15-snapshot/vocabulary-8b.json',
     '--port', '8780'], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
try:
    print(f'START owned v24 model backend {server.pid}', flush=True)
    deadline = time.monotonic() + 600
    while True:
        if server.poll() is not None:
            raise RuntimeError('Model backend exited before readiness')
        try:
            with urllib.request.urlopen('http://127.0.0.1:8780/', timeout=1) as response:
                if json.load(response).get('ready'):
                    break
        except (OSError, ValueError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError('Model readiness deadline exceeded')
        time.sleep(1)
    print('START all 24 unchanged original tasks; v24; no retries; conformance-only', flush=True)
    subprocess.run(
        ['python', '-u', '-m', 'implementation.gpu.compare_interfaces', '--tasks']
        + [f'T{i:02}' for i in range(1, 25)]
        + ['--conformance-only', '--max-tokens', '2048', '--numeric-profile',
           '{"significant_digits":16,"min_order":-12,"max_order":12}', '--output', str(output)],
        cwd=root, env=env, check=True)
    print('DONE v24 original-suite smoke pass', flush=True)
finally:
    server.terminate()
    try:
        server.wait(timeout=30)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
    log.close()
