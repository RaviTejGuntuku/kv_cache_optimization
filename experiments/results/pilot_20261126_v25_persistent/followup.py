"""Build and validate frozen v25 after the v24 primary-suite GPU pass exits."""
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

root = Path('/root/kv_cache_research/v25-3ac01fe1-snapshot')
baseline_root = Path('/root/kv_cache_research/v24-38cec031-snapshot')
baseline_process = Path('/proc/62422')
output = root / 'full-conformance.json'
assert not output.exists()
print('WAIT for frozen v24 runner 62422', flush=True)
while baseline_process.exists():
    try:
        command = (baseline_process / 'cmdline').read_bytes()
    except FileNotFoundError:
        break
    if b'followup.py' not in command:
        raise RuntimeError('Baseline PID no longer identifies the expected process')
    time.sleep(5)
baseline = json.loads((baseline_root / 'full-conformance.json').read_text())
assert len(baseline['results']) == 24
assert baseline['completion_policy'] == 'conformance_only'
env = dict(os.environ, HF_HOME='/workspace/huggingface', HF_HUB_OFFLINE='1',
           TVM_FFI_DISABLE_TORCH_C_DLPACK='1',
           SCHEMA_RUNTIME=str(root / 'implementation/build-linux/schema-runtime'))
print('START frozen v25 OCaml/C++ Linux build', flush=True)
with (root / 'build.log').open('w') as build_log:
    for command in [
        ['opam','exec','--switch=default','--','dune','build','--root','implementation'],
        ['opam','exec','--switch=default','--','dune','runtest','--root','implementation'],
        ['cmake','-S','implementation','-B','implementation/build-linux','-DCMAKE_BUILD_TYPE=Release'],
        ['cmake','--build','implementation/build-linux','-j','2']]:
        subprocess.run(command,cwd=root,env=env,stdout=build_log,stderr=subprocess.STDOUT,check=True)
print('START focused Linux correctness tests', flush=True)
with (root / 'cpu-smoke.log').open('w') as test_log:
    subprocess.run(['python','-m','unittest','-v'] + ['implementation.tests.' + name for name in [
        'test_runtime_session','test_tagged_alternatives','test_applicators','test_tuples',
        'test_literal_choices','test_numeric_conditionals','test_workbench','test_static_refs','test_draft7']],
        cwd=root,env=env,stdout=test_log,stderr=subprocess.STDOUT,check=True)
import hashlib
identity={name:hashlib.sha256((root / path).read_bytes()).hexdigest() for name,path in [
    ('compiler','implementation/_build/default/compiler/compile.exe'),
    ('runtime','implementation/build-linux/schema-runtime'),
    ('mask_server','implementation/build-linux/mask-server')]}
(root / 'binary-identity.json').write_text(json.dumps(identity,indent=2)+'\n')
print('DONE build and CPU smoke; START pinned model load', flush=True)
log = (root / 'hole-server.log').open('w')
server = subprocess.Popen(
    ['python', '-u', '-m', 'implementation.gpu.hole_server', '--model', 'Qwen/Qwen3-8B',
     '--revision', 'b968826d9c46dd6066d109eabc6255188de91218',
     '--vocabulary', '/root/kv_cache_research/interface-v15-snapshot/vocabulary-8b.json',
     '--port', '8780'], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
try:
    print(f'START owned v25 model backend {server.pid}', flush=True)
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
    print('START all 24 unchanged original tasks; v25 persistent; no retries; conformance-only', flush=True)
    subprocess.run(
        ['python', '-u', '-m', 'implementation.gpu.compare_interfaces', '--tasks']
        + [f'T{i:02}' for i in range(1, 25)]
        + ['--conformance-only', '--max-tokens', '2048', '--numeric-profile',
           '{"significant_digits":16,"min_order":-12,"max_order":12}', '--output', str(output)],
        cwd=root, env=env, check=True)
    print('DONE v25 persistent original-suite smoke pass', flush=True)
finally:
    server.terminate()
    try:
        server.wait(timeout=30)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
    log.close()
