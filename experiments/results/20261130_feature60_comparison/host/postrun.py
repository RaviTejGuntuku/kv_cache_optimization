"""Run the approved CPU disk-artifact checks after this host's GPU work finishes."""
import json,os,subprocess,sys,time
from pathlib import Path
root=Path('/workspace/feature60'); host=sys.argv[1]
session=json.loads((root/'session.json').read_text())
models=[('qwen8','Qwen/Qwen3-8B'),('qwen14','Qwen/Qwen3-14B')] if host=='a' else [('mistral7','mistralai/Mistral-7B-Instruct-v0.3'),('nemo12','mistralai/Mistral-Nemo-Instruct-2407')]
deadline=session['pods'][0 if host=='a' else 1]['deadline_unix']
while time.time()<deadline:
    if all((root/f'main-{tag}-exit-code').exists() for tag,_ in models):break
    time.sleep(30)
else:sys.exit('Session ended before all model workers finished')
if any((root/f'main-{tag}-exit-code').read_text().strip()!='0' or not (root/'main'/tag/'GPU_FINISHED.json').exists() for tag,_ in models):
    sys.exit('GPU worker incomplete; retained results need inspection; no retry')
os.environ.update(HF_HOME='/workspace/huggingface',SCHEMA_RUNTIME=str(root/'source/implementation/build-linux/schema-runtime'),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='8')
for tag,model in models:
    if time.time()>=deadline:sys.exit('Lease ended before disk checks')
    print('DISK_CHECK_START',tag,flush=True)
    with (root/f'disk-{tag}.log').open('w') as log:
        subprocess.run([sys.executable,'-m','implementation.feature60_experiment','--output',str(root/'main'/tag),'--model',model,'--source-revision',session['source_revision'],'--container-digest',session['registry_tag_digest'],'--session-deadline',str(deadline),'--disk-only'],cwd=root/'source',stdout=log,stderr=subprocess.STDOUT,check=True)
    print('DISK_CHECK_DONE',tag,flush=True)
(root/'HOST_FINISHED.json').write_text(json.dumps(dict(host=host,finished_at=time.time(),models=[tag for tag,_ in models])))
