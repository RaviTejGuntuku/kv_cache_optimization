import subprocess,time,json,hashlib
from pathlib import Path
out=Path(__file__).parent
source=out.parent/'followup/case-5/schema.json'
binary=Path('implementation/_build/default/compiler/compile.exe')
profile=dict(significant_digits=16,min_order=-12,max_order=12)
meta=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),compiler_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),max_output_bytes=8192,max_recursive_calls=128,numeric_profile=profile)
(out/'metadata.json').write_text(json.dumps(meta,indent=2))
start=time.monotonic()
with (out/'raw.json').open('w') as stdout,(out/'time.txt').open('w') as stderr:
 p=subprocess.Popen(['/usr/bin/time','-l',str(binary),str(source),'8192',json.dumps(profile),'{"max_recursive_calls":128}'],stdout=stdout,stderr=stderr)
 (out/'active.json').write_text(json.dumps(dict(pid=p.pid,started=time.time())))
 print('START',p.pid,flush=True)
 code=p.wait()
(out/'process.json').write_text(json.dumps(dict(exit_code=code,wall_seconds=time.monotonic()-start),indent=2))
(out/'active.json').unlink()
print('DONE',code,'seconds',time.monotonic()-start,flush=True)
