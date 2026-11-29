"""Observe only: never terminates or rejects compilation."""
import json,subprocess,time
from pathlib import Path
out=Path(__file__).parent
while (out/'active.json').exists():
    try:
        state=json.loads((out/'active.json').read_text())
        sample=subprocess.run(['ps','-p',str(state['pid']),'-o','etime=,%cpu=,rss='],capture_output=True,text=True).stdout.strip()
        with (out/'memory-observations.jsonl').open('a') as f:
            f.write(json.dumps(dict(timestamp=time.time(),**state,ps_elapsed_cpu_rss_kib=sample))+'\n')
    except (FileNotFoundError,ValueError):pass
    time.sleep(10)
