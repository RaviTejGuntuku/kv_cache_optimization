"""Execute frozen blocks serially; only raw measurement runs on the GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from benchmarking.grammar_headroom.journal import atomic_json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--deadline',type=float,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    plan=json.loads(a.plan.read_text())
    for block in plan['blocks']:
        if time.time()+60>=a.deadline:break
        print('BLOCK_START',block['name'],'remaining',round(a.deadline-time.time()),flush=True)
        out=a.output/block['name']
        if (out/'worker_finished.json').exists() and json.loads((out/'worker_finished.json').read_text()).get('all_conditions_finalized'):
            print('BLOCK_ALREADY_FINALIZED',block['name'],flush=True);continue
        result=subprocess.run([sys.executable,'-u','-m','benchmarking.grammar_headroom.stream_run',
            '--manifest',block['manifest'],'--output',str(out),'--deadline',str(a.deadline)],
            timeout=max(1,a.deadline-time.time()+30))
        if result.returncode==0 and (out/'interrupt_probe.json').exists() and not (out/'worker_finished.json').exists():
            print('PILOT_RESTART_VERIFY',block['name'],flush=True)
            result=subprocess.run([sys.executable,'-u','-m','benchmarking.grammar_headroom.stream_run',
                '--manifest',block['manifest'],'--output',str(out),'--deadline',str(a.deadline)],
                timeout=max(1,a.deadline-time.time()+30))
        if result.returncode:
            atomic_json(a.output/(plan['phase']+'_failed.json'),dict(block=block,exit_code=result.returncode,time=time.time()))
            raise SystemExit(result.returncode)
    atomic_json(a.output/(plan['phase']+'_finished.json'),dict(time=time.time(),planned_blocks=len(plan['blocks']), all_blocks_finalized=all((a.output/b['name']/'worker_finished.json').exists() and json.loads((a.output/b['name']/'worker_finished.json').read_text()).get('all_conditions_finalized',False) for b in plan['blocks'])))


if __name__=='__main__':main()
