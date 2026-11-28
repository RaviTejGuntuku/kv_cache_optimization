"""Time-sliced execution order; frozen conditions and case budgets are unchanged."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import subprocess
import sys
import time
from benchmarking.grammar_headroom.journal import atomic_json


def fair_conditions(conditions):
    families=OrderedDict()
    for condition in conditions:
        task=condition['task_id']
        family=task.split('_')[0] if task.startswith('bfcl-') else '-'.join(task.split('-')[:2])
        families.setdefault(family,OrderedDict()).setdefault(task,[]).append(condition)
    result=[]
    while any(families.values()):
        for tasks in families.values():
            if tasks:
                _,cells=tasks.popitem(last=False)
                result.extend(cells)
    return result


def done(output,block):
    marker=output/block['name']/'worker_finished.json'
    return marker.exists() and json.loads(marker.read_text()).get('all_conditions_finalized',False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--deadline',type=float,required=True)
    ap.add_argument('--slice-seconds',type=int,default=1200);a=ap.parse_args()
    plan=json.loads(a.plan.read_text());batches=OrderedDict()
    for block in plan['blocks']:
        batch=block['name'].split('-')[1]
        batches.setdefault(batch,[]).append(block)
    atomic_json(a.output/'fair-schedule.json',dict(slice_seconds=a.slice_seconds,deadline=a.deadline,
        description='Round robin model/retention blocks within each task batch; interleave task families; admit only cases with full budget plus30s remaining.'))
    for batch,blocks in batches.items():
        while not all(done(a.output,b) for b in blocks):
            if time.time()+60>=a.deadline:break
            for block in blocks:
                if done(a.output,block):continue
                if time.time()+60>=a.deadline:break
                stop=min(a.deadline,time.time()+a.slice_seconds)
                print('SLICE_START',block['name'],'until',stop,flush=True)
                result=subprocess.run([sys.executable,'-u','-m','benchmarking.grammar_headroom.stream_run',
                    '--manifest',block['manifest'],'--output',str(a.output/block['name']),
                    '--deadline',str(stop),'--fair-order'],timeout=max(1,stop-time.time()+30))
                if result.returncode:
                    atomic_json(a.output/'main_failed.json',dict(block=block,exit_code=result.returncode,time=time.time()))
                    raise SystemExit(result.returncode)
        if time.time()+60>=a.deadline:break
    atomic_json(a.output/'main_finished.json',dict(time=time.time(),planned_blocks=len(plan['blocks']),
        all_blocks_finalized=all(done(a.output,b) for b in plan['blocks'])))


if __name__=='__main__':main()
