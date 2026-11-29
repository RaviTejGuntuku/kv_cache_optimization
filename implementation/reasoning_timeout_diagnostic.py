"""Separate, no-retry longer-window replay of original reasoning-on timeouts.

Run this added script from the ORIGINAL implementation snapshot. It verifies that
snapshot against the original144 manifest, imports its run_attempt unchanged,
and changes only the wall allowance plus diagnostic checkpoint instrumentation.
No GPU allocation is created or extended here. A required absolute session
expiry reserves the last sixty seconds for flushing/sync; expiry is operational
right-censoring, never evidence of nontermination.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import importlib.metadata
import math
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

RESERVE_SECONDS = 60
THRESHOLDS = (120, 300, 600, 1200)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def remaining_seconds(session_deadline, now=None):
    return max(0.0, session_deadline - (time.time() if now is None else now) - RESERVE_SECONDS)


def freeze_selection(original_results, expected_ids):
    """Require the complete original matrix; freeze only the requested failures."""
    original_results = Path(original_results)
    files = {p.stem:p for p in (original_results/'attempts').glob('*.json')}
    if set(files) != set(expected_ids):
        raise ValueError('Original attempt matrix is incomplete or contains unexpected cells')
    selected=[]
    for cell in expected_ids:
        path=files[cell]
        row=json.loads(path.read_text())
        if row.get('reasoning') is True and row.get('status') == 'generation_deadline':
            selected.append(dict(cell_id=cell, task_id=row['id'], system=row['system'],
                mask_mode=row.get('mask_mode'), reasoning=True, seed=row['seed'],
                original_generation_cap_seconds=row['generation_cap_seconds'],
                original_attempt_sha256=sha256(path), original_attempt_file=path.name))
    return selected


def verify_snapshot(root, manifest, original):
    checks=dict(manifest.get('source_sha256', {}))
    checks['implementation/experiment1_gpu.py']=manifest['runner_sha256']
    for relative, digest in checks.items():
        path=(root/relative).resolve()
        if not path.is_relative_to(root) or sha256(path) != digest:
            raise ValueError('Original source mismatch: '+relative)
    for label,path in [('compiler_sha256',original.COMPILER),('runtime_sha256',original.RUNTIME),
                       ('mask_server_sha256',original.RUNTIME.with_name('mask-server'))]:
        if sha256(path)!=manifest[label]:
            raise ValueError('Original native binary mismatch: '+str(path))


@contextmanager
def override_cap(original, task_id, seconds):
    previous=original.CAPS[task_id]
    original.CAPS[task_id]=seconds
    try:
        yield
    finally:
        original.CAPS[task_id]=previous


class OperationalCeiling(RuntimeError):
    status='incomplete'
    def __init__(self):
        super().__init__('request_deadline: operational_session_ceiling')


@contextmanager
def operational_alarm(session_deadline):
    """Bound setup as well as inference by the actual remaining allocation."""
    if remaining_seconds(session_deadline)<=0:
        raise OperationalCeiling()
    old_handler=signal.getsignal(signal.SIGALRM)
    old_timer=signal.getitimer(signal.ITIMER_REAL)
    if old_timer[0] or old_timer[1]:
        raise RuntimeError('Diagnostic cannot replace an existing process alarm')
    def stop(signum,frame):
        raise OperationalCeiling()
    signal.signal(signal.SIGALRM,stop)
    signal.setitimer(signal.ITIMER_REAL,remaining_seconds(session_deadline))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old_handler)


class Checkpoints:
    """Append exact token deltas; avoid rewriting a growing transcript every128 tokens."""
    def __init__(self,path):
        self.handle=Path(path).open('x')
        self.offsets={}
        self.events=[]
    def save(self,session,snapshot):
        index=len(session.calls)-1
        offset=self.offsets.get(index,0)
        output=snapshot['output_ids']
        if len(output)<offset:
            raise RuntimeError('Checkpoint token history shrank')
        event={key:value for key,value in snapshot.items()
               if key not in ('input_ids','output_ids','input_text','text')}
        event.update(call_index=index,output_ids_delta=output[offset:],output_tokens=len(output),
                     generation_elapsed_seconds=(time.monotonic()-session.generation_started
                         if session.generation_started is not None else None))
        if index not in self.offsets:
            event.update(input_ids=snapshot['input_ids'],input_text=snapshot.get('input_text'))
        self.handle.write(json.dumps(event,ensure_ascii=True)+'\n')
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.offsets[index]=len(output)
    def close(self):
        self.handle.close()


def diagnostic_session_class(original, backend, session_deadline, checkpoints, phase_events):
    base=original.timed_session_class(backend)
    class DiagnosticSession(base):
        def __init__(self,*args,**kwargs):
            kwargs['checkpoint']=lambda snapshot: checkpoints.save(self,snapshot)
            super().__init__(*args,**kwargs)
        def generate(self,ids,budget,*,phase,engine=None,boundary=None):
            available=remaining_seconds(session_deadline)
            if available<=0:
                raise OperationalCeiling()
            # OriginalTimedSession arms a relative deadline on first generation.
            # Recompute after AOT setup so that it cannot extend this allocation.
            if self.generation_started is None:
                self.generation_limit=min(self.generation_limit,available)
            else:
                self.deadline=min(self.deadline,time.monotonic()+available)
            begin=time.monotonic()
            event=dict(phase=phase,start_seconds=0 if self.generation_started is None else begin-self.generation_started,
                       call_index=len(self.calls))
            phase_events.append(event)
            before=len(self.calls)
            try:
                return super().generate(ids,budget,phase=phase,engine=engine,boundary=boundary)
            finally:
                event['end_seconds']=time.monotonic()-(self.generation_started or begin)
                # Unlimited phases already checkpoint every128 tokens and at end.
                # Certified finite hole calls receive an end checkpoint here.
                if budget is not None and len(self.calls)>before:
                    checkpoints.save(self,dict(self.calls[-1],checkpoint_kind='end'))
    return DiagnosticSession


def threshold_observations(row):
    elapsed=row.get('generation_seconds',0)
    status=row['status']
    terminal=status not in ('operational_censor','interrupted')
    return [dict(seconds=t,observed=(elapsed>=t or terminal),
                 valid_completion_by_threshold=(status=='valid_completion' and elapsed<=t),
                 outcome=('valid_completion' if status=='valid_completion' and elapsed<=t else
                          'terminal_failure' if terminal and elapsed<=t else
                          'still_running' if elapsed>=t else 'unobserved')) for t in THRESHOLDS]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original-root',type=Path,required=True)
    p.add_argument('--original-results',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--session-deadline',type=float,required=True,help='Authorized session expiry, Unix epoch seconds')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if not math.isfinite(args.session_deadline):
        p.error('Session deadline must be a finite Unix timestamp')
    root=args.original_root.resolve()
    if Path(__file__).resolve().parents[1]!=root:
        p.error('Copy only this diagnostic script into the original snapshot and run it there')
    if args.output.resolve()==args.original_results.resolve() or args.output.resolve().is_relative_to(args.original_results.resolve()):
        p.error('Diagnostic output must be separate from original results')
    sys.path.insert(0,str(root))
    original=importlib.import_module('implementation.experiment1_gpu')
    if Path(original.__file__).resolve()!=root/'implementation/experiment1_gpu.py':
        raise ValueError('Imported runner is not the original snapshot')
    original_manifest_path=args.original_results/'manifest.json'
    manifest=json.loads(original_manifest_path.read_text())
    verify_snapshot(root,manifest,original)
    tasks=original.load_tasks()
    by_id={t['id']:t for t in tasks}
    configs=original.configurations('full')
    expected=[original.cell_id(task,cfg) for group in (configs[:4],configs[4:]) for task in tasks for cfg in group]
    if len(expected)!=144:raise ValueError('Expected original144 matrix')
    selected=freeze_selection(args.original_results,expected)
    for entry in selected:
        old=json.loads((args.original_results/'attempts'/entry['original_attempt_file']).read_text())
        if old['schema']!=by_id[entry['task_id']]['schema'] or old['original_input']!=by_id[entry['task_id']]['input']:
            raise ValueError('Original task source/schema mismatch: '+entry['cell_id'])
        if entry['seed']!=manifest['seed']:raise ValueError('Original attempt/manifest seed mismatch')
    if args.dry_run:
        print(json.dumps(dict(selected=selected,remaining_seconds=remaining_seconds(args.session_deadline)),indent=2));return
    args.output.mkdir(parents=True,exist_ok=True)
    cohort=dict(protocol='reasoning-timeout-diagnostic-v1',original_root=str(root),
        original_results=str(args.original_results.resolve()),original_manifest_sha256=sha256(original_manifest_path),
        original_manifest=manifest,selection=selected,diagnostic_script_sha256=sha256(__file__),
        vocabulary_sha256=sha256(args.original_results/'vocabulary.json'),
        changes=['wall-clock allowance','checkpoint instrumentation'],retries=0,
        termination='actual context capacity or authorized session ceiling',reserve_seconds=RESERVE_SECONDS)
    cohort_path=args.output/'manifest.json'
    if cohort_path.exists():
        if json.loads(cohort_path.read_text())!=cohort:raise ValueError('Diagnostic cohort changed; use a new directory')
    else:original.write_immutable(cohort_path,cohort)
    pending=[e for e in selected if not (args.output/'started'/f"{e['cell_id']}.json").exists()
             and not (args.output/'attempts'/f"{e['cell_id']}.json").exists()]
    if not pending or remaining_seconds(args.session_deadline)<=0:
        print(json.dumps(dict(pending=len(pending),status='no_work_or_no_authorized_time')));return
    for package,version in manifest['versions'].items():
        if importlib.metadata.version(package)!=version:
            raise ValueError('Original package version mismatch: '+package)
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    backend=importlib.import_module('benchmarking.grammar_headroom.structured_generation_session')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Requires one already-authorized visible GPU')
    torch.set_num_threads(manifest['torch_cpu_threads'])
    loaded=time.monotonic()
    with operational_alarm(args.session_deadline):
        tokenizer=AutoTokenizer.from_pretrained(manifest['model'],revision=manifest['revision'])
        model=AutoModelForCausalLM.from_pretrained(manifest['model'],revision=manifest['revision'],
            dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    original.write_immutable(args.output/'model-load'/f'{time.time_ns()}.json',dict(seconds=time.monotonic()-loaded,
        session_deadline=args.session_deadline,gpu=torch.cuda.get_device_name(0)))
    vocabulary=args.original_results/'vocabulary.json'
    # Reuse the exact frozen vocabulary, not a newly normalized/tokenized mapping.
    if not vocabulary.exists():raise ValueError('Original vocabulary missing')
    for i,entry in enumerate(pending):
        cap=remaining_seconds(args.session_deadline)
        if cap<=0:break
        name=entry['cell_id'];task=by_id[entry['task_id']]
        config=(entry['system'],entry['mask_mode'],True)
        original.write_immutable(args.output/'started'/f'{name}.json',dict(original=entry,started_at=time.time(),
            session_deadline=args.session_deadline,maximum_remaining_seconds=cap))
        print(f'[{i+1}/{len(pending)}] {name}: operational remaining={cap:.1f}s',flush=True)
        (args.output/'checkpoints').mkdir(exist_ok=True)
        checkpoints=Checkpoints(args.output/'checkpoints'/f'{name}.jsonl')
        phases=[]
        session_type=diagnostic_session_class(original,backend,args.session_deadline,checkpoints,phases)
        try:
            with operational_alarm(args.session_deadline), override_cap(original,task['id'],cap):
                row=original.run_attempt(task,config,model,tokenizer,vocabulary,
                    SimpleNamespace(model=manifest['model'],seed=entry['seed']),backend,session_type)
        except OperationalCeiling as error:
            row=dict(id=task['id'],system=entry['system'],reasoning=True,mask_mode=entry['mask_mode'],seed=entry['seed'],
                     status='operational_censor',error=str(error),generation_seconds=max((p.get('end_seconds',0) for p in phases),default=0))
        finally:
            checkpoints.close()
        if row['status']=='generation_deadline':
            row['uncensored_status']=row['status'];row['status']='operational_censor'
        threshold=entry['original_generation_cap_seconds']
        active=[p for p in phases if p['start_seconds']<=threshold<=p.get('end_seconds',float('inf'))]
        row.update(original_attempt=entry,phase_events=phases,
            phase_at_original_timeout=(active[-1]['phase'] if active else
                'runtime_between_calls_or_postprocessing' if row.get('generation_seconds',0)>=threshold else
                'threshold_not_observed'),
            operational_session_deadline=args.session_deadline,short_task_cap_removed=True,
            hole_count=len(row.get('generation',{}).get('trace',[])))
        row['threshold_observations']=threshold_observations(row)
        original.write_immutable(args.output/'attempts'/f'{name}.json',row)
        print(f"  {row['status']}: {row.get('generation_seconds',0):.2f}s generation",flush=True)
        del row
        import gc
        gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
