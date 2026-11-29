"""Raw-only incremental worker. Scheduler supplies frozen conditions and deadlines."""
import argparse
import gzip
import json
import os
from pathlib import Path
import signal
import time
import torch
import xgrammar as xg
from transformers import AutoModelForCausalLM, AutoTokenizer
from benchmarking.grammar_headroom.constraints import XGrammarConstraint
from benchmarking.grammar_headroom.engine import EvictionEngine
from benchmarking.grammar_headroom.journal import Journal, atomic_json, condition_id


def run(manifest, output, deadline, fair_order=False):
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    root = Path(output)
    journal = Journal(root / 'attempts')
    # An exclusive worker lock prevents reconciliation of another live attempt.
    import fcntl
    lock = (root / 'worker.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    journal.reconcile()
    frozen = root / 'manifest.json'
    if frozen.exists():
        if json.loads(frozen.read_text()) != manifest:
            raise ValueError('Frozen manifest differs on resume')
    else:
        atomic_json(frozen, manifest)
    if not torch.cuda.is_available():
        raise RuntimeError('This worker requires CUDA')
    model_info = manifest['model']
    print('MODEL_LOAD', model_info, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_info['id'], revision=model_info['revision'])
    model = AutoModelForCausalLM.from_pretrained(model_info['id'], revision=model_info['revision'],
        torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map='auto').eval()
    if any(str(device) in ('cpu','disk') for device in getattr(model,'hf_device_map',{}).values()):
        raise RuntimeError('CPU/disk weight offload is outside the frozen GPU timing comparison')
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    compiler = xg.GrammarCompiler(xg.TokenizerInfo.from_huggingface(tokenizer,
        vocab_size=model.config.vocab_size, stop_token_ids=eos))
    atomic_json(root / 'environment.json', dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(),
        devices=torch.cuda.device_count(), model=model_info, started_at=time.time(), deadline=deadline))
    if not manifest['conditions']:
        raise ValueError('Empty worker manifest')
    smoke_ids=torch.tensor([manifest['conditions'][0]['input_ids'][:64]],device=model.device)
    with torch.inference_mode():
        native=model.generate(smoke_ids,max_new_tokens=8,do_sample=False,pad_token_id=eos[0])[0,smoke_ids.shape[1]:].tolist()
    if native and native[-1] in eos:native.pop()
    custom,_,_=EvictionEngine(model,'full_kv').generate(smoke_ids,8,deadline,eos)
    if native!=custom:
        raise RuntimeError('Custom full-KV greedy decoding differs from native generation')
    atomic_json(root/'smoke.json',dict(native_equivalence=True,generated_tokens=len(custom)))
    probe_path=root/'interrupt_probe.json'
    if probe_path.exists():
        probe=json.loads(probe_path.read_text())
        for relative,checksum in probe['preserved_checksums'].items():
            if (root/relative).read_text()!=checksum:
                raise RuntimeError('Completed record changed across pilot restart')
    conditions=manifest['conditions']
    if fair_order:
        from benchmarking.grammar_headroom.fair_followup import fair_conditions
        conditions=fair_conditions(conditions)
    for condition_index,condition in enumerate(conditions):
        if condition.get('model') != model_info:
            raise ValueError('Condition identity must include the pinned model')
        if stopped or time.time() + condition['case_seconds'] + 30 > deadline:
            break
        previous=[r for r in journal.records() if r['condition_id']==condition_id(condition)]
        previous.sort(key=lambda r:r['finished_at'])
        retry_of=manifest.get('retry_of_by_condition',{}).get(condition_id(condition))
        if previous:
            if previous[-1]['completion']=='user_stop' and (fair_order or (manifest.get('interrupt_probe') and probe_path.exists())):
                retry_of=previous[-1]['attempt_id']
            else:
                print('SKIP_FINALIZED', condition['task_id'], flush=True)
                continue
        attempt = journal.start(condition,retry_of=retry_of)
        probe_this_case=manifest.get('interrupt_probe') and condition_index==2 and not probe_path.exists()
        print('CASE_START', attempt.record['attempt_id'], condition['task_id'],
              condition['policy'], condition['retention'], condition['constraint_engine'], flush=True)
        trace_path = attempt.directory / 'steps.jsonl.gz'
        output_ids = []
        started = time.time()
        try:
            constraint = None
            if condition['constraint_engine'] == 'xgrammar':
                if not condition['schema_support_verified']:
                    raise ValueError('Schema support must be verified before scheduling enforcement')
                compiled = compiler.compile_json_schema(condition['schema'], strict_mode=False)
                constraint = XGrammarConstraint(compiled, model.config.vocab_size)
            ids = torch.tensor([condition['input_ids']], device=model.device)
            torch.cuda.reset_peak_memory_stats()
            with gzip.open(trace_path, 'wt') as trace:
                last_flush = 0
                def progress(tokens, step):
                    nonlocal output_ids, last_flush
                    output_ids = tokens
                    trace.write(json.dumps(step, separators=(',', ':')) + '\n')
                    now = time.time()
                    if now-last_flush >= 15:
                        trace.flush()
                        attempt.checkpoint(tokens, {k:v for k,v in step.items() if k!='evictions'}, force=True)
                        print('PROGRESS', attempt.record['attempt_id'], 'tokens', len(tokens), flush=True)
                        last_flush=now
                engine = EvictionEngine(model, condition['policy'], retention=condition['retention'])
                output_ids, _, finish = engine.generate(ids, None, min(deadline, started+condition['case_seconds']),
                    eos, constraint=constraint, progress=progress, should_stop=lambda:stopped or (probe_this_case and len(output_ids)>=1), collect_steps=False)
            reason={'eos':'complete','deadline':'time_limit','position_limit':'position_limit','user_stop':'user_stop'}[finish]
            attempt.finish(output_ids, reason, output=tokenizer.decode(output_ids,skip_special_tokens=False),
                elapsed_seconds=time.time()-started, peak_hbm_bytes=torch.cuda.max_memory_allocated(),
                trace_file=trace_path.name)
            del engine
        except Exception as error:
            attempt.finish(output_ids, 'infrastructure_error', error=f'{type(error).__name__}: {error}')
            raise
        print('CASE_FINISHED', attempt.record['attempt_id'], reason, len(output_ids), flush=True)
        torch.cuda.empty_cache()
        if probe_this_case and reason=='user_stop':
            preserved={str(p.relative_to(root)):p.read_text() for p in (root/'attempts').glob('*/final.sha256')}
            atomic_json(probe_path,dict(preserved_checksums=preserved,interrupted_attempt=attempt.record['attempt_id']))
            print('PILOT_INTERRUPT_SAVED',flush=True)
            return
    atomic_json(root / 'worker_finished.json', dict(time=time.time(), user_stop=stopped, all_conditions_finalized=all(journal.finalized(c) for c in manifest['conditions'])))


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--deadline',required=True,type=float)
    ap.add_argument('--fair-order',action='store_true')
    a=ap.parse_args()
    run(json.loads(Path(a.manifest).read_text()),a.output,a.deadline,a.fair_order)
