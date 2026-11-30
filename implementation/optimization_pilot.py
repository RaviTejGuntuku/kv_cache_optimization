"""Ours-only semantic development pilot; never provisions hardware or runs baselines.

One generation per task, immutable reservations/results, fresh document KV. Compare
quality against saved historical outputs later; historical timings are not paired.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

from implementation import resident_experiment as resident
from implementation.headroom_replay import write_immutable, export_vocabulary
from implementation.targeted60_experiment import finish_row, save_once, preflight
from implementation.completion_certificate import policy_values

TASKS = Path('experiments/specs/targeted_semantic60/tasks.json')
# Selected from the completed source audit, before new model results.
DIAGNOSTIC_IDS = ('B-kb_97_Normalized', 'B-kb_159_Normalized', 'B-o60293',
    'M-eval-052', 'M-eval-176', 'M-eval-219', 'M-eval-262', 'M-eval-267',
    'M-eval-324', 'M-eval-140', 'T19', 'M-eval-272')


def selected_tasks(path, ids=None):
    tasks = {t['id']:t for t in json.loads(path.read_text())['tasks']}
    if ids is None:
        return list(tasks.values())
    if len(ids) != len(set(ids)) or set(ids)-tasks.keys():
        raise ValueError('Task IDs must be unique and present in the frozen manifest')
    return [tasks[i] for i in ids]


def run_tasks(args, tasks, tokenizer, vocabulary, vocab_size, model, backend, session_type):
    from implementation.json_stream import validate_prompt_style
    validate_prompt_style(getattr(args, "prompt_style", "upstream"), getattr(args, "interface", "json_stream"))
    schema_context = getattr(args, "schema_context", "include")
    resident.validate_schema_context(schema_context, getattr(args, "interface", "json_stream"))
    decoding = getattr(args, "decoding", "sampled")
    sampling = resident.sampling_config(decoding)
    for task in tasks:
        result_path = args.output/'evaluations'/f'{task["id"]}.json'
        reserved = args.output/'started'/f'{task["id"]}.json'
        if result_path.exists():
            continue
        if reserved.exists():
            write_immutable(result_path, dict(id=task['id'], system='ours', status='interrupted',
                generation_ran=None, retries=0, decoding=decoding, sampling=sampling, schema_context=schema_context, note='Reserved cell not rerun automatically'))
            continue
        print('PREPARE '+task['id'], flush=True)
        artifact = None
        memory = resident.MemoryProbe()
        start = time.monotonic()
        try:
            artifact = resident.PreparedSchema.prepare(task['schema'], vocabulary, tokenizer,
                vocab_size, mask_mode=2, measure_mass=True, completion_policy=args.policy)
            prep = dict(status='prepared', preparation_seconds=time.monotonic()-start,
                        detail=artifact.timings)
        except Exception as error:
            prep = dict(resident.preparation_failure(error), preparation_seconds=time.monotonic()-start)
        finally:
            usage = memory.finish()
        prep['cpu_memory'] = usage
        try:
            # Preparation is immutable too. Resuming after preparation but before
            # reservation records the new preparation separately, never overwrites.
            write_immutable(args.output/'preparation'/task['id']/f'{time.time_ns()}.json', prep)
            if artifact is None:
                row = dict(id=task['id'],system='ours',status=prep['status'],
                           generation_ran=False,preparation=prep,retries=0)
            else:
                write_immutable(reserved,dict(started_at=time.time(),interface=args.interface,seed=args.seed,decoding=decoding,sampling=sampling,schema_context=schema_context))
                print('GENERATE '+task['id'],flush=True)
                row = resident.evaluate(task,'ours',artifact,None,model,tokenizer,backend,
                    session_type,args.generation_seconds,args.seed,decoding=decoding,schema_context=schema_context,interface=args.interface,prompt_style=getattr(args,'prompt_style','upstream'),
                    checkpoint=lambda snap:write_immutable(args.output/'checkpoints'/task['id']/f'{time.time_ns()}.json',snap))
                row = finish_row(task,row,prep,'cold')
            row.update(reasoning=False,seed=args.seed,retries=0,condition='cold',decoding=decoding,sampling=sampling,schema_context=schema_context,
                       generation_interface=args.interface,prompt_style=getattr(args,'prompt_style','upstream'))
            write_immutable(result_path,row)
            print('RESULT '+task['id']+' '+row['status'],flush=True)
        finally:
            if artifact is not None:
                artifact.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tasks',type=Path,default=TASKS)
    parser.add_argument('--ids',nargs='+',default=None,help='Optional explicitly labeled diagnostic subset; default is all original60')
    parser.add_argument('--interface',choices=['json_stream','questions','semantic_questions'],default='json_stream')
    parser.add_argument('--prompt-style',choices=['upstream','extraction_complete'],default='upstream')
    parser.add_argument('--generation-seconds',type=float,default=300)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--decoding',choices=['sampled','greedy'],default='sampled')
    parser.add_argument('--schema-context',choices=['include','omit'],default='include')
    parser.add_argument('--source-revision',help='Verified source commit for a synced checkout without Git metadata')
    parser.add_argument('--preflight-only',action='store_true')
    args = parser.parse_args()
    from implementation.json_stream import validate_prompt_style
    validate_prompt_style(args.prompt_style,args.interface)
    resident.validate_schema_context(args.schema_context,args.interface)
    if args.generation_seconds <= 0:
        parser.error('generation-seconds must be positive')
    args.policy = policy_values({'max_value_bytes':4096})
    tasks = selected_tasks(args.tasks,args.ids)
    checks = preflight(tasks)
    if args.preflight_only:
        print(json.dumps(dict(tasks=[t['id'] for t in tasks],checks=checks,systems=['ours'])));return
    import torch
    import xgrammar as xgr
    from transformers import AutoTokenizer, AutoConfig, GenerationConfig, AutoModelForCausalLM
    from benchmarking.grammar_headroom import structured_generation_session as backend
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Exactly one visible GPU required')
    torch.set_num_threads(8)
    sources = list(Path('implementation').glob('*.py')) + [resident.COMPILER,resident.RUNTIME,
        resident.RUNTIME.with_name('mask-server'),Path(backend.__file__)]
    manifest = dict(protocol='ours-semantic-pilot-v1',systems=['ours'],model=resident.MODEL,
        model_revision=resident.REVISION,reasoning=False,interface=args.interface,prompt_style=args.prompt_style,
        seed=args.seed,decoding=args.decoding,schema_context=args.schema_context,sampling=resident.sampling_config(args.decoding),completion_policy=args.policy,
        generation_seconds=args.generation_seconds,repetitions=1,retries=0,
        cross_document_kv=False,within_document_kv=True,
        mask_measurement=('actual-full-local-mask-only' if args.interface=='semantic_questions' else 'interface-default'),
        tasks=[t['id'] for t in tasks],task_manifest_sha256=hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
        source_revision=args.source_revision or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        versions={p:importlib.metadata.version(p) for p in ('torch','transformers','xgrammar')},
        semantic_preflight=checks,comparison='saved historical correctness only; no paired timing claim')
    args.output.mkdir(parents=True,exist_ok=True)
    save_once(args.output/'manifest.json',manifest)
    tokenizer = AutoTokenizer.from_pretrained(resident.MODEL,revision=resident.REVISION)
    config = AutoConfig.from_pretrained(resident.MODEL,revision=resident.REVISION)
    generation = GenerationConfig.from_pretrained(resident.MODEL,revision=resident.REVISION)
    eos = set(generation.eos_token_id if isinstance(generation.eos_token_id,list) else [generation.eos_token_id])
    # Token-byte export only: no baseline grammar compilation or model generation.
    info = xgr.TokenizerInfo.from_huggingface(tokenizer,vocab_size=config.vocab_size,stop_token_ids=sorted(eos))
    vocabulary = args.output/'vocabulary.json'
    export_vocabulary(info,tokenizer,eos,vocabulary)
    start = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(resident.MODEL,revision=resident.REVISION,
        dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    write_immutable(args.output/'startups'/f'{time.time_ns()}.json',dict(
        model_load_seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(0)))
    session_type = resident.timed_session_class(backend)
    warmup = session_type(model,tokenizer,resident.MODEL,generation_seconds=60,instrument=True)
    warmup.generate(tokenizer.encode('Hello',add_special_tokens=False),1,phase='final')
    warmup.cache=warmup.logits=None
    del warmup
    run_tasks(args,tasks,tokenizer,vocabulary,config.vocab_size,model,backend,session_type)


if __name__=='__main__':main()
