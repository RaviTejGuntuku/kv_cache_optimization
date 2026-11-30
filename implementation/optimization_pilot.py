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
from implementation.prompt_model_catalog import pinned_revision, require_text_causal_config, adapt_context, chat_policy, precision_settings, weight_loading_options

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
    weight_precision = getattr(args, "weight_precision", "bf16")
    precision_settings(weight_precision)
    model_id = getattr(args, "model", resident.MODEL)
    model_revision = pinned_revision(model_id, getattr(args, "revision", None))
    for task in tasks:
        result_path = args.output/'evaluations'/f'{task["id"]}.json'
        reserved = args.output/'started'/f'{task["id"]}.json'
        if result_path.exists():
            continue
        if reserved.exists():
            write_immutable(result_path, dict(id=task['id'], system='ours', status='interrupted',
                generation_ran=None, retries=0, model=model_id, model_revision=model_revision, weight_precision=weight_precision, decoding=decoding, sampling=sampling, schema_context=schema_context, note='Reserved cell not rerun automatically'))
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
                write_immutable(reserved,dict(started_at=time.time(),model=model_id,model_revision=model_revision,weight_precision=weight_precision,interface=args.interface,seed=args.seed,decoding=decoding,sampling=sampling,schema_context=schema_context))
                print('GENERATE '+task['id'],flush=True)
                row = resident.evaluate(task,'ours',artifact,None,model,tokenizer,backend,
                    session_type,args.generation_seconds,args.seed,model_id=model_id,model_revision=model_revision,weight_precision=weight_precision,decoding=decoding,schema_context=schema_context,interface=args.interface,prompt_style=getattr(args,'prompt_style','upstream'),
                    checkpoint=lambda snap:write_immutable(args.output/'checkpoints'/task['id']/f'{time.time_ns()}.json',snap))
                row = finish_row(task,row,prep,'cold')
            row.update(model=model_id,model_revision=model_revision,weight_precision=weight_precision,reasoning=False,seed=args.seed,retries=0,condition='cold',decoding=decoding,sampling=sampling,schema_context=schema_context,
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
    parser.add_argument('--model',default=resident.MODEL)
    parser.add_argument('--weight-precision',choices=['bf16','nf4'],default='bf16')
    parser.add_argument('--revision',help='Immutable model commit; known models have pinned defaults')
    parser.add_argument('--decoding',choices=['sampled','greedy'],default='sampled')
    parser.add_argument('--schema-context',choices=['include','omit'],default='include')
    parser.add_argument('--source-revision',help='Verified source commit for a synced checkout without Git metadata')
    parser.add_argument('--preflight-only',action='store_true')
    args = parser.parse_args()
    args.revision = pinned_revision(args.model, args.revision)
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
    config = AutoConfig.from_pretrained(args.model,revision=args.revision)
    require_text_causal_config(config)
    tokenizer = AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    generation = GenerationConfig.from_pretrained(args.model,revision=args.revision)
    eos = set(generation.eos_token_id if isinstance(generation.eos_token_id,list) else [generation.eos_token_id])
    if None in eos:
        raise ValueError('MODEL_EOS_REQUIRED')
    # Verify the actual conversation shape before allocating model weights.
    messages = [dict(role='user',content='source')]
    if args.interface != 'json_stream':
        messages = [dict(role='system',content='protocol')] + messages
        messages += [dict(role='assistant',content='1'),dict(role='user',content='next question')]
    if args.interface != 'json_stream':
        messages = adapt_context(messages, args.model)
    tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                  enable_thinking=False,date_string='09 Nov 2026')
    template = tokenizer.get_chat_template()
    manifest = dict(protocol='ours-semantic-pilot-v1',systems=['ours'],model=args.model,
        model_revision=args.revision,weight_precision=args.weight_precision,precision=precision_settings(args.weight_precision),reasoning=False,interface=args.interface,prompt_style=args.prompt_style,
        seed=args.seed,decoding=args.decoding,schema_context=args.schema_context,sampling=resident.sampling_config(args.decoding),completion_policy=args.policy,
        generation_seconds=args.generation_seconds,repetitions=1,retries=0,
        cross_document_kv=False,within_document_kv=True,
        mask_measurement=('actual-full-local-mask-only' if args.interface=='semantic_questions' else 'interface-default'),
        tasks=[t['id'] for t in tasks],task_manifest_sha256=hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
        source_revision=args.source_revision or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        model_metadata=dict(model_type=config.model_type,architectures=config.architectures,
            loader='AutoModelForCausalLM',context_tokens=config.max_position_embeddings,chat_policy=chat_policy(args.model),
            vocab_size=config.vocab_size,tokenizer_size=len(tokenizer),eos_token_ids=sorted(eos),
            tokenizer_class=type(tokenizer).__name__,chat_template_sha256=hashlib.sha256(template.encode()).hexdigest(),
            generation_config=generation.to_dict(),chat_template_kwargs=dict(enable_thinking=False,date_string='09 Nov 2026')),
        versions={p:importlib.metadata.version(p) for p in (('torch','transformers','xgrammar','bitsandbytes') if args.weight_precision=='nf4' else ('torch','transformers','xgrammar'))},
        semantic_preflight=checks,comparison='saved historical correctness only; no paired timing claim')
    args.output.mkdir(parents=True,exist_ok=True)
    save_once(args.output/'manifest.json',manifest)
    # Token-byte export only: no baseline grammar compilation or model generation.
    info = xgr.TokenizerInfo.from_huggingface(tokenizer,vocab_size=config.vocab_size,stop_token_ids=sorted(eos))
    vocabulary = args.output/'vocabulary.json'
    export_vocabulary(info,tokenizer,eos,vocabulary)
    start = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,
        **weight_loading_options(args.weight_precision),attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    loaded_4bit = bool(getattr(model, 'is_loaded_in_4bit', False))
    if loaded_4bit != (args.weight_precision == 'nf4'):
        raise RuntimeError('LOADED_WEIGHT_PRECISION_MISMATCH')
    write_immutable(args.output/'startups'/f'{time.time_ns()}.json',dict(
        model_load_seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(0),
        model=args.model,model_revision=args.revision,weight_precision=args.weight_precision,
        is_loaded_in_4bit=loaded_4bit,model_dtype=str(model.dtype),
        quantization_config=(model.config.quantization_config.to_dict() if hasattr(model.config.quantization_config,'to_dict') else model.config.quantization_config) if hasattr(model.config,'quantization_config') else None))
    session_type = resident.timed_session_class(backend)
    warmup = session_type(model,tokenizer,args.model,generation_seconds=60,instrument=True)
    warmup.generate(tokenizer.encode('Hello',add_special_tokens=False),1,phase='final')
    warmup.cache=warmup.logits=None
    del warmup
    run_tasks(args,tasks,tokenizer,vocabulary,config.vocab_size,model,backend,session_type)


if __name__=='__main__':main()
