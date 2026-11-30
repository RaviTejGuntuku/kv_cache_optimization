"""Frozen feature60 ours/XGrammar comparison: fresh KV, no failed-cell retries."""
import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
import time
from pathlib import Path

from implementation import resident_experiment as resident
from implementation import targeted60_experiment as shared
from implementation import feature_coverage60_scoring as scoring
from implementation.headroom_replay import write_immutable, export_vocabulary
from implementation.run_semantic_tasks import parse_json, COMPILER, RUNTIME, COMPILED_SCHEMA_CACHE
from implementation.prompt_template_bundle import load_template_bundle
from implementation.prompt_model_catalog import pinned_revision, weight_loading_options, precision_settings, require_text_causal_config

TASKS = Path('experiments/specs/feature_coverage60_candidate/tasks.json')
TASK_SHA = '0b1a81ad582e311bfb432f8bc1215f811427fed7e026161891f0c5f6ac44b295'
TEMPLATE_SHA = '5d7839d99f8a77970e2170d9f2a9fc8ffe78d097479d1f948343abc9a94b5030'
MODELS = {'Qwen/Qwen3-8B':'bf16','Qwen/Qwen3-14B':'bf16',
          'mistralai/Mistral-7B-Instruct-v0.3':'bf16','mistralai/Mistral-Nemo-Instruct-2407':'nf4'}
SYSTEMS = ('ours','xgrammar_ordered')
TEMPLATE = Path('experiments/specs/prompt_optimization_tacc/typed_seed_template.json')


def template():
    bundle=load_template_bundle(TEMPLATE)
    if bundle.sha256!=TEMPLATE_SHA:raise ValueError('FROZEN_TEMPLATE_CHANGED')
    return bundle


def selected_tasks(path=TASKS, ids=None):
    if shared.digest(path)!=TASK_SHA:raise ValueError('FROZEN_TASK_MANIFEST_CHANGED')
    tasks=json.loads(Path(path).read_text())['tasks']
    if len(tasks)!=60 or len({t['id'] for t in tasks})!=60:raise ValueError('EXPECTED_60_DISTINCT_TASKS')
    if ids:
        wanted=ids.split(',') if isinstance(ids,str) else ids
        if len(wanted)!=len(set(wanted)) or set(wanted)-{t['id'] for t in tasks}:
            raise ValueError('INVALID_SELECTED_TASK_IDS')
        tasks=[t for t in tasks if t['id'] in wanted]
    return tasks


def schedule(tasks,repetitions,through_repetition=None,systems=SYSTEMS):
    end=repetitions if through_repetition is None else min(repetitions,through_repetition+1)
    for rep in range(end):
        for index,task in enumerate(tasks):
            shift=(index+rep)%len(systems)
            for system in systems[shift:]+systems[:shift]:
                conditions=('uncached',) if system=='unconstrained' else (
                    ('cold','resident') if (index+rep+systems.index(system))%2==0 else ('resident','cold'))
                yield rep,task,system,conditions


def finish_row(task,row,prep,condition):
    timing=row.setdefault('timing',{})
    cost=prep['preparation_seconds'] if condition=='cold' else 0.
    timing['schema_preparation_seconds']=cost
    if 'resident_request_seconds' in timing:timing['output_latency_seconds']=timing['resident_request_seconds']+cost
    if 'validated_request_seconds' in timing:timing['total_with_validation_seconds']=timing['validated_request_seconds']+cost
    row['preparation']=prep if condition=='cold' else dict(status='not_applicable' if condition=='uncached' else 'cache_hit',preparation_seconds=0.)
    row['legacy_semantic_score']=row.pop('semantic_score',None)
    started=time.monotonic()
    wire=row.get('output') if row.get('status') in {'valid_completion','schema_invalid','invalid_json'} else None
    framing='whole_response'
    # Semantic extraction is independent of schema conformance, but only completed
    # responses are scored. This never repairs the schema-validity outcome.
    if wire is not None:
        match=re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n```\s*',wire,re.DOTALL|re.IGNORECASE)
        if match:wire=match.group(1);framing='single_json_fence'
        try:result=scoring.score(task,parse_json(wire))
        except (ValueError,TypeError) as error:result=dict(status='unscored',passed=None,reason='uninterpretable_document',error=str(error))
    else:result=dict(status='unscored',passed=None,reason='no_complete_document')
    row['semantic_score']=result;row['semantic_extraction']=framing if wire is not None else None
    timing['semantic_scoring_seconds']=time.monotonic()-started
    row['joint_valid']=row.get('schema_valid') is True and result.get('passed') is True
    return row


def prepare(task,system,baselines,vocabulary,tokenizer,config,policy):
    COMPILED_SCHEMA_CACHE.clear()
    artifact,info=shared.prepare(task,system,baselines,vocabulary,tokenizer,config.vocab_size,policy)
    info['fresh_schema_preparation']=True
    if artifact is not None:
        start=time.monotonic()
        if system=='ours':
            info['artifact_identity']=dict(plan_sha256=artifact.manifest['source_artifact_sha256'],compatibility=artifact.identity)
            info['effective_completion_policy']=artifact.policy
        elif system=='xgrammar_ordered':
            info['artifact_identity']=dict(serialized_sha256=hashlib.sha256(artifact.serialize_json().encode()).hexdigest())
        else:
            info['artifact_identity']=dict(grammar_sha256=hashlib.sha256(artifact.grammar.encode()).hexdigest(),
                                           compiled_parser_serialization_available=False)
        info['identity_seconds']=time.monotonic()-start
        info['preparation_seconds']+=info['identity_seconds']
    return artifact,info


def close_artifact(system,artifact,baselines):
    if system=='ours' and artifact is not None:artifact.close()
    if system=='xgrammar_ordered':baselines.compilers[system]=None


def prompt_options(args):
    mode = getattr(args, 'context_mode', None)
    if mode is None:
        return dict(interface='semantic_questions',schema_context='omit',template_bundle=template())
    if mode not in {'independent','sequential'}:
        raise ValueError('UNKNOWN_CONTEXT_MODE')
    return dict(interface='semantic_questions',schema_context='omit',context_mode=mode)


def run(args,tasks,baselines,vocabulary,tokenizer,config,model,backend,session_type):
    ours_options=prompt_options(args)
    through_task=getattr(args,'through_task',None)
    stage_tasks=tasks if through_task is None else tasks[:through_task+1]
    for rep,task,system,conditions in schedule(stage_tasks,args.repetitions,args.through_repetition,args.systems):
        artifact=None;prep=None;preparation_record=None
        try:
            for condition in conditions:
                target=shared.cell_path(args.output,rep,task['id'],system,condition)
                if target.exists():continue
                stem=f'{task["id"]}__{system}__{condition}'
                reservation=args.output/f'rep-{rep}'/'started'/f'{stem}.json'
                common=dict(id=task['id'],system=system,condition=condition,artifact_cache=condition,
                            repetition=rep,model=args.model,seed=0,reasoning=False,retries=0)
                if reservation.exists():
                    write_immutable(target,dict(common,status='interrupted',generation_ran=None,
                        note='Reserved cell interrupted; no automatic retry'))
                    continue
                # Never silently shorten the common document deadline to fit a lease.
                if time.time()+args.generation_seconds>=args.session_deadline:return False
                print(f'CELL_START rep={rep} task={task["id"]} system={system} condition={condition}',flush=True)
                write_immutable(reservation,dict(common,started_at=time.time()))
                if system=='unconstrained':prep=dict(status='prepared',preparation_seconds=0.)
                elif condition=='cold' or prep is None:
                    close_artifact(system,artifact,baselines);artifact=None
                    artifact,prep=prepare(task,system,baselines,vocabulary,tokenizer,config,args.completion_policy)
                    preparation_record=args.output/f'rep-{rep}'/'preparation'/f'{stem}.json'
                    write_immutable(preparation_record,prep)
                if prep['status']!='prepared':
                    row=dict(status=prep['status'],generation_ran=False,timing={},preparation_failure=prep)
                elif time.time()+args.generation_seconds>=args.session_deadline:
                    row=dict(status='not_run_session_limit',generation_ran=False,timing={},
                             note='Preparation completed, but less than one full document window remains')
                else:
                    options=ours_options if system=='ours' else {}
                    row=resident.evaluate(task,system,artifact,baselines,model,tokenizer,backend,
                        session_type,args.generation_seconds,0,decoding='greedy',model_id=args.model,
                        model_revision=args.revision,weight_precision=args.weight_precision,
                        baseline_forced_tokens=system in {'xgrammar_ordered','llguidance'},
                        checkpoint=lambda snap,rep=rep,stem=stem:write_immutable(
                            args.output/f'rep-{rep}'/'checkpoints'/stem/f'{time.time_ns()}.json',snap),**options)
                row=finish_row(task,row,prep,condition);row.update(common)
                row['artifact_preparation_record']=str(preparation_record.relative_to(args.output)) if preparation_record else None
                write_immutable(target,row)
                print(f'CELL_DONE rep={rep} task={task["id"]} system={system} condition={condition} status={row["status"]} latency={row["timing"].get("output_latency_seconds")} semantic={row["semantic_score"]["status"]}',flush=True)
        finally:close_artifact(system,artifact,baselines)
    return len(stage_tasks)==len(tasks) and (args.through_repetition is None or args.through_repetition>=args.repetitions-1)


def preflight(tasks):
    # Exercise exactly the Decimal-preserving parser used for generated output.
    results={t['id']:scoring.score(t,parse_json(json.dumps(t['reference']))) for t in tasks}
    bad={k:v for k,v in results.items() if v.get('passed') is not True}
    if bad:raise ValueError('REFERENCE_SCORING_PREFLIGHT: '+json.dumps(bad))
    return dict(references_checked=len(results),rubric_version=scoring.VERSION)


def disk_checks(args,tasks,baselines,vocabulary,tokenizer,config):
    for task in tasks:
        for system in args.systems:
            if system=='unconstrained':continue
            target=args.output/'disk-checks'/f'{task["id"]}__{system}.json'
            if target.exists():continue
            artifact,prep=prepare(task,system,baselines,vocabulary,tokenizer,config,args.completion_policy)
            try:
                if prep['status']!='prepared':row=dict(status=prep['status'],preparation=prep)
                else:
                    memory=resident.MemoryProbe()
                    try:
                        row=resident.disk_check(system,artifact,args.output/'bundles'/f'{task["id"]}__{system}.json',
                            baselines,vocabulary,tokenizer,config.vocab_size)
                    finally:usage=memory.finish()
                    row.update(status='checked',preparation=prep,cpu_memory=usage,
                               os_page_cache='uncontrolled; immediate save followed by load')
                write_immutable(target,row)
            finally:close_artifact(system,artifact,baselines)


def manifest(args,tasks):
    paths=set(Path('implementation').glob('*.py'))
    paths.update(Path('implementation/compiler').glob('*.ml*'))
    paths.update(Path('implementation/runtime').glob('*.[ch]pp'))
    paths.update([COMPILER,RUNTIME,RUNTIME.with_name('mask-server'),TASKS,TEMPLATE,
                  Path('benchmarking/grammar_headroom/structured_generation_session.py')])
    paths.update(Path('experiments/specs/targeted_semantic60').glob('*.json'))
    context_mode=getattr(args,'context_mode',None)
    from implementation.context_admission import VERSION as context_version
    return dict(protocol='feature60-short-context-v1' if context_mode else 'feature60-v1',platform='RunPod',model=args.model,revision=args.revision,
        precision=precision_settings(args.weight_precision),tasks=[t['id'] for t in tasks],
        task_manifest_sha256=shared.digest(args.tasks),template=None if context_mode else template().to_dict(),
        template_sha256=None if context_mode else TEMPLATE_SHA,context_mode=context_mode,
        prompt_backend=context_version if context_mode else 'typed-seed-template',
        rubric_version=scoring.VERSION,systems=args.systems,conditions=dict(constrained=['cold','resident'],unconstrained=['uncached']),
        repetitions=args.repetitions,generation_seconds=args.generation_seconds,seed=0,reasoning=False,
        decoding='greedy',schema_context_ours='omit',interface_ours='semantic_questions',mask_mode=2,
        baseline_forced_tokens=True,xgrammar_any_order=False,xgrammar_threads=1,
        completion_policy=args.completion_policy,cross_document_kv=False,
        within_document_kv='initial_source_prefix_only' if context_mode=='independent' else True,
        source_revision=args.source_revision or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_hashes={str(p):shared.digest(p) for p in sorted(paths) if p.is_file()},
        versions={p:importlib.metadata.version(p) for p in ('torch','transformers','xgrammar','llguidance','tokenizers')},
        container_digest=args.container_digest,primary_latency='preparation if cold + setup + generation; validation/scoring separate')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--tasks',type=Path,default=TASKS)
    p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--revision')
    p.add_argument('--weight-precision',choices=('bf16','nf4'))
    p.add_argument('--through-task',type=int,help='Stop after this zero-based task index; retain full manifest for continuation')
    p.add_argument('--context-mode',choices=('independent','sequential'),
                   help='Use certified short questions; omit to reproduce the frozen legacy interface')
    p.add_argument('--ids',help='Comma-separated original IDs; absent means all60')
    p.add_argument('--systems',default=','.join(SYSTEMS),help='ours,xgrammar_ordered; optionally unconstrained')
    p.add_argument('--repetitions',type=int,default=1);p.add_argument('--through-repetition',type=int)
    p.add_argument('--generation-seconds',type=float,default=300)
    p.add_argument('--max-value-bytes',type=int,default=4096,
                   help='Declared execution limit; use a new result directory when changing it')
    p.add_argument('--session-deadline',type=float,default=float('inf'),help='Unix lease deadline; required for GPU')
    p.add_argument('--source-revision');p.add_argument('--container-digest')
    p.add_argument('--dry-run',action='store_true');p.add_argument('--disk-only',action='store_true')
    args=p.parse_args()
    args.systems=tuple(args.systems.split(','))
    if len(set(args.systems))!=len(args.systems) or not args.systems or set(args.systems)-{'ours','xgrammar_ordered','unconstrained'}:p.error('Invalid systems')
    args.revision=pinned_revision(args.model,args.revision)
    if args.revision!=pinned_revision(args.model):p.error('Frozen model revision required')
    args.weight_precision=args.weight_precision or MODELS[args.model]
    if args.weight_precision!=MODELS[args.model]:p.error('Frozen model precision required')
    if args.repetitions not in (1,2,3) or args.generation_seconds!=300 or (args.through_repetition is not None and not 0<=args.through_repetition<args.repetitions):p.error('Frozen study limits required')
    from implementation.completion_certificate import policy_values
    args.completion_policy=policy_values({'max_value_bytes':args.max_value_bytes})
    tasks=selected_tasks(args.tasks,args.ids);checks=preflight(tasks)
    if args.through_task is not None and not 0<=args.through_task<len(tasks):p.error('Invalid through-task index')
    if args.dry_run:
        print(json.dumps(dict(model=args.model,revision=args.revision,precision=args.weight_precision,
            tasks=[t['id'] for t in tasks],cells=sum(len(c) for _,_,_,c in schedule(tasks,args.repetitions,args.through_repetition,args.systems)),
            template_sha256=None if args.context_mode else template().sha256,
            context_mode=args.context_mode,preflight=checks)));return
    if not args.container_digest:p.error('--container-digest is required')
    if not args.disk_only and args.session_deadline==float('inf'):p.error('--session-deadline required for GPU execution')
    args.output.mkdir(parents=True,exist_ok=True)
    for name,version in [('xgrammar','0.2.8'),('llguidance','1.9.1')]:
        if importlib.metadata.version(name)!=version:raise ValueError('BACKEND_VERSION_CHANGED: '+name)
    shared.save_once(args.output/'manifest.json',manifest(args,tasks))
    from transformers import AutoTokenizer,AutoConfig,GenerationConfig,AutoModelForCausalLM
    import torch
    from benchmarking.grammar_headroom import structured_generation_session as backend
    torch.set_num_threads(8)
    tokenizer=AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    config=AutoConfig.from_pretrained(args.model,revision=args.revision);require_text_causal_config(config)
    generation=GenerationConfig.from_pretrained(args.model,revision=args.revision)
    raw_eos=generation.eos_token_id;eos=set(raw_eos if isinstance(raw_eos,list) else [raw_eos])
    memory=resident.MemoryProbe()
    baselines=resident.BaselineArtifacts(tokenizer,config.vocab_size,eos)
    shared_memory=memory.finish()
    startup=args.output/'startups'/str(time.time_ns())
    shared.save_once(args.output/'model-tokenizer.json',dict(context=config.max_position_embeddings,
        tokenizer_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        chat_template=tokenizer.chat_template,eos=sorted(eos),vocab_size=config.vocab_size))
    write_immutable(startup/'shared-setup.json',dict(timings=baselines.timings,cpu_memory=shared_memory,context=config.max_position_embeddings,
        config=config.to_dict(),generation_config=generation.to_dict(),chat_template=tokenizer.chat_template,
        tokenizer_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),eos=sorted(eos)))
    vocabulary=args.output/'vocabulary.json'
    if not vocabulary.exists():export_vocabulary(baselines.info,tokenizer,eos,vocabulary)
    shared.save_once(args.output/'vocabulary-identity.json',dict(sha256=shared.digest(vocabulary)))
    if args.disk_only:
        disk_checks(args,tasks,baselines,vocabulary,tokenizer,config);return
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one visible GPU required')
    started=time.monotonic()
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,
        **weight_loading_options(args.weight_precision),attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    write_immutable(startup/'model-load.json',dict(seconds=time.monotonic()-started,gpu=torch.cuda.get_device_name(0),
        device_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        actual_dtype=str(model.dtype),context=model.config.max_position_embeddings))
    session_type=resident.timed_session_class(backend)
    warmup=session_type(model,tokenizer,args.model,generation_seconds=60,instrument=True)
    warmup.generate(tokenizer.encode('Hello',add_special_tokens=False),1,phase='final');warmup.cache=warmup.logits=None
    del warmup
    if 'xgrammar_ordered' in args.systems:
        artifact=baselines.prepare('xgrammar_ordered',{'type':'null'})
        engine=baselines.instantiate('xgrammar_ordered',artifact)
        started=time.monotonic();engine.mask(torch.zeros(config.vocab_size,device=model.device));torch.cuda.synchronize()
        write_immutable(startup/'kernel-warmup.json',dict(xgrammar_seconds=time.monotonic()-started))
        del engine,artifact
    if run(args,tasks,baselines,vocabulary,tokenizer,config,model,backend,session_type):
        shared.save_once(args.output/'GPU_FINISHED.json',dict(status='complete'))
    else:
        write_immutable(startup/'STAGE_STOPPED.json',dict(through_repetition=args.through_repetition,stopped_at=time.time()))


if __name__=='__main__':main()
