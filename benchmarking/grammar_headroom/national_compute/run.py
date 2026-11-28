"""Separate National Compute ROCm cohort: 44 frozen schemas, four models, three native modes."""
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

from ..structured_generation_protocol import MODEL_REGISTRY, digest, schema_nodes
from ..structured_generation_manual import load_schema, MANUAL_VERSION
from .request import run_request, write
from .session import XGrammarEngine, LLGuidanceEngine

SUITE = Path('experiments/specs/structured_generation_headroom/suite44')
SYSTEMS = ('unconstrained','xgrammar','llguidance')


def load_inputs():
    payload = (SUITE/'tasks.json').read_bytes()
    seal = json.loads((SUITE/'selection_audit.json').read_text())['schema_manifest_sha256']
    if hashlib.sha256(payload).hexdigest() != seal:
        raise RuntimeError('Frozen 44-case manifest changed')
    tasks = json.loads(payload)
    if len(tasks) != 44 or len({t['task_id'] for t in tasks}) != 44:
        raise RuntimeError('Expected 44 unique schemas')
    inputs = {}
    for task in tasks:
        original, normalized, edits = load_schema(task)
        if task['cohort'] == 'easier':
            normalized = copy.deepcopy(original)
            for node, path in list(schema_nodes(normalized)):
                if 'format' in node:
                    edits.append(dict(rule='nonasserting-format',path=path+['format'],before=node.pop('format')))
        inputs[task['task_id']] = (original, normalized, edits)
    return tasks, inputs


def plan(tasks, phase):
    rows = []
    for model, revision in MODEL_REGISTRY:
        for task in tasks:
            task_id = task['task_id']
            if phase == 'pilot':
                pilot = {'benchmark-stress-35','benchmark-control-01'}
                if model == MODEL_REGISTRY[0][0]:
                    pilot |= {'benchmark-stress-12','benchmark-stress-36','benchmark-stress-37',
                              'benchmark-stress-39','benchmark-control-05','benchmark-control-09'}
                if task_id not in pilot:
                    continue
            offset = int(digest([model,task_id])[:8],16) % 3
            for order in range(3):
                cell = dict(model=model,revision=revision,task_id=task_id,system=SYSTEMS[(offset+order)%3],
                            phase='pilot' if phase=='pilot' else 'primary',seed=0)
                rows.append(dict(**cell,order=order,attempt_id=digest(['headroom44-v1',cell])[:24]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['pilot','full'], required=True)
    parser.add_argument('--platform', choices=['nationalcompute'], default='nationalcompute')
    parser.add_argument('--lease-end', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--worker-index', type=int, default=0)
    parser.add_argument('--session-deadline', type=int)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    tasks, inputs = load_inputs()
    cohort = plan(tasks,args.phase)
    task_index = {t['task_id']:i for i,t in enumerate(tasks)}
    model_index = {m:i for i,(m,_) in enumerate(MODEL_REGISTRY)}
    if not 0 <= args.worker_index < args.workers:
        parser.error('Invalid worker identity')
    cells = [c for c in cohort if (task_index[c['task_id']]*len(MODEL_REGISTRY)+model_index[c['model']])%args.workers==args.worker_index]
    if args.dry_run:
        print(json.dumps(dict(planned=len(cells),cohort=len(cohort),cells=cells),indent=2))
        return
    import torch
    import xgrammar
    import llguidance.hf
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('Requires an authorized GPU allocation')
    if (not torch.version.hip or 'MI355X' not in torch.cuda.get_device_name()
            or torch.cuda.device_count() != 1):
        raise RuntimeError('Expected one visible National Compute MI355X using ROCm')
    if not args.session_deadline or not time.time() < args.session_deadline <= args.lease_end-1800:
        raise RuntimeError('Future workload deadline must reserve 30 minutes before lease end')
    if len(os.sched_getaffinity(0)) != 8:
        raise RuntimeError('Expected exactly eight assigned CPU threads')
    torch.set_num_threads(8)
    args.output.mkdir(parents=True,exist_ok=False)
    paths = [*Path(__file__).parent.glob('*.py'),
             *Path(__file__).parent.parent.glob('*structured_generation*.py'),
             Path(__file__).parent.parent/'headroom44_model_files.py']
    representations = [*SUITE.glob('*.json'), *SUITE.glob('schemas/*.json'),
                       *Path('experiments/specs/structured_generation_headroom/manual/shared').glob('*.json'),
                       Path('experiments/specs/structured_generation_headroom/manual/schema_rewrites.json'),
                       *[Path(t['schema_path']) for t in tasks]]
    manifest = dict(experiment='structured_generation_headroom',cohort='headroom44-single-pass-v1',
        phase=args.phase, purpose='single_pass_performance_and_conformance',planned_cells=cells,cohort_cells=cohort,
        platform=args.platform,job_id=os.environ.get('SLURM_JOB_ID'),pod_id=os.environ.get('RUNPOD_POD_ID'),
        session_deadline=args.session_deadline,lease_end=args.lease_end,
        container_image=os.environ.get('HEADROOM_IMAGE_ID'),started_at=time.time(),
        normalization_version=MANUAL_VERSION,workers=args.workers,worker_index=args.worker_index,
        budgets=dict(reasoning=4096,final=4096),source_manifest_sha256=hashlib.sha256((SUITE/'tasks.json').read_bytes()).hexdigest(),
        score_profile='original schema; formats off; strict duplicate keys; one enclosing Markdown fence ignored',
        packages={p:importlib.metadata.version(p) for p in ['torch','transformers','xgrammar','llguidance','jsonschema']},
        code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        representation_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in representations},
        hardware=dict(gpu=torch.cuda.get_device_name(),gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                      cpu_model=(next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                                      if line.startswith('model name')),'Grace')),
                      cpu_affinity_count=len(os.sched_getaffinity(0)),torch_cpu_threads=torch.get_num_threads(),
                      cuda=torch.version.cuda,rocm=torch.version.hip,xgrammar_mask_backend='torch_compile',weight_dtype='bfloat16',attention_backend='sdpa'),
        timing_contract=dict(schema_cache='fresh compiler/cache per case; shared tokenizer metadata',
                             xgrammar_threads=8,xgrammar_cache=False,passes=1,reasoning_on=True,
                             sampling=dict(temperature=.6,top_p=.95,top_k=20),gpu_events='forward-only; no per-token explicit sync'),
        model_loading={})
    write(args.output/'status'/(str(time.time_ns())+'.json'),manifest)
    write(args.output/'input_snapshot.json',dict(
        implementation={p.name:p.read_text() for p in paths},
        original_schemas={t['task_id']:inputs[t['task_id']][0] for t in tasks},
        backend_schemas={t['task_id']:inputs[t['task_id']][1] for t in tasks},
        suite_manifest=tasks))
    for model_id, revision in MODEL_REGISTRY:
        own = [c for c in cells if c['model']==model_id]
        if not own:
            continue
        print('STAGE load',model_id,revision,flush=True)
        start = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(model_id,revision=revision)
        model = AutoModelForCausalLM.from_pretrained(model_id,revision=revision,dtype=torch.bfloat16,
                attn_implementation='sdpa',low_cpu_mem_usage=True,device_map={'':'cuda:0'}).eval()
        if model.dtype != torch.bfloat16 or model.config._attn_implementation != 'sdpa':
            raise RuntimeError('Model dtype/attention backend differs from frozen configuration')
        torch.cuda.synchronize()
        load_seconds = time.monotonic()-start
        service_start = time.monotonic()
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos,list) else [eos])
        service = dict(xgrammar=xgrammar.TokenizerInfo.from_huggingface(tokenizer,vocab_size=model.config.vocab_size,
                                                                       stop_token_ids=sorted(eos)),
                       llguidance=llguidance.hf.from_tokenizer(tokenizer,n_vocab=model.config.vocab_size))
        compiler = xgrammar.GrammarCompiler(service['xgrammar'],max_threads=8,cache_enabled=False)
        warm_schema = {'type':'object','properties':{'warmup':{'type':'boolean'}},'required':['warmup']}
        warm_engines = [XGrammarEngine(warm_schema,tokenizer,model.config.vocab_size,eos,compiler=compiler),
                        LLGuidanceEngine(warm_schema,tokenizer,model.config.vocab_size,eos,
                                         relaxed=False,info=service['llguidance'])]
        for engine in warm_engines:
            engine.mask(torch.zeros(model.config.vocab_size,device='cuda',dtype=torch.float32))
        torch.cuda.synchronize()
        del compiler, warm_engines, engine
        # All schemas must fit the same advertised input/output budgets before measurements.
        for cell in own:
            instruction = json.dumps(inputs[cell['task_id']][0])
            prompt_tokens = len(tokenizer.encode(instruction,add_special_tokens=False))
            # Prompted scratchpad repeats reasoning in the final prompt on Mistral.
            reserve = 8192 if model_id.startswith('Qwen/') else 12288
            if prompt_tokens+reserve+512 > model.config.max_position_embeddings:
                raise RuntimeError('Schema plus fixed budgets exceeds model context: '+cell['task_id'])
        with torch.inference_mode():
            model(input_ids=torch.tensor([[tokenizer.bos_token_id or 1]],device='cuda'),use_cache=False)
        torch.cuda.synchronize()
        manifest['model_loading'][model_id] = dict(seconds=load_seconds,
            service_initialization_seconds=time.monotonic()-service_start,
            ready_after_seconds=time.monotonic()-start)
        write(args.output/'status'/(str(time.time_ns())+'.json'),manifest)
        task_map = {t['task_id']:t for t in tasks}
        for cell in own:
            if args.session_deadline and time.time()+605>=args.session_deadline:
                raise RuntimeError('Allocation reserve reached; incomplete cohort preserved')
            print('CASE_START',cell['attempt_id'],cell['task_id'],cell['system'],flush=True)
            row = run_request(model,tokenizer,cell,task_map[cell['task_id']],{},reasoning_budget=4096,
                              final_budget=4096,service=service,task_input=inputs[cell['task_id']])
            write(args.output/'raw'/cell['attempt_id']/'final.json',row)
            print('CASE_DONE',cell['attempt_id'],row['status'],round(row['timings']['T_request'],2),flush=True)
            if row['status']=='runtime_failure':
                raise RuntimeError('Integration failure; raw record preserved')
        del row, model, tokenizer, service
        gc.collect()
        torch.cuda.empty_cache()
    manifest['finished_at'] = time.time()
    write(args.output/'run_manifest.json',manifest)


if __name__ == '__main__':
    main()
