"""Twelve-task resident artifact comparison. CPU preparation precedes GPU use.

Never provisions hardware. One resident model; fresh request KV; no retries.
"""
import argparse
from copy import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

from implementation.experiment1_gpu import (MODEL, REVISION, SAMPLING, load_tasks,
    instruction, baseline_prompt, classify_exception, classify_ours, timed_session_class)
from implementation.headroom_replay import write_immutable, export_vocabulary
from implementation.prepared_schema import PreparedSchema
from implementation.run_semantic_tasks import exact_json, parse_json, COMPILER, RUNTIME
from implementation.schema_validation import validator_for
from implementation.artifact_memory import MemoryProbe
from implementation.completion_certificate import CompletionUncertified

SYSTEMS = ('ours', 'xgrammar_ordered', 'xgrammar_any_order', 'llguidance', 'unconstrained')


def sampling_config(decoding="sampled"):
    """Return actual sampler settings without mutating the shared defaults."""
    if decoding == "sampled":
        return dict(SAMPLING)
    if decoding == "greedy":
        return dict(SAMPLING, do_sample=False, temperature=1., top_p=1., top_k=0)
    raise ValueError("UNKNOWN_DECODING: " + str(decoding))


def validate_schema_context(schema_context, interface):
    if schema_context not in {"include", "omit"}:
        raise ValueError("UNKNOWN_SCHEMA_CONTEXT: " + str(schema_context))
    if schema_context == "omit" and interface not in {"semantic_questions", "json_stream"}:
        raise ValueError("SCHEMA_CONTEXT_OMIT_REQUIRES_STREAM_OR_SEMANTIC_QUESTIONS")


class BaselineArtifacts:
    """Own shared tokenizer preprocessing and immutable per-schema preparations."""
    def __init__(self, tokenizer, vocab_size, eos):
        import xgrammar as xgr
        import llguidance.hf
        self.vocab_size, self.eos = vocab_size, eos
        start = time.monotonic()
        self.info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size,
                                                     stop_token_ids=sorted(eos))
        # Do not let preparing one ordering variant subsidize the other variant.
        self.compilers = {name:xgr.GrammarCompiler(self.info, max_threads=1, cache_enabled=True)
                          for name in ('xgrammar_ordered', 'xgrammar_any_order')}
        middle = time.monotonic()
        self.llinfo = llguidance.hf.from_tokenizer(tokenizer, n_vocab=vocab_size)
        self.timings = dict(xgrammar_seconds=middle-start, llguidance_seconds=time.monotonic()-middle)
        self.tokenizer = tokenizer

    def prepare(self, system, schema):
        from benchmarking.grammar_headroom.structured_generation_session import LLGuidanceEngine
        if system.startswith('xgrammar'):
            from benchmarking.grammar_headroom.structured_generation_session import SchemaRejected
            try:
                return self.compilers[system].compile_json_schema(schema, strict_mode=False,
                    any_order=system == 'xgrammar_any_order')
            except (ValueError, RuntimeError) as error:
                raise SchemaRejected(str(error)) from error
        return LLGuidanceEngine(schema, self.tokenizer, self.vocab_size, self.eos,
                                relaxed=False, info=self.llinfo)

    def instantiate(self, system, artifact):
        from benchmarking.grammar_headroom.structured_generation_session import XGrammarEngine
        if system.startswith('xgrammar'):
            import xgrammar as xgr
            engine = XGrammarEngine.__new__(XGrammarEngine)
            engine.compiled = artifact
            engine.matcher = xgr.GrammarMatcher(artifact)
            engine.bits = xgr.allocate_token_bitmask(1, self.vocab_size)
            return engine
        engine = copy(artifact)
        engine.matcher = artifact.matcher.deep_copy()
        return engine


class MeasuredMask:
    """Measure pre-top-k/p temperature-scaled mass; invoke actual mask once."""
    def __init__(self, engine, eos, temperature):
        self.engine, self.eos, self.temperature = engine, eos, temperature
        self.steps = []

    def mask(self, logits):
        import torch
        original = logits.clone()
        probe = torch.zeros_like(logits)
        self.engine.mask(probe)
        allowed = torch.isfinite(probe)
        if ((probe != 0) & allowed).any():
            raise RuntimeError('MASK_MODIFIED_ALLOWED_LOGITS')
        probabilities = torch.softmax(original.float() / (self.temperature or 1), dim=-1)
        if not torch.isfinite(probabilities).all():
            raise RuntimeError('NONFINITE_PREMASK_DISTRIBUTION')
        import base64
        import zlib
        import numpy as np
        packed = np.packbits(allowed.detach().cpu().numpy(), bitorder='little').tobytes()
        self.steps.append(dict(argmax_token=int(original.argmax().item()),
            mask_bits_zlib_base64=base64.b64encode(zlib.compress(packed)).decode('ascii'),
            mask_encoding='zlib-base64-packbits-little', mask_vocab_size=int(allowed.numel()),
            mask_packed_sha256=hashlib.sha256(packed).hexdigest(),
            removed_mass=float(probabilities[~allowed].sum().item()),
            argmax_blocked=not bool(allowed[original.argmax()].item()),
            eos_allowed=any(bool(allowed[t].item()) for t in self.eos),
            allowed_tokens=int(allowed.sum().item())))
        logits.copy_(original.masked_fill(~allowed, -float('inf')))

    def accept(self, token):
        self.engine.accept(token)
        self.steps[-1]['token'] = int(token)

    @property
    def metrics(self):
        total = sum(s['removed_mass'] for s in self.steps)
        return dict(per_step=self.steps, removed_mass_sum=total,
            removed_mass_mean=total/len(self.steps) if self.steps else 0,
            distribution=('temperature_before_mask_and_top_k_top_p' if self.temperature
                          else 'raw_logit_softmax_for_greedy'))


def preparation_failure(error):
    message = str(error)
    if isinstance(error, CompletionUncertified) and message == 'TOKEN_FIELDWISE_COMPLETION_UNCERTIFIED':
        return dict(status='compiler_rejection', error=message,
                    error_type=type(error).__name__,
                    detail=dict(phase='aot_token_certification', code=message, path=error.path))
    if message.startswith('SCHEMA_PREPARATION_FAILED: '):
        detail = parse_json(message.split(': ', 1)[1])
        # Retain the compiler's exact distinction rather than relabel every error.
        resource_codes = {'RESOURCE_PROFILE_UNAVAILABLE', 'RESOURCE_CAPACITY_UNAVAILABLE',
                          'NO_INSTANCE_WITHIN_LIMITS', 'EMPTY_WITHIN_GENERATION_DOMAIN'}
        status = ('preparation_failure' if detail.get('phase') or detail.get('code') in resource_codes
                  else 'compiler_rejection')
        return dict(status=status, detail=detail, error=message)
    if getattr(error, 'status', None) == 'unsupported_schema':
        return dict(status='compiler_rejection', error=message)
    return dict(status='preparation_failure', error=message, error_type=type(error).__name__)


def check_baseline_reuse(baselines, system, artifact, loaded=None):
    """Exercise fresh clones on identical prefixes; never consume the template."""
    import torch
    reference = baselines.instantiate(system, artifact)
    fresh = baselines.instantiate(system, loaded if loaded is not None else artifact)
    prefixes = 0
    for _ in range(4):
        a = torch.zeros(baselines.vocab_size)
        b = torch.zeros_like(a)
        reference.mask(a)
        fresh.mask(b)
        if not torch.equal(a, b):
            raise AssertionError('REUSED_MASK_DIFFERS')
        tokens = torch.isfinite(a).nonzero().flatten().tolist()
        if not tokens:
            raise AssertionError('INITIAL_PREFIX_HAS_NO_CONTINUATION')
        token = next((t for t in tokens if t not in baselines.eos), tokens[0])
        prefixes += 1
        if token in baselines.eos:break
        reference.accept(token)
        fresh.accept(token)
    # Creating another request must still reproduce the initial mask.
    a, b = torch.zeros(baselines.vocab_size), torch.zeros(baselines.vocab_size)
    baselines.instantiate(system, artifact).mask(a)
    baselines.instantiate(system, loaded if loaded is not None else artifact).mask(b)
    if not torch.equal(a, b):raise AssertionError('REUSE_STATE_LEAK')
    return dict(equal_prefixes=prefixes, initial_state_reset=True)


def disk_check(system, artifact, path, baselines, vocabulary, tokenizer, vocab_size):
    """CPU-only diagnostic; deliberately not run before timed GPU generation."""
    if system == 'unconstrained':return dict(applicable=False)
    if system == 'llguidance':
        return dict(disk_compiled_artifact_available=False,
                    resident_check=check_baseline_reuse(baselines, system, artifact))
    started = time.monotonic()
    if system == 'ours':
        artifact.save(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:stream.write(artifact.serialize_json())
    saved = time.monotonic()
    if system == 'ours':
        with PreparedSchema.load(path, vocabulary, tokenizer, vocab_size) as loaded:
            load_seconds = time.monotonic()-saved
            if loaded.artifact != artifact.artifact or loaded._masks.registry != artifact._masks.registry:
                raise AssertionError('DISK_ARTIFACT_DIFFERS')
            check = dict(plan_and_registry_equal=True)
    else:
        import xgrammar as xgr
        loaded = xgr.CompiledGrammar.deserialize_json(path.read_text(), baselines.info)
        load_seconds = time.monotonic()-saved
        check = check_baseline_reuse(baselines, system, artifact, loaded)
    return dict(save_seconds=saved-started, load_seconds=load_seconds,
                artifact_bytes=path.stat().st_size, check=check)


def evaluate(task, system, artifact, baselines, model, tokenizer, backend, session_type, seconds, seed,
             checkpoint=None, interface="questions", prompt_style="upstream", decoding="sampled", schema_context="include", model_id=MODEL, model_revision=REVISION, weight_precision="bf16", template_bundle=None, baseline_forced_tokens=False, context_mode=None, request_started_at=None):
    if type(baseline_forced_tokens) is not bool:
        raise ValueError('baseline_forced_tokens must be a boolean')
    if baseline_forced_tokens and system not in {'xgrammar_ordered', 'xgrammar_any_order', 'llguidance'}:
        raise ValueError('FORCED_BASELINE_REQUIRES_XGRAMMAR_OR_LLGUIDANCE')
    from implementation.json_stream import validate_prompt_style
    validate_prompt_style(prompt_style, interface)
    if interface not in {"questions", "json_stream", "semantic_questions"}:
        raise ValueError("UNKNOWN_GENERATION_INTERFACE: "+interface)
    validate_schema_context(schema_context, interface)
    if system == 'ours' and interface == 'semantic_questions' and context_mode is None:
        context_mode = 'preserve'
    if context_mode is not None and (system != 'ours' or interface != 'semantic_questions' or context_mode not in {'sequential','independent','preserve'}):
        raise ValueError('STATIC_CONTEXT_REQUIRES_OURS_SEMANTIC_QUESTIONS')
    from implementation.prompt_model_catalog import precision_settings
    precision = precision_settings(weight_precision)
    sampling = sampling_config(decoding)
    backend.seed_phase(seed)
    session = session_type(model, tokenizer, model_id, generation_seconds=seconds, instrument=True)
    if checkpoint is not None:
        session.checkpoint = checkpoint
    session.config.update(sampling)
    events = {}
    generation_memory = None
    def observe(event):
        nonlocal generation_memory, memory
        events[event] = time.monotonic()
        if event == 'generator_ready':
            # Include prompt construction/tokenization in the generation deadline.
            session.generation_started = events[event]
            session.deadline = events[event] + seconds
        elif event == 'validation_start':
            generation_memory = memory.finish()
            memory = MemoryProbe()
    row = dict(id=task['id'], system=system, model=model_id, model_revision=model_revision, weight_precision=weight_precision, precision=precision, reasoning=False, mask_mode=2 if system=='ours' else None,
               schema=task['schema'], original_input=task['input'], retries=0, prompt_style=prompt_style,
               decoding=decoding, sampling=sampling, schema_context=schema_context,
               baseline_forced_tokens=baseline_forced_tokens,
               artifact_cache='resident', generation_cap_seconds=seconds, generation_ran=True)
    if context_mode is not None:
        row['context_mode'] = context_mode
    if template_bundle is not None:
        if interface != 'semantic_questions' or system != 'ours':
            raise ValueError('TEMPLATE_REQUIRES_SEMANTIC_QUESTIONS')
        row['template_sha256'] = template_bundle.sha256
    engine = None
    session.sync()
    memory = MemoryProbe()
    gpu_memory = None
    if model is not None and model.device.type == 'cuda':
        import torch
        torch.cuda.reset_peak_memory_stats(model.device)
        gpu_memory = dict(baseline_allocated_bytes=torch.cuda.memory_allocated(model.device),
                          baseline_reserved_bytes=torch.cuda.memory_reserved(model.device))
    started = time.monotonic()
    try:
        if system == 'ours':
            generate = (artifact.generate_stream if interface == 'json_stream' else
                        artifact.generate_semantic if interface == 'semantic_questions' else artifact.generate)
            row['generation_interface'] = interface
            options = ({'prompt_style': prompt_style, 'schema_context': schema_context} if interface == 'json_stream' else
                       {'schema_context': schema_context, **({'template_bundle': template_bundle} if template_bundle is not None else {})} if interface == 'semantic_questions' else {})
            if context_mode is not None:
                options['context_mode'] = context_mode
            result = generate(session, instruction(task), task_id=task['id'], observer=observe, **options)
            row.update(generation=result, output=result.get('output', ''),
                       schema_valid=result['schema_valid'], status=classify_ours(result))
            if interface in {'json_stream', 'semantic_questions'}:
                row['sampled_tokens'] = result.get('sampled_tokens', 0)
                row['inserted_tokens'] = result.get('inserted_tokens', 0)
                row['mask_metrics'] = result.get('mask_metrics')
                row['artifact_reuse'] = result.get('artifact_reuse')
        else:
            if system != 'unconstrained':
                engine = MeasuredMask(baselines.instantiate(system, artifact), session.eos,
                    sampling['temperature'] if sampling['do_sample'] else 0.)
            observe('generator_ready')
            prompt = baseline_prompt(task)
            row['prompt'] = prompt
            ids = tokenizer.apply_chat_template([dict(role='user', content=prompt)], tokenize=True,
                add_generation_prompt=True, enable_thinking=False, date_string='09 Nov 2026')
            if baseline_forced_tokens:
                from implementation.forced_baseline_generation import generate_forced_baseline
                call = generate_forced_baseline(session, ids, engine=engine, system=system,
                    token_bytes=baselines.info.decoded_vocab)
            else:
                call = session.generate(ids, None, phase='final', engine=engine)
            complete = call['finish_reason'] == 'eos'
            row['output'] = tokenizer.decode(call['output_ids'][:-1] if complete else call['output_ids'],
                                             skip_special_tokens=False)
            observe('generation_done')
            observe('validation_start')
            if complete:
                try:
                    value = parse_json(row['output'])
                    errors = [dict(message=e.message, path=list(e.path), keyword=e.validator)
                              for e in validator_for(task['schema']).iter_errors(value)]
                    row.update(schema_valid=not errors, validation_errors=errors,
                               status='schema_invalid' if errors else 'valid_completion')
                except (ValueError, TypeError) as error:
                    row.update(status='invalid_json', schema_valid=False, error=str(error))
            else:
                row['status'] = 'answer_exhaustion'
            observe('validation_done')
    except Exception as error:
        row.update(status=classify_exception(error), error=str(error), error_type=type(error).__name__)
        if getattr(error, 'status', None) == 'execution_configuration_rejected':
            row.update(context_certificate=error.certificate, generation_ran=False)
    finally:
        session.sync()
        ended = time.monotonic()
        done = events.get('generation_done', ended)
        ready = events.get('generator_ready')
        row['timing'] = dict(resident_request_seconds=done-started,
            initialization_seconds=(ready or done)-started,
            generation_seconds=done-ready if ready is not None else None,
            validation_seconds=(events.get('validation_done', ended)-events['validation_start']
                                if 'validation_start' in events else None),
            validated_request_seconds=ended-started)
        if 'context_admission_start' in events:
            row['timing']['context_admission_seconds'] = events.get('context_admission_done', ended)-events['context_admission_start']
        if request_started_at is not None:
            row['timing']['warm_compilation_to_fulfillment_seconds'] = done-request_started_at
            row['timing']['cold_generation_with_static_artifact_seconds'] = done-started
            row['timing']['boundaries'] = dict(request_started_at=request_started_at,
                artifact_ready_request_started_at=started, fulfillment_at=done)
        row['calls'], row['work'] = session.calls, session.counters
        row['components'] = session.measured_components()
        final_memory = memory.finish()
        row['cpu_memory'] = generation_memory if generation_memory is not None else final_memory
        row['cpu_memory_scope'] = 'request_setup_and_generation_excluding_validation'
        if generation_memory is not None:
            row['validation_cpu_memory'] = final_memory
        if gpu_memory is not None:
            gpu_memory.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(model.device),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved(model.device))
            row['gpu_memory'] = gpu_memory
        row['generated_tokens'] = sum(len(c['output_ids']) for c in session.calls)
        row['output_bytes'] = len(row.get('output', '').encode())
        if system == 'ours':
            if interface == 'json_stream':
                row['generation_ran'] = any(c.get('model_call_started',False) for c in session.calls)
                row['sampled_tokens'] = sum(c.get('sampled_tokens',0) for c in session.calls)
                row['inserted_tokens'] = sum(c.get('inserted_tokens',0) for c in session.calls)
                if session.calls:
                    row['mask_metrics'] = session.calls[-1].get('mask_metrics')
                if row.get('generation',{}).get('result',{}).get('phase') == 'stream_setup':
                    row['status'] = 'preparation_failure'
            else:
                row['native_cache_stats'] = artifact._holes.client.command(op='cache_stats', id='stats')
                if interface == 'semantic_questions':
                    from implementation.sequential_holes import aggregate_mask_metrics
                    row['mask_metrics'] = aggregate_mask_metrics(session.calls)
        if engine is not None:
            row['mask_metrics'] = engine.metrics
        if baseline_forced_tokens:
            row['sampled_tokens'] = sum(len(c.get('sampled_ids', [])) for c in session.calls)
            row['inserted_tokens'] = sum(len(span['token_ids']) for c in session.calls
                                         for span in c.get('forced_spans', []))
            row['mask_mass_scope'] = 'sampled_positions_only'
            if engine is not None:
                row['mask_metrics']['scope'] = row['mask_mass_scope']
                row['mask_metrics']['steps'] = len(engine.steps)
            for name in ('forced_proposal_host_seconds', 'forced_prefill_wall_seconds'):
                row['timing'][name] = sum(c.get(name, 0.) for c in session.calls)
        if 'output' not in row and session.calls:
            row['partial_output'] = tokenizer.decode(session.calls[-1]['output_ids'], skip_special_tokens=False)
        session.cache = session.logits = None
    try:
        from implementation.semantic_scoring import score
        row['semantic_score'] = score(task, dict(status='success', value=parse_json(row['output']))) if row.get('output') else {'status':'not_scored'}
    except (ValueError, TypeError, KeyError) as error:
        row['semantic_score'] = dict(status='not_scored', detail=str(error))
    return row


def clear_loop(row):
    if row.get('status') != 'generation_deadline':return False
    text = row.get('partial_output', row.get('output',''))
    inside, escaped = False, False
    for char in text:
        if escaped:escaped=False
        elif inside and char == chr(92):escaped=True
        elif char == '"':inside=not inside
    return not inside and len(text)-len(text.rstrip()) >= 1024


def run_paired(args, tasks, tokenizer, config, baselines, vocabulary, backend):
    import torch
    import xgrammar as xgr
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Requires exactly one authorized visible GPU')
    start=time.monotonic()
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    write_immutable(args.output/'model-load.json',dict(seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(0)))
    session_type=timed_session_class(backend)
    warmup=session_type(model,tokenizer,MODEL,generation_seconds=60,instrument=True)
    warmup.generate(tokenizer.encode('Hello',add_special_tokens=False),1,phase='final')
    warmup.cache=warmup.logits=None
    del warmup
    # Prime backend GPU kernels on a non-study schema; do not charge a one-time
    # Triton JIT to the first study schema and call it a compilation-cache win.
    kernel_warmup={}
    for system in ('xgrammar_ordered','llguidance'):
        start=time.monotonic()
        template=baselines.prepare(system,{'type':'null'})
        engine=baselines.instantiate(system,template)
        engine.mask(torch.zeros(config.vocab_size,device=model.device))
        torch.cuda.synchronize()
        kernel_warmup[system]=time.monotonic()-start
        del engine,template
    write_immutable(args.output/'backend-warmup.json',kernel_warmup)
    for index,task in enumerate(tasks):
        order=SYSTEMS[index%len(SYSTEMS):]+SYSTEMS[:index%len(SYSTEMS)]
        for system in order:
            name=task['id']+'__'+system
            artifact=None
            write_immutable(args.output/'started'/f'{name}__cold.json',dict(started_at=time.time()))
            torch.cuda.synchronize()
            memory=MemoryProbe()
            started=time.monotonic()
            try:
                if system=='ours':
                    artifact=PreparedSchema.prepare(task['schema'],vocabulary,tokenizer,config.vocab_size,
                                                    mask_mode=2,measure_mass=True)
                elif system.startswith('xgrammar'):
                    baselines.compilers[system]=xgr.GrammarCompiler(baselines.info,max_threads=1,cache_enabled=True)
                    artifact=baselines.prepare(system,task['schema'])
                elif system=='llguidance':artifact=baselines.prepare(system,task['schema'])
                prep=dict(status='prepared',preparation_seconds=time.monotonic()-started)
                if system=='ours':prep['detail']=artifact.timings
            except Exception as error:
                prep=dict(preparation_failure(error),preparation_seconds=time.monotonic()-started)
            prep['cpu_memory']=memory.finish()
            write_immutable(args.output/'preparation'/f'{name}.json',prep)
            print(name+' preparation: '+str(prep['status']),flush=True)
            cold=None
            try:
                for condition in ('cold','resident'):
                    cell=name+'__'+condition
                    if condition=='resident':
                        write_immutable(args.output/'started'/f'{cell}.json',dict(started_at=time.time()))
                    if prep['status']!='prepared':
                        row=dict(id=task['id'],system=system,status=prep['status'],preparation=prep,generation_ran=False)
                    elif condition=='resident' and clear_loop(cold):
                        row=dict(id=task['id'],system=system,status='not_run_known_loop',generation_ran=False,
                                 reason='Cold deadline had >=1024 trailing whitespace characters outside a JSON string')
                    else:
                        row=evaluate(task,system,artifact,baselines,model,tokenizer,backend,session_type,
                            args.generation_seconds,args.seed,checkpoint=lambda snap,cell=cell:write_immutable(
                                args.output/'checkpoints'/cell/f'{time.time_ns()}.json',snap))
                        # Explicitly compose disjoint measured phases, not a hidden recompilation.
                        row['timing']['schema_preparation_seconds']=prep['preparation_seconds'] if condition=='cold' else 0.
                        row['timing']['total_seconds']=row['timing']['validated_request_seconds']+row['timing']['schema_preparation_seconds']
                        row['preparation']=prep if condition=='cold' else {'status':'cache_hit','preparation_seconds':0.}
                    row.update(condition=condition,artifact_cache=condition,seed=args.seed,reasoning=False,retries=0)
                    write_immutable(args.output/'evaluations'/f'{cell}.json',row)
                    print(cell+': '+row['status']+' '+str(row.get('timing',{})),flush=True)
                    if condition=='cold':cold=row
            finally:
                if system=='ours' and artifact is not None:artifact.close()
            if system.startswith('xgrammar'):
                baselines.compilers[system]=None
            del artifact


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cpu-only', action='store_true')
    p.add_argument('--skip-disk-checks', action='store_true', help='CPU preparation and resident baseline checks only')
    p.add_argument('--ids', nargs='+')
    p.add_argument('--generation-seconds', type=float, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--source-revision')
    args = p.parse_args()
    if args.generation_seconds <= 0:
        p.error('generation seconds must be positive')
    if args.skip_disk_checks and not args.cpu_only:
        p.error('--skip-disk-checks requires --cpu-only')
    tasks = load_tasks()
    # Include a schema accepted by llguidance in the first two real pilot tasks.
    tasks.sort(key=lambda t: (0 if t['id']=='S06' else 1 if t['id']=='S11' else 2))
    if args.ids:
        unknown = set(args.ids)-{t['id'] for t in tasks}
        if unknown:p.error('Unknown tasks: '+str(unknown))
        tasks = [t for t in tasks if t['id'] in args.ids]
    import torch
    import xgrammar
    from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, GenerationConfig
    from benchmarking.grammar_headroom import structured_generation_session as backend
    torch.set_num_threads(8)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(protocol='paired-artifact-v2', model=MODEL, revision=REVISION,
        reasoning=False, sampling=SAMPLING, seed=args.seed, generation_seconds=args.generation_seconds,
        systems=SYSTEMS, tasks=[t['id'] for t in tasks], cpu_only=args.cpu_only,
        skip_disk_checks=args.skip_disk_checks,
        source_revision=args.source_revision or subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
        source_hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (Path(__file__), Path('implementation/prepared_schema.py'), Path('implementation/sequential_holes.py'),
             Path('implementation/runtime_session.py'), Path('implementation/artifact_memory.py'),
             COMPILER, RUNTIME, RUNTIME.with_name('mask-server'))},
        versions={n:importlib.metadata.version(n) for n in ('torch','transformers','xgrammar','llguidance')},
        xgrammar_threads=1, cross_document_kv=False, within_document_kv=True)
    write_immutable(args.output/'manifest.json', manifest)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    generation_config = GenerationConfig.from_pretrained(MODEL, revision=REVISION)
    eos_value = generation_config.eos_token_id
    eos = set(eos_value if isinstance(eos_value, list) else [eos_value])
    baselines = BaselineArtifacts(tokenizer, config.vocab_size, eos)
    write_immutable(args.output/'shared-setup.json', baselines.timings)
    vocabulary = args.output/'vocabulary.json'
    export_vocabulary(baselines.info, tokenizer, eos, vocabulary)
    if not args.cpu_only:
        return run_paired(args,tasks,tokenizer,config,baselines,vocabulary,backend)
    artifacts, records = {}, {}
    try:
        for task in tasks:
            for system in SYSTEMS:
                key = (task['id'], system)
                print(f'Preparing {key}', flush=True)
                memory = MemoryProbe()
                started = time.monotonic()
                try:
                    if system == 'ours':
                        artifact = PreparedSchema.prepare(task['schema'], vocabulary, tokenizer,
                                                          config.vocab_size, mask_mode=2, measure_mass=True)
                    elif system == 'unconstrained':
                        artifact = None
                    else:
                        artifact = baselines.prepare(system, task['schema'])
                    artifacts[key] = artifact
                    row = dict(status='prepared', preparation_seconds=time.monotonic()-started)
                    if system == 'ours':row['detail'] = artifact.timings
                except Exception as error:
                    row = dict(preparation_failure(error), preparation_seconds=time.monotonic()-started)
                row['cpu_memory'] = memory.finish()
                records[key] = row
                write_immutable(args.output/'preparation'/f'{task["id"]}__{system}.json', row)
                print(f'  {row["status"]} {row["preparation_seconds"]:.2f}s', flush=True)
                if args.cpu_only and key in artifacts:
                    # A diagnostic failure is fatal, not a schema rejection.
                    memory = MemoryProbe()
                    try:
                        if args.skip_disk_checks:
                            check = (check_baseline_reuse(baselines, system, artifacts[key])
                                if system not in ('ours','unconstrained') else dict(disk_checked=False))
                        else:
                            check = disk_check(system, artifacts[key],
                                args.output/'bundles'/f'{task["id"]}__{system}.json',
                                baselines, vocabulary, tokenizer, config.vocab_size)
                    finally:
                        usage = memory.finish()
                    check['save_load_check_cpu_memory'] = usage
                    write_immutable(args.output/'reuse-checks'/f'{task["id"]}__{system}.json', check)
        if args.cpu_only:
            print('CPU preparation complete', flush=True)
            return
    finally:
        for (task_id, system), artifact in artifacts.items():
            if system == 'ours':artifact.close()


if __name__ == '__main__':
    main()
