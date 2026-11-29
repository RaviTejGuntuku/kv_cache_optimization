"""Single-GPU correctness comparison on unchanged development tasks.

This uses a transparent serial Transformers loop, not a serving throughput test.
No retries, reference answers in prompts, or silent schema rewriting. Native-hole
masks and unmasked holes are distinct experimental conditions.
"""
import argparse
import importlib.metadata
import hashlib
from decimal import Decimal
import json
from pathlib import Path
import time

from implementation.schema_validation import validator_for
from benchmarking.grammar_headroom.hole_prompt_templates import render
from implementation.live_pilot import execute
from implementation.mask_client import MaskClient
from implementation.mask_union import MaskUnion
from implementation.request_cache import RequestCache
from implementation.semantic_scoring import score as semantic_score
from implementation.run_semantic_tasks import FAILURES, COMPILED_SCHEMA_CACHE
from implementation.model_prompt import render_compact,render_concise,render_prefix,render_evidence_check,render_conformance,render_conformance_local,CONFORMANCE_POLICY
from implementation.run_semantic_tasks import exact_json,parse_final,COMPILER,RUNTIME,invoke,compile_schema
import tempfile
from contextlib import nullcontext, ExitStack
from collections import OrderedDict
from implementation.tests.check_contract_tasks import MANIFEST,verify

MODEL='Qwen/Qwen3-4B'
REVISION='1cfa9a7208912126459214e8b04321603b3df60c'


class GenerationFailure(RuntimeError):
    def __init__(self,code,metadata,wire=''):
        super().__init__(code);self.code=code;self.metadata=metadata;self.wire=wire


class Decoder:
    def __init__(self,model,tokenizer,max_context=16384):
        self.model=model;self.tokenizer=tokenizer;self.max_context=max_context

    def generate(self,prompt,max_tokens,mask=None,reasoning=False):
        import torch
        wire=self.tokenizer.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,
                                               add_generation_prompt=True,enable_thinking=reasoning)
        ids=self.tokenizer.encode(wire,add_special_tokens=False)
        if len(ids)+max_tokens>self.max_context:raise ValueError('CONTEXT_LIMIT_EXCEEDED')
        x=torch.tensor([ids],device=self.model.device);cache=None;generated=[];answer_tokens=[];mass=[];started=time.perf_counter()
        thinking=reasoning;prelude=True;framing_tokens=0
        think_end=self.tokenizer.convert_tokens_to_ids('</think>') if reasoning else None
        if reasoning and think_end is None:raise ValueError('TOKENIZER_HAS_NO_REASONING_BOUNDARY')
        for step in range(max_tokens):
            if step and step%256==0:print("DECODE",step,"reasoning" if thinking else "final",flush=True)
            with torch.inference_mode():
                out=self.model(input_ids=x,past_key_values=cache,use_cache=True)
                cache=out.past_key_values;scores=out.logits[:,-1,:].float()
                # Chat-template separators belong to transport, not a value or
                # failure branch. Charge their tokens before initializing masks.
                if not thinking and prelude:
                    candidate=int(scores.argmax(-1).item())
                    decoded=self.tokenizer.decode([candidate],skip_special_tokens=False)
                    if decoded and not decoded.strip(' \t\r\n'):
                        generated.append(candidate);framing_tokens+=1
                        x=torch.tensor([[candidate]],device=self.model.device)
                        continue
                    prelude=False
                if mask is not None and not thinking:
                    if hasattr(mask,'initialize'):mask.initialize(max_tokens-step)
                    denominator=torch.logsumexp(scores,dim=-1)
                    scores=mask(scores,answer_tokens)
                    mass.append(float((torch.logsumexp(scores,dim=-1)-denominator).exp().item()))
                if not torch.isfinite(scores).any():raise RuntimeError('EMPTY_TOKEN_MASK')
                token=int(scores.argmax(-1).item())
            generated.append(token)
            if thinking:
                if token==self.tokenizer.eos_token_id:raise RuntimeError('REASONING_ENDED_WITHOUT_FINAL')
                if token==think_end:thinking=False
            else:answer_tokens.append(token)
            if token==self.tokenizer.eos_token_id:
                return dict(wire=self.tokenizer.decode(answer_tokens[:-1],skip_special_tokens=False),
                    metadata=dict(input_tokens=len(ids),output_tokens=len(generated),reasoning_tokens=len(generated)-len(answer_tokens)-framing_tokens,framing_tokens=framing_tokens,seconds=time.perf_counter()-started,finish='eos',retained_mass=mass))
            x=torch.tensor([[token]],device=self.model.device)
        raise GenerationFailure('TOKEN_LIMIT_EXCEEDED',dict(input_tokens=len(ids),output_tokens=len(generated),
            reasoning_tokens=len(generated)-len(answer_tokens)-framing_tokens,framing_tokens=framing_tokens,seconds=time.perf_counter()-started,finish='length'),
            self.tokenizer.decode(answer_tokens,skip_special_tokens=False))


class BaselineMask:
    def __init__(self,engine,schema,tokenizer,vocab_size):
        self.engine=engine;self.warnings=[];self.consumed=0
        if engine.startswith('xgrammar'):
            import xgrammar as xg
            info=xg.TokenizerInfo.from_huggingface(tokenizer,vocab_size=vocab_size,stop_token_ids=[tokenizer.eos_token_id])
            compiler=xg.GrammarCompiler(info,max_threads=1,cache_enabled=False)
            compiled=compiler.compile_json_schema(schema,strict_mode=False,any_order=(engine=='xgrammar_any_order'))
            self.compiled=compiled
            self.matcher=xg.GrammarMatcher(compiled);self.bits=xg.allocate_token_bitmask(1,vocab_size)
        else:
            import llguidance
            import llguidance.hf
            info=llguidance.hf.from_tokenizer(tokenizer,n_vocab=vocab_size,eos_token=tokenizer.eos_token_id)
            grammar=llguidance.LLMatcher.grammar_from_json_schema(json.dumps(schema),defaults='{"lenient":false,"coerce_one_of":false}')
            self.matcher=llguidance.LLMatcher(info,grammar);self.warnings=self.matcher.get_grammar_warnings()
            if self.matcher.is_error():raise ValueError(self.matcher.get_error())

    def reset(self):
        result=self.matcher.reset()
        if result is False or (self.engine=='llguidance' and self.matcher.is_error()):
            raise RuntimeError('MASK_RESET_FAILED')
        self.consumed=0

    def __call__(self,scores,generated):
        import torch
        for token in generated[self.consumed:]:
            if self.engine.startswith('xgrammar'):
                if not self.matcher.accept_token(token):raise RuntimeError('MASK_ACCEPT_FAILED')
            else:
                self.matcher.consume_token(token)
                if self.matcher.is_error():raise RuntimeError(self.matcher.get_error())
            self.consumed+=1
        if self.engine.startswith('xgrammar'):
            import xgrammar as xg
            self.matcher.fill_next_token_bitmask(self.bits)
            # Explicit unpacking keeps this diagnostic independent of optional CUDA extensions.
            ids=torch.arange(scores.shape[1],device=scores.device)
            words=self.bits[0].to(scores.device).long()
            allowed=((words[ids//32]>>(ids%32))&1).bool()
        else:
            bias=self.matcher.compute_logit_bias()
            if self.matcher.is_error():raise RuntimeError(self.matcher.get_error())
            allowed=torch.tensor(list(bias),device=scores.device)==200
        return scores.masked_fill(~allowed[None,:],-float('inf'))


class HoleMasks:
    """Native scalar masks; explicit syntax-only baseline for free extra objects.

    Tables are cached per hole-domain specification. Dynamic table preparation
    is measured separately; this prototype does not yet move every table AOT.
    """
    def __init__(self,vocabulary,tokenizer,vocab_size,max_value_bytes=8192,domain_cache_entries=32):
        if domain_cache_entries<1:raise ValueError("domain_cache_entries must be positive")
        vocabulary_config=json.loads(Path(vocabulary).read_text())
        self.vocabulary_bytes=[v.encode('utf-8') if isinstance(v,str) else bytes(v)
                               for v in vocabulary_config['vocabulary']]
        self.eos_id=vocabulary_config['eos_id']
        self.client=MaskClient(vocabulary);self.tokenizer=tokenizer;self.vocab_size=vocab_size
        self.domains=OrderedDict();self.serial=0;self.prepare_seconds=0;self.max_value_bytes=max_value_bytes
        self.domain_serial=0;self.domain_cache_entries=domain_cache_entries
        self.domain_hits=0;self.domain_misses=0;self.domain_evictions=0

    def close(self):self.client.close()

    def prewarm(self):
        """Prepare shared lexical tables before requests; report this AOT cost."""
        started=time.perf_counter()
        for spec in [dict(kind='string',max_value_bytes=self.max_value_bytes),
                     dict(kind='number',integer=False,max_value_bytes=self.max_value_bytes),
                     dict(kind='number',integer=True,max_value_bytes=self.max_value_bytes),
                     dict(kind='finite',values=['!FAIL '+code for code in sorted(FAILURES)])]:
            self.domain(spec)
        elapsed=time.perf_counter()-started;self.prepare_seconds+=elapsed
        return elapsed

    def cache_info(self):
        return dict(hits=self.domain_hits,misses=self.domain_misses,evictions=self.domain_evictions,
                    entries=len(self.domains),capacity=self.domain_cache_entries)

    def domain(self,spec):
        key=json.dumps(spec,sort_keys=True)
        if key in self.domains:
            self.domain_hits+=1;self.domains.move_to_end(key)
            return self.domains[key]
        self.domain_misses+=1;self.domain_serial+=1
        name='domain-'+str(self.domain_serial)
        result=self.client.command(op='compile',id=name,spec=spec)
        if result['status']!='compiled':raise RuntimeError(result)
        self.domains[key]=name
        if len(self.domains)>self.domain_cache_entries:
            _,old=self.domains.popitem(last=False)
            dropped=self.client.command(op='drop',id=old)
            if dropped['status']!='dropped':raise RuntimeError(dropped)
            self.domain_evictions+=1
        return name

    def make(self,decision,tokens,allow_semantic_failure=True):
        value,kind=self.make_value(decision,tokens)
        if not allow_semantic_failure:return value,kind
        try:
            failure=self.make_native(dict(kind="finite",values=["!FAIL "+code for code in sorted(FAILURES)]),tokens,{})
        except Exception:
            if hasattr(value,"cancel"):value.cancel()
            raise
        return MaskUnion([value,failure]),kind+"_or_failure"

    def make_value(self,decision,tokens):
        started=time.perf_counter();kind=decision['kind']
        if 'byte_dfa' not in decision and (decision.get('role')=='additional_properties' or decision.get('response_codec')=='json_value_text'):
            schema={'type':'object'} if decision.get('role')=='additional_properties' else {}
            result=BaselineMask('xgrammar',schema,self.tokenizer,self.vocab_size)
            self.prepare_seconds+=time.perf_counter()-started
            return result,'syntax_only_json'
        if 'byte_dfa' in decision:
            spec=dict(kind='dfa',byte_dfa=decision['byte_dfa'],max_value_bytes=decision['domain_max_bytes'] if 'domain_max_bytes' in decision else self.max_value_bytes)
        elif kind in ('CHOICE','PRESENCE'):
            spec=dict(kind='finite',values=[str(i) for i in range(len(decision['options']))])
        elif kind=='COUNT':spec=dict(kind='count',min_count=decision['min_count'],max_count=decision['max_count'])
        else:
            schema=decision['schema_constraints'];typ=schema['type']
            if typ=='string':
                spec=dict(kind='string',max_value_bytes=self.max_value_bytes)
                if schema.get('minLength',0):spec['min_chars']=schema['minLength']
                if 'maxLength' in schema:spec['max_chars']=schema['maxLength']
            elif typ in ('number','integer'):spec=dict(kind='number',integer=typ=='integer',max_value_bytes=self.max_value_bytes)
            else:raise ValueError('UNIMPLEMENTED_NATIVE_HOLE_MASK')
        return self.make_native(spec,tokens,decision),'native_'+spec['kind']

    def make_native(self,spec,tokens,decision):
        import torch
        started=time.perf_counter()
        domain=self.domain(spec)
        self.serial+=1;session='hole-'+str(self.serial)
        extra={'max_value_bytes':decision['max_value_bytes']} if spec['kind'] in ('string','number','dfa') else {}
        if decision.get('excluded_wires'):extra['excluded_wires']=decision['excluded_wires']
        state=self.client.command(op='start',id=session,domain=domain,max_tokens=tokens,**extra)
        self.prepare_seconds+=time.perf_counter()-started
        if state['status'] not in ('pending','no_completion_within_limits'):raise RuntimeError(state)
        consumed=0
        def mask(scores,generated):
            nonlocal consumed,state
            for token in generated[consumed:]:
                state=self.client.command(op='accept',id=session,token=token,position=state['position'],generation=state['generation'])
                consumed+=1
            if state['status']=='no_completion_within_limits':return torch.full_like(scores,-float('inf'))
            if state['status']!='pending':raise RuntimeError(('MASK_NOT_PENDING',state))
            allowed=state['allowed']
            result=torch.full_like(scores,-float('inf'));result[0,allowed]=scores[0,allowed]
            return result
        mask.cancel=lambda:self.client.command(op='cancel',id=session,generation=state['generation'])
        return mask


class DeferredHoleMask:
    def __init__(self,masks,decision,allow_semantic_failure=True):
        self.masks=masks;self.decision=decision;self.inner=None;self.kind=None;self.allow_semantic_failure=allow_semantic_failure
    def initialize(self,tokens):
        if self.inner is None:self.inner,self.kind=self.masks.make(self.decision,tokens,allow_semantic_failure=self.allow_semantic_failure)
    def __call__(self,scores,generated):return self.inner(scores,generated)
    def cancel(self):
        if self.inner is not None and hasattr(self.inner,'cancel'):self.inner.cancel()


BASELINE_BREVITY = (
    "Keep the document concise. Omit optional fields unless the request supplies or asks for them. "
    "Use the fewest array items and shortest values consistent with the schema and request. "
    "Do not invent extra nested structures. Finish as soon as all requirements are satisfied. "
    "Never omit required content or weaken a schema constraint. "
)


def baseline_prompt(task,conformance_only=False,brevity=False):
    if conformance_only:
        return (CONFORMANCE_POLICY+(" "+BASELINE_BREVITY if brevity else "")+" Return one complete JSON document satisfying the schema.\nRequest:\n"
                +task['input']['prompt_or_description']+"\nJSON Schema:\n"+json.dumps(task['schema'],ensure_ascii=False))
    return ('Complete the following request using only its supplied context and explicit instructions. '
            'For extraction, preserve all supplied facts including optional fields and preserve source order. '
            'Omit optional fields that have no supporting facts; never invent missing facts. '
            'If the request asks only for a conforming document and supplies no record facts, arbitrary valid values are allowed. '
            'Return one JSON document satisfying the supplied schema, without Markdown or commentary.\n\n'
            'Request:\n'+task['input']['prompt_or_description']+'\n\nJSON Schema:\n'+json.dumps(task['schema'],ensure_ascii=False))


def make_baseline_mask(system,schema,tokenizer,vocab_size):
    return None if system=='plain' else BaselineMask(system,schema,tokenizer,vocab_size)


def add_generation_arguments(parser):
    parser.add_argument('--max-tokens',type=int,default=2048)
    parser.add_argument('--max-hole-tokens',type=int,
                        help='Per-hole cap; default 256, or 2048 with reasoning')
    parser.add_argument('--max-output-bytes',type=int,default=8192)
    parser.add_argument('--max-holes',type=int,default=None,
                        help='Optional legacy experiment cap; default unlimited')
    parser.add_argument('--max-context',type=int,default=16384)
    parser.add_argument('--repeats',type=int,default=1,help='Independent sequential repetitions per task/system; not retries')
    parser.add_argument('--baseline-cache',choices=['off','shared'],default='off')
    parser.add_argument('--mask-cache',choices=['off','shared'],default='shared')
    parser.add_argument('--conformance-context',choices=['full','local'],default='full',
                        help='local is an experimental prompt ablation, not semantic-equivalent context pruning')
    parser.add_argument('--schema-cache',choices=['off','shared'],default='off',
                        help='off measures compilation each request; shared reuses successful compilations')


def resolve_generation_limits(args,parser):
    if args.max_hole_tokens is None:
        args.max_hole_tokens=2048 if args.reasoning else 256
    for name in ('max_tokens','max_hole_tokens','max_output_bytes','max_holes','max_context','repeats'):
        value=getattr(args,name)
        if value is not None and value<1:parser.error('--'+name.replace('_','-')+' must be positive')
    if args.max_tokens>=args.max_context:
        parser.error('--max-context must exceed --max-tokens to leave room for the prompt')
    return dict(document_tokens=args.max_tokens,hole_tokens=args.max_hole_tokens,
                output_bytes=args.max_output_bytes,holes=args.max_holes,context_tokens=args.max_context)


def main():
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--tasks',nargs='+')
    parser.add_argument('--systems',nargs='+',default=['ours_local_masks','plain','xgrammar','xgrammar_any_order','llguidance'])
    parser.add_argument('--manifest',type=Path,default=MANIFEST)
    parser.add_argument('--numeric-profile',type=json.loads,help='Explicit numeric constructor limits: significant_digits, min_order, max_order')
    parser.add_argument('--reasoning',action='store_true')
    parser.add_argument('--baseline-brevity',action='store_true',help='Explicit baseline prompt ablation: request concise schema-conforming documents')
    parser.add_argument('--conformance-only',action='store_true',help='Separate policy: valid values without semantic-abstention tokens')
    parser.add_argument('--evidence-gate',action='store_true',help='Experimental separate evidence classification before VALUE/COUNT holes')
    parser.add_argument('--prompt-style',choices=['prefix','concise','compact','legacy'],default='prefix')
    parser.add_argument('--vocabulary',type=Path)
    add_generation_arguments(parser)
    parser.add_argument('--model',default=MODEL)
    parser.add_argument('--revision',default=REVISION)
    args=parser.parse_args()
    generation_limits=resolve_generation_limits(args,parser)
    if args.conformance_context!='full' and not args.conformance_only:
        parser.error('--conformance-context local requires --conformance-only')
    if args.baseline_brevity and not args.conformance_only:
        parser.error("--baseline-brevity requires --conformance-only")
    if 'jsonformer' in args.systems and args.reasoning:parser.error('JSONformer native interface has no matched reasoning mode')
    if args.conformance_only and args.evidence_gate:parser.error("Conformance-only and evidence-gate policies conflict")
    if set(args.systems)-{'ours_local_masks','ours_unmasked_holes','xgrammar','xgrammar_any_order','llguidance','plain','jsonformer'}:parser.error('Unknown system')
    if 'ours_local_masks' in args.systems and args.vocabulary is None:parser.error('--vocabulary required for native masks')
    from implementation.task_manifest import load_manifest
    manifest=load_manifest(args.manifest)
    if not torch.cuda.is_available():raise RuntimeError('CUDA_REQUIRED: no implicit CPU experiment')
    tokenizer=AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    decoder=Decoder(model,tokenizer,args.max_context)
    baseline_cache=RequestCache(max_entries=32)
    tokenizer_identity=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
    holes=HoleMasks(args.vocabulary,tokenizer,model.config.vocab_size,args.max_output_bytes) if args.vocabulary else None
    mask_aot_seconds=holes.prewarm() if holes else 0
    report=dict(mask_aot_seconds=mask_aot_seconds,device=dict(name=torch.cuda.get_device_name(0),total_memory=torch.cuda.get_device_properties(0).total_memory),mask_server_sha256=hashlib.sha256(RUNTIME.with_name('mask-server').read_bytes()).hexdigest(),compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ['live_comparison.py','live_pilot.py','run_semantic_tasks.py','model_prompt.py','mask_union.py','semantic_scoring.py','schema_validation.py','jsonformer_baseline.py','schema_cache.py','request_cache.py']},mode='live_serial_correctness',model=args.model,revision=args.revision,seed=0,temperature=0,
        repetitions=args.repeats,baseline_cache_mode=args.baseline_cache,mask_cache_mode=args.mask_cache,conformance_context=args.conformance_context,tokenizer_sha256=tokenizer_identity,generation_limits=generation_limits,schema_cache_mode=args.schema_cache,max_generated_tokens=args.max_tokens,reasoning=args.reasoning,prompt_style='conformance' if args.conformance_only else args.prompt_style,completion_policy='conformance_only' if args.conformance_only else 'source_grounded',baseline_brevity=args.baseline_brevity,evidence_gate=args.evidence_gate,original_schemas=all(t.get('schema_origin','original')=='original' for t in manifest['tasks']),original_tasks=all(t.get('schema_origin','original')=='original' and t.get('task_origin','original')=='original' for t in manifest['tasks']),manifest=str(args.manifest),manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),retries=0,native_internal_retries={'jsonformer':'Upstream numeric retries retained and individually recorded'},numeric_profile=args.numeric_profile,
        versions={p:importlib.metadata.version(p) for p in ['torch','transformers','xgrammar','llguidance','jsonschema']+(['jsonformer'] if 'jsonformer' in args.systems else [])},results=[])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for task in manifest['tasks']:
        if args.tasks and task['id'] not in args.tasks:continue
        for system in args.systems:
            for repetition in range(args.repeats):
                with ExitStack() as request_resources:
                    print('START',task['id'],system,'repeat',repetition,flush=True);started=time.perf_counter()
                    if system.startswith('ours_') and holes is not None and args.mask_cache=='off':
                        holes.close()
                        holes=HoleMasks(args.vocabulary,tokenizer,model.config.vocab_size,args.max_output_bytes)
                        holes.prewarm()
                    baseline_cache_before=baseline_cache.info()
                    cache_before=COMPILED_SCHEMA_CACHE.info()
                    mask_cache_before=holes.cache_info() if holes else None
                    row=dict(repetition=repetition,id=task['id'],schema_origin=task.get('schema_origin','original'),task_origin=task.get('task_origin','original'),system=system,schema_sha256=task['schema_sha256'],target=task['target_outcome'])
                    try:
                        if task['target_outcome']!='valid_task_completion':
                            row['model_calls']=0
                            if system.startswith('ours_'):
                                with tempfile.TemporaryDirectory() as directory:
                                    source=Path(directory)/'schema';source.write_text(json.dumps(task['schema']))
                                    result=compile_schema(source,args.max_output_bytes,args.numeric_profile,use_cache=args.schema_cache=='shared')
                                row['result']={k:v for k,v in result.items() if k!='artifact'}
                                row['expected_rejection']=result.get('code')==task['target_outcome']
                            elif system in ('plain','jsonformer'):
                                row['result']=dict(status='not_applicable',note='No schema compiler; failure task not generated')
                            else:
                                BaselineMask(system,task['schema'],tokenizer,model.config.vocab_size)
                                row['result']=dict(status='compiled',note='Failure task: generation intentionally not attempted')
                            row['total_seconds']=time.perf_counter()-started
                            row['schema_cache_before']=cache_before;row['schema_cache_after']=COMPILED_SCHEMA_CACHE.info()
                            report['results'].append(row)
                            args.output.write_text(exact_json(report)+'\n');print('DONE',task['id'],system,row['result']['status'],flush=True)
                            continue
                        if system.startswith('ours_'):
                            remaining=args.max_tokens
                            def provider(packet,decision):
                                nonlocal remaining
                                print('HOLE',task['id'],system,packet['target'],decision['kind'],'remaining_tokens',remaining,flush=True)
                                if remaining<1:raise RuntimeError('DOCUMENT_TOKEN_LIMIT_EXCEEDED')
                                check=None
                                if args.evidence_gate and decision['kind'] in ('VALUE','COUNT'):
                                    gate_prompt=render_evidence_check(packet)
                                    gate=DeferredHoleMask(holes,dict(kind='CHOICE',options=list(range(6)))) if system=='ours_local_masks' else None
                                    try:check=decoder.generate(gate_prompt,min(args.max_hole_tokens,2048 if args.reasoning else 64,remaining),gate,reasoning=args.reasoning)
                                    except GenerationFailure as exc:
                                        remaining-=exc.metadata['output_tokens'];exc.prompt=gate_prompt;raise
                                    finally:
                                        if gate is not None:gate.cancel()
                                    check['prompt']=gate_prompt
                                    remaining-=check['metadata']['output_tokens']
                                    try:selection=parse_final(check['wire'])
                                    except ValueError:
                                        exc=GenerationFailure('MODEL_OUTPUT_INVALID',check['metadata'],check['wire']);exc.prompt=gate_prompt;raise exc
                                    if isinstance(selection,dict) and 'failure' in selection:
                                        return dict(wire=check['wire'],prompt=gate_prompt,metadata=check['metadata'])
                                    if type(selection) is not int or not 0<=selection<=5:
                                        exc=GenerationFailure('MODEL_OUTPUT_INVALID',check['metadata'],check['wire']);exc.prompt=gate_prompt;raise exc
                                    if selection:
                                        codes=['EVIDENCE_MISSING','EVIDENCE_AMBIGUOUS','SOURCE_SCHEMA_CONFLICT','ANSWER_OUTSIDE_LIMITS','MODEL_REFUSED']
                                        return dict(wire='!FAIL '+codes[selection-1],prompt=gate_prompt,
                                                    metadata=dict(check['metadata'],evidence_gate=check))
                                    if remaining<1:raise RuntimeError('DOCUMENT_TOKEN_LIMIT_EXCEEDED')
                                count=min(args.max_hole_tokens,remaining);mask=None;codec='unmasked' 
                                before=holes.prepare_seconds if holes else 0
                                if system=='ours_local_masks':mask=DeferredHoleMask(holes,decision,allow_semantic_failure=not args.conformance_only)
                                actual_prompt=(render_conformance_local(packet) if args.conformance_context=='local' else render_conformance(packet)) if args.conformance_only else {'prefix':render_prefix,'compact':render_compact,'concise':render_concise,'legacy':lambda packet:render(packet,encoder=exact_json)}[args.prompt_style](packet)
                                try:answer=decoder.generate(actual_prompt,count,mask,reasoning=args.reasoning)
                                except GenerationFailure as exc:
                                    remaining-=exc.metadata['output_tokens'];exc.prompt=actual_prompt;raise
                                finally:
                                    if mask is not None and hasattr(mask,'cancel'):mask.cancel()
                                if check is not None:answer['metadata']['evidence_gate']=check
                                answer['prompt']=actual_prompt
                                answer['metadata']['mask_kind']=mask.kind if mask is not None else codec
                                answer['metadata']['mask_prepare_seconds']=(holes.prepare_seconds-before) if holes else 0
                                remaining-=answer['metadata']['output_tokens']
                                return answer
                            case=dict(id=task['id'],schema=task['schema'],task=task['input']['prompt_or_description'],source='',max_output_bytes=args.max_output_bytes,numeric_profile=args.numeric_profile)
                            with COMPILED_SCHEMA_CACHE.disabled() if args.schema_cache=='off' else nullcontext():
                                row.update(execute(case,provider,max_holes=args.max_holes))
                            row['generated_tokens']=args.max_tokens-remaining
                        elif system=='jsonformer':
                            from implementation.jsonformer_baseline import generate
                            value,metadata=generate(model,tokenizer,task['schema'],baseline_prompt(task,args.conformance_only,args.baseline_brevity),args.max_tokens,max_context=args.max_context)
                            wire=exact_json(value);value=parse_final(wire)
                            row.update(wire=wire,metadata=metadata,generated_tokens=metadata['output_tokens'])
                            row['schema_valid']=validator_for(json.loads(json.dumps(task['schema']),parse_float=Decimal)).is_valid(value)
                            row['result']=dict(status='success',value=value)
                        else:
                            compile_start=time.perf_counter()
                            mask=None
                            if system!='plain':
                                key=(system,exact_json(task['schema']),tokenizer_identity,model.config.vocab_size,tokenizer.eos_token_id)
                                mask=request_resources.enter_context(baseline_cache.get(key,
                                    lambda:make_baseline_mask(system,task['schema'],tokenizer,model.config.vocab_size),
                                    lambda cached:cached.reset(),enabled=args.baseline_cache=='shared'))
                            row['compile_seconds']=time.perf_counter()-compile_start;row['warnings']=mask.warnings if mask else []
                            answer=decoder.generate(baseline_prompt(task,args.conformance_only,args.baseline_brevity),args.max_tokens,mask,reasoning=args.reasoning)
                            row.update(wire=answer['wire'],metadata=answer['metadata'])
                            value=parse_final(answer['wire'])
                            row['schema_valid']=validator_for(json.loads(json.dumps(task['schema']),parse_float=Decimal)).is_valid(value)
                            row['result']=dict(status='success',value=value)
                        # Exact reference equality is diagnostic only; most tasks allow alternatives.
                        if row['result']['status']=='success':
                            row['reference_exact_match_diagnostic']=row['result']['value']==parse_final(exact_json(task['reference']))
                        row['semantic_score']=semantic_score(task,row['result'])
                    except Exception as exc:
                        row['result']=dict(status='error',message=str(exc))
                        if hasattr(exc,'metadata'):row.update(metadata=exc.metadata,partial_wire=exc.wire)
                    request_resources.close()
                    row['total_seconds']=time.perf_counter()-started
                    row['baseline_cache_before']=baseline_cache_before;row['baseline_cache_after']=baseline_cache.info()
                    row['schema_cache_before']=cache_before;row['schema_cache_after']=COMPILED_SCHEMA_CACHE.info()
                    row['mask_domain_cache_before']=mask_cache_before
                    row['mask_domain_cache_after']=holes.cache_info() if holes else None
                    report['results'].append(row)
                    args.output.write_text(exact_json(report)+'\n');print('DONE',task['id'],system,row['result']['status'],flush=True)

    if holes:holes.close()


if __name__=='__main__':main()
