"""Prepare and execute the first SGLang pilot on unchanged benchmark T03.

No provisioning. Preparation is CPU-only; --run requires an already running server.
"""
import argparse
from contextlib import ExitStack
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import time
from implementation.schema_validation import validator_for
from benchmarking.grammar_headroom.hole_prompt_templates import render
from implementation.run_semantic_tasks import COMPILER, RUNTIME, invoke, exact_json, parse_final, prompt_packet, compile_schema
from implementation.tests.check_contract_tasks import MANIFEST, verify
from implementation.runtime_session import RuntimeSession


def pilot_case():
    manifest=json.loads(MANIFEST.read_text()); verify(manifest)
    task=next(t for t in manifest['tasks'] if t['id']=='T03')
    case=dict(id=task['id'],schema=task['schema'],task=task['input']['prompt_or_description'],source='',max_output_bytes=8192)
    return case,task


def prepare(directory,vocabulary_file):
    directory.mkdir(parents=True,exist_ok=True)
    case,task=pilot_case()
    schema=directory/'schema.json'; artifact=directory/'artifact.json'; answers=directory/'empty_answers.json'
    schema.write_text(exact_json(case['schema'])); answers.write_text('[]')
    compiled=compile_schema(schema,case['max_output_bytes'],case.get('numeric_profile'),case.get('generation_limits'))
    if compiled['status']!='compiled': raise RuntimeError(compiled)
    artifact.write_text(exact_json(compiled['artifact']))
    initial=invoke(RUNTIME,artifact,answers)
    assert initial['kind']=='COUNT' and initial['path']==''
    profiles=dict(count=dict(kind='count',min_count=initial['min_count'],max_count=initial['max_count']),
                  presence=dict(kind='finite',values=['0','1']),
                  string=dict(kind='string',max_value_bytes=8192),number=dict(kind='number',max_value_bytes=8192))
    config=dict(vocabulary_file=str(vocabulary_file.resolve()),executable=str(RUNTIME.with_name('mask-server').resolve()),profiles=profiles,mass_log=str((directory/'retained_mass.jsonl').resolve()))
    (directory/'mask_config.json').write_text(json.dumps(config,indent=2)+'\n')
    return config


def profile_for(decision):
    kind=decision['kind']
    if kind=='COUNT': return 'count'
    if kind=='PRESENCE':
        if decision['options']!=['omit','include']: raise ValueError('UNSUPPORTED_PILOT_OPTIONS')
        return 'presence'
    if kind=='VALUE' and decision.get('role')!='additional_properties':
        schema=decision['schema_constraints']
        if schema.get('type') in ('string','number') and schema.get('minLength',0)==0 and 'maxLength' not in schema:
            return schema['type']
    raise ValueError('UNSUPPORTED_PILOT_HOLE')


def execute(case,answer_provider,max_holes=None,runtime_mode='interactive'):
    if runtime_mode not in ('interactive','replay'):
        raise ValueError('Unknown runtime execution mode')
    trace=[]; answers=[]
    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        root=Path(directory); schema=root/'schema'; artifact=root/'artifact'; answer_file=root/'answers'
        schema.write_text(exact_json(case['schema']))
        compile_started=time.perf_counter()
        compiled=compile_schema(schema,case['max_output_bytes'],case.get('numeric_profile'),case.get('generation_limits'))
        compile_seconds=time.perf_counter()-compile_started
        if compiled['status']!='compiled': return dict(result=compiled,trace=trace,compile_seconds=compile_seconds)
        artifact.write_text(exact_json(compiled['artifact']))
        session=stack.enter_context(RuntimeSession(artifact)) if runtime_mode=='interactive' else None
        while True:
            if session is None:
                answer_file.write_text(exact_json(answers))
                result=invoke(RUNTIME,artifact,answer_file)
            else:
                result=session.receive()
            if result['status']!='need_input': break
            if max_holes is not None and len(answers)>=max_holes:
                result=dict(status='error',code='HOLE_LIMIT_EXCEEDED'); break
            packet=prompt_packet(case,result,len(answers))
            try:
                response=answer_provider(packet,result)
                wire=response['wire']
                trace.append(dict(packet=packet,prompt=response.get('prompt',render(packet, encoder=exact_json)),wire=wire,backend=response.get('metadata',{})))
                try:parsed=parse_final(wire)
                except (ValueError,TypeError) as exc:
                    result=dict(status='error',code='MODEL_OUTPUT_INVALID',message=str(exc));break
                if ('\n!FAIL ' in wire or wire.startswith('!FAIL ')): answers.append(parsed)
                elif result.get('response_codec') in ('json_number_text','json_object_text','json_value_text'): answers.append(wire)
                else: answers.append(parsed)
                if session is not None: session.send(answers[-1])
            except Exception as exc:
                if hasattr(exc,'metadata'):
                    trace.append(dict(packet=packet,prompt=getattr(exc,'prompt',render(packet, encoder=exact_json)),partial_wire=exc.wire,backend=exc.metadata,error=str(exc)))
                result=dict(status='error',code=getattr(exc,'code','MODEL_BACKEND_ERROR'),message=str(exc)); break
    valid=validator_for(case['schema']).is_valid(result['value']) if result['status']=='success' else None
    if valid is False: raise AssertionError('SCHEMA_VIOLATING_SUCCESS')
    return dict(result=result,schema_valid=valid,trace=trace,compile_seconds=compile_seconds)


class SGLangAnswers:
    def __init__(self,url,tokenizer,processor,max_tokens=64):
        self.url=url.rstrip('/')+'/generate'; self.tokenizer=tokenizer; self.processor=processor; self.max_tokens=max_tokens

    def __call__(self,packet,decision):
        import requests
        profile=profile_for(decision)
        packet['generation_limits']['answer_tokens_including_eos']=self.max_tokens
        custom=dict(mask_profile=profile,mask_max_tokens=self.max_tokens,mask_decision_id=packet['decision_id'],mask_record_mass=True)
        if profile in ('number','string'): custom['mask_max_value_bytes']=decision['max_value_bytes']
        prompt=self.tokenizer.apply_chat_template([dict(role='user',content=render(packet, encoder=exact_json))],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        body=dict(text=prompt,sampling_params=dict(temperature=0,max_new_tokens=self.max_tokens,custom_params=custom),
                  custom_logit_processor=self.processor)
        response=requests.post(self.url,json=body,timeout=180); response.raise_for_status(); response=response.json()
        if response.get('meta_info',{}).get('finish_reason',{}).get('type')!='stop':
            raise RuntimeError(('MODEL_DID_NOT_STOP',response))
        return dict(wire=response['text'],metadata=response.get('meta_info',{}))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--vocabulary',type=Path,required=True); parser.add_argument('--run',action='store_true')
    parser.add_argument('--server',default='http://127.0.0.1:30000'); parser.add_argument('--tokenizer',type=Path)
    args=parser.parse_args(); prepare(args.directory,args.vocabulary)
    if not args.run:
        print('Prepared CPU pilot configuration; no inference or GPU allocation.'); return
    if args.tokenizer is None: parser.error('--tokenizer is required with --run')
    from transformers import AutoTokenizer
    from implementation.sglang_processor import SchemaHoleLogitsProcessor
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    case,task=pilot_case()
    report=execute(case,SGLangAnswers(args.server,tokenizer,SchemaHoleLogitsProcessor.to_str()))
    reference=json.loads(json.dumps(task['reference']),parse_float=Decimal)
    report['semantic_reference_match']=report['result'].get('value')==reference if report['result']['status']=='success' else None
    report['schema_sha256']=task['schema_sha256']; report['mode']='live_sglang_pilot'
    (args.directory/'live_result.json').write_text(exact_json(report)+'\n')
    print(report['result']['status'], 'schema_valid=',report['schema_valid'],'semantic_match=',report['semantic_reference_match'])


if __name__=='__main__': main()
