#!/usr/bin/env python3
"""CPU-only unchanged-schema preparation and masked reference reachability audit.

Reference steering is a test oracle, never a semantic-quality result. Native
binaries and Python modules are frozen before the pilot, then reused unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IDS = ['M-eval-293','M-eval-274','M-eval-283','M-eval-253','M-eval-272','T20','M-eval-284','M-eval-287']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(output):
    destination = output/'snapshot'
    if destination.exists():
        saved = json.loads((destination/'identity.json').read_text())
        for relative, digest in saved['files'].items():
            assert sha(destination/relative) == digest, relative
        return destination
    destination.mkdir(parents=True)
    paths = list((ROOT/'implementation').glob('*.py'))
    paths += list((ROOT/'implementation/tests').glob('*.py'))
    paths += [ROOT/'implementation/_build/default/compiler/compile.exe',
              ROOT/'implementation/build/schema-runtime', ROOT/'implementation/build/mask-server']
    paths += list((ROOT/'benchmarking/grammar_headroom').glob('*.py'))
    identities = {}
    for path in paths:
        relative = path.relative_to(ROOT); target = destination/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target); identities[str(relative)] = sha(target)
    identity = dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),files=identities)
    (destination/'identity.json').write_text(json.dumps(identity,indent=2))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tasks',nargs='+',default=DEFAULT_IDS)
    parser.add_argument('--expect-rejected',nargs='*',default=[],help='Explicit protocol expectations; do not link these schemas')
    parser.add_argument('--tokenizer',choices=['qwen','qwen_full','byte'],default='qwen_full')
    args = parser.parse_args(); output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    snapshot=freeze(output)
    sys.path.insert(0,str(snapshot))
    os.environ['SCHEMA_COMPILER']=str(snapshot/'implementation/_build/default/compiler/compile.exe')
    os.environ['SCHEMA_RUNTIME']=str(snapshot/'implementation/build/schema-runtime')
    import torch
    torch.set_num_threads(1)
    from implementation.prepared_schema import PreparedSchema,artifact_json
    from implementation.sequential_run import prepare_strict_source
    from implementation.runtime_session import RuntimeSession
    from implementation.probe_generation import steer,canonical_wire,numeric_probe_wire,equal
    from implementation.run_semantic_tasks import exact_json,parse_final
    from implementation.schema_validation import validator_for
    from implementation.completion_control import CompletionControl
    from implementation.tokenizer_bytes import byte_vocabulary
    if args.tokenizer in ('qwen','qwen_full'):
        from transformers import AutoTokenizer
        directory=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
        tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
        vocabulary,eos=byte_vocabulary(json.loads((directory/'tokenizer.json').read_text()),json.loads((directory/'tokenizer_config.json').read_text()))
        if args.tokenizer=='qwen_full':
            model_size=json.loads((directory/'config.json').read_text())['vocab_size']
            assert model_size >= len(vocabulary)
            vocabulary.extend([b'']*(model_size-len(vocabulary)))
    else:
        class ByteTokenizer:
            chat_template=None;special_tokens_map={};eos_token_id=256
            def encode(self,text,add_special_tokens=False):return list(text.encode())
            def decode(self,ids,**kwargs):return bytes(ids).decode()
        tokenizer=ByteTokenizer();vocabulary=[bytes([i]) for i in range(256)]+[b''];eos=256
    vocab=output/(args.tokenizer+'-vocabulary.json')
    if not vocab.exists():vocab.write_text(json.dumps(dict(vocabulary=[list(v) for v in vocabulary],eos_id=eos)))
    tasks={t['id']:t for t in json.loads((ROOT/'experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']}
    policy=dict(max_value_bytes=4096,max_items=16,max_properties=16,max_key_bytes=128,max_recursive_calls=128,max_json_depth=3)
    def stage(identity,name,**more):
        row=dict(task=identity,tokenizer=args.tokenizer,stage=name,time=time.time(),**more)
        print(json.dumps(row),flush=True)
        with (output/'progress.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    def reference_run(handle,task,trace_path):
        candidate=parse_final(exact_json(task['reference']));trace=[];started=time.monotonic()
        with RuntimeSession(handle._runtime_artifact) as runtime:
            while True:
                decision=runtime.receive()
                if decision['status']!='need_input': result=decision;break
                value=steer(candidate,decision)
                wire=(numeric_probe_wire(value,decision) if decision.get('response_codec')=='json_number_text'
                      else canonical_wire(value) if 'excluded_wires' in decision else exact_json(value))
                tokens=tokenizer.encode(wire,add_special_tokens=False)+[eos]
                engine=handle._masks.make_engine(decision,2,temperature=0,measure=False)
                engine.completion_control=CompletionControl(handle._holes.vocabulary_bytes,eos,decision)
                row=dict(path=decision['path'],kind=decision['kind'],wire=wire,tokens=tokens,allowed_counts=[])
                try:
                    for index,token in enumerate(tokens):
                        scores=torch.zeros(len(vocabulary));scores[token]=1
                        engine.mask(scores)
                        row['allowed_counts'].append(int(torch.isfinite(scores).sum()))
                        if not torch.isfinite(scores[token]):
                            raise ValueError(f'REFERENCE_TOKEN_MASKED: {decision["path"]} tokenindex={index} token={token}')
                        engine.accept(token)
                except BaseException as error:
                    trace.append(row)
                    trace_path.write_text(artifact_json(dict(trace=trace,error=str(error),decision=decision)))
                    raise
                finally:engine.close()
                trace.append(row)
                answer=wire if decision.get('response_codec') in ('json_number_text','json_object_text','json_value_text') else parse_final(wire)
                runtime.send(answer)
        trace_path.write_text(artifact_json(dict(trace=trace,result=result)))
        return dict(seconds=time.monotonic()-started,status=result['status'],code=result.get('code'),
                    holes=len(trace),tokens=sum(len(r['tokens']) for r in trace),
                    reference_equal=result['status']=='success' and equal(result['value'],candidate),
                    schema_valid=result['status']=='success' and validator_for(task['schema']).is_valid(result['value']))
    for identity in args.tasks:
        directory=output/args.tokenizer/identity;directory.mkdir(parents=True,exist_ok=True)
        result_file=directory/'result.json'
        if result_file.exists():raise FileExistsError(f'Never overwrite or silently repeat {result_file}')
        task=tasks[identity];row=dict(task=identity,tokenizer=args.tokenizer,vocab_size=len(vocabulary),eos_id=eos,numeric_profile=dict(significant_digits=16,min_order=-12,max_order=12),policy=policy,schema_sha256=hashlib.sha256(exact_json(task['schema']).encode()).hexdigest())
        handle=loaded=None
        try:
            if identity in args.expect_rejected:
                stage(identity,'expected_rejection_check')
                prepared=prepare_strict_source(task['schema'],'',completion_policy=policy)
                row['compilation']={k:v for k,v in prepared['compiled'].items() if k!='artifact'}
                row['timings']={'compile_seconds':prepared['compile_seconds']}
                row['status']=('expected_rejection' if row['compilation'].get('code')=='UNSUPPORTED_COMBINATION'
                               else 'unexpected_scope_result')
                stage(identity,'complete',status=row['status'],compilation=row['compilation'])
                continue
            stage(identity,'prepare_start')
            handle=PreparedSchema.prepare(task['schema'],vocab,tokenizer,len(vocabulary),completion_policy=policy,mask_mode=2,measure_mass=False)
            row['timings']=handle.timings;row['manifest']=handle.manifest
            assert handle._prepared['case']['numeric_profile'] == dict(significant_digits=16,min_order=-12,max_order=12)
            stage(identity,'prepared',timings=row['timings'])
            row['resident']=reference_run(handle,task,directory/'resident-trace.json')
            stage(identity,'resident_complete',result=row['resident'])
            started=time.monotonic();row['bundle']=handle.save(directory/'schema.bundle.json');row['save_seconds']=time.monotonic()-started
            stage(identity,'saved',bytes=row['bundle']['bytes'])
            handle.close();handle=None
            started=time.monotonic();loaded=PreparedSchema.load(directory/'schema.bundle.json',vocab,tokenizer,len(vocabulary),schema=task['schema'],completion_policy=policy,mask_mode=2,measure_mass=False)
            row['load_seconds']=time.monotonic()-started;row['loaded_timings']=loaded.timings
            row['disk']=reference_run(loaded,task,directory/'disk-trace.json')
            row['status']='passed' if all(row[k]['reference_equal'] and row[k]['schema_valid'] for k in ['resident','disk']) else 'failed'
            stage(identity,'complete',status=row['status'],disk=row['disk'])
        except Exception as error:
            row.update(status='error',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
            for label, active in [('resident',handle),('loaded',loaded)]:
                if active is not None:row[label+'_mask_process_returncode']=active._holes.client.process.poll()
            stage(identity,'error',error=row['error'])
        finally:
            if handle is not None:handle.close()
            if loaded is not None:loaded.close()
            result_file.write_text(artifact_json(row))


if __name__=='__main__':main()
