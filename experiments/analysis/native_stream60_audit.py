"""CPU reachability audit of frozen60 prepared artifacts, never a model evaluation.

Reference values steer the existing runtime to obtain its actual field order.
The new byte frontier then accepts that exact document, including tokens crossing
structural/value boundaries. Prior artifacts and prior outputs remain immutable.
"""
import argparse
from contextlib import contextmanager
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from implementation.probe_generation import steer, canonical_wire, numeric_probe_wire
from implementation.run_semantic_tasks import exact_json, parse_final, RUNTIME
from implementation.runtime_session import RuntimeSession
from implementation.schema_validation import validator_for


@contextmanager
def stream(path):
    process=subprocess.Popen([str(RUNTIME),str(path),'--interactive-stream'],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    def receive():
        line=process.stdout.readline()
        if not line:raise RuntimeError('stream closed: '+process.stderr.read())
        return parse_final(line)
    def send(command):
        process.stdin.write(exact_json(command)+'\n');process.stdin.flush()
        return receive()
    try:yield receive,send
    finally:
        process.stdin.close()
        if process.poll() is None:process.terminate()
        process.wait(timeout=5);process.stdout.close();process.stderr.close()


def replay_reference(path,value):
    decisions=0
    with RuntimeSession(path,expose_prefix=True) as session:
        while True:
            request=session.receive()
            if request['status']!='need_input':return request,decisions
            answer=steer(value,request)
            if request.get('response_codec')=='json_number_text':wire=numeric_probe_wire(answer,request)
            else:wire=canonical_wire(answer) if 'excluded_wires' in request else exact_json(answer)
            session.send(wire if request.get('response_codec') in ('json_number_text','json_object_text','json_value_text') else parse_final(wire))
            decisions+=1


def frontier_document(path,wire):
    start=time.monotonic()
    with stream(path) as (receive,send):
        initial=receive();ready=time.monotonic()
        if initial['status']!='need_stream_input':return dict(status='setup_error',response=initial,setup_seconds=ready-start)
        prefix=bytes(initial['prefix_bytes']);desired=wire.encode()
        if not desired.startswith(prefix):return dict(status='prefix_mismatch',prefix_bytes=list(prefix),expected_wire=wire)
        suffix=desired[len(prefix):]
        if suffix:
            mask=send(dict(op='mask',vocabulary=[list(suffix)]))
            if mask.get('allowed')!=[True]:return dict(status='document_masked',response=mask,initial=initial,setup_seconds=ready-start)
            event=send(dict(op='accept',bytes=list(suffix)))
        else:event=initial
        if event.get('status')!='need_stream_input' or bytes(event['prefix_bytes'])!=desired or not event['can_finish']:
            return dict(status='incomplete',response=event)
        final=send(dict(op='finish'))
        return dict(status='accepted' if final.get('json_text')==wire else 'output_mismatch',
                    setup_seconds=ready-start,frontier_seconds=time.monotonic()-ready,
                    output_bytes=len(desired),deterministic_initial_bytes=len(prefix),response=final)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tasks',type=Path,default=Path('experiments/specs/targeted_semantic60/tasks.json'))
    parser.add_argument('--previous',type=Path,default=Path('experiments/results/20261129_targeted60_l40s'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    tasks=json.loads(args.tasks.read_text(),parse_float=Decimal)['tasks']
    metadata=dict(kind='cpu-artifact-reachability-not-model-evaluation',
                  runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
                  tasks_sha256=hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
                  source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (args.output/'manifest.json').write_text(exact_json(metadata))
    results=[]
    with tempfile.TemporaryDirectory() as temporary:
        path=Path(temporary)/'artifact.json'
        for task in tasks:
            identity=task['id'];print('AUDIT '+identity,flush=True)
            row=dict(id=identity,expected_policy_rejection=identity in ('M-eval-287','T20'))
            bundles=sorted(args.previous.glob('shard-*/bundles/'+identity+'__ours__*.json'))
            row['reference_schema_valid']=validator_for(task['schema']).is_valid(task['reference'])
            if not bundles:
                row['status']='no_prior_ours_artifact'
            else:
                bundle=bundles[-1];payload=json.loads(bundle.read_text(),parse_float=Decimal)['payload']
                artifact=payload['artifact'];path.write_text(exact_json(artifact))
                row.update(bundle=str(bundle),bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),
                           completion_policy=payload['policy'])
                try:
                    reference,decisions=replay_reference(path,task['reference'])
                    row['reference_replay']=dict(result=reference,decisions=decisions)
                    if reference.get('status')=='success':row['reference_frontier']=frontier_document(path,reference['json_text'])
                except Exception as error:row['reference_error']=type(error).__name__+': '+str(error)
                saved=list(args.previous.glob('shard-*/rep-0/evaluations/'+identity+'__ours__resident.json'))
                if saved:
                    record=json.loads(saved[0].read_text(),parse_float=Decimal)
                    row['saved_record']=str(saved[0])
                    # Prefer the exact final output rather than reserializing floats.
                    candidate=record.get('output')
                    if isinstance(candidate,str) and candidate:
                        row['saved_output_frontier']=frontier_document(path,candidate)
                outcomes=[row[key]['status'] for key in ('reference_frontier','saved_output_frontier') if key in row]
                row['status']='accepted' if 'accepted' in outcomes else 'needs_review'
            results.append(row)
            (args.output/(identity+'.json')).write_text(exact_json(row))
            (args.output/'results.json').write_text(exact_json(dict(metadata=metadata,results=results)))
            print('RESULT '+identity+' '+row['status'],flush=True)
    counts={status:sum(row['status']==status for row in results) for status in sorted({r['status'] for r in results})}
    (args.output/'summary.json').write_text(exact_json(counts));print(exact_json(counts),flush=True)


if __name__=='__main__':main()
