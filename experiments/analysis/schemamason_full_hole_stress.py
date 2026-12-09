"""Adversarial production-size 4096-byte holes with the real Mistral tokenizer."""
import argparse,json,signal,tempfile,time,hashlib
from pathlib import Path
import torch,xgrammar as xgr
from transformers import AutoTokenizer
from implementation.context_admission import ContextAdmissionError
from implementation.prepared_schema import PreparedSchema
from implementation.headroom_replay import export_vocabulary,write_immutable
from implementation.prompt_template_bundle import load_template_bundle
from implementation.prompt_model_catalog import PINS
from experiments.analysis.schemamason_termination_stress import Selector,timed_out


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
    torch.set_num_threads(1);signal.signal(signal.SIGALRM,timed_out)
    model='mistralai/Mistral-7B-Instruct-v0.3';tok=AutoTokenizer.from_pretrained(model,revision=PINS[model],local_files_only=True)
    info=xgr.TokenizerInfo.from_huggingface(tok,vocab_size=len(tok),stop_token_ids=[tok.eos_token_id])
    bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
    schemas=[('unbounded-string',{'type':'string'}),('required-suffix',{'type':'string','pattern':'^a*b$'})]
    write_immutable(a.output/'manifest.json',dict(model=model,revision=PINS[model],schemas=schemas,max_value_bytes=4096,
        context_limit=32768,strategies=['extension','whitespace'],observation_cutoff_seconds=600,
        scope='CPU production masks at original experiment hole/context limits; no LLM or semantic accuracy claim',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'v.json';export_vocabulary(info,tok,{tok.eos_token_id},path);vocab=json.loads(path.read_text())['vocabulary']
        for name,schema in schemas:
            with PreparedSchema.prepare(schema,path,tok,len(vocab),completion_policy={'max_value_bytes':4096},measure_mass=False) as h:
                for strategy in ('extension','whitespace'):
                    session=Selector(tok,vocab,32768,model,strategy);row=dict(case=name,strategy=strategy);start=time.monotonic()
                    print('START',name,strategy,flush=True)
                    try:
                        signal.alarm(600)
                        result=h.generate_semantic(session,'Return a value satisfying the schema.',schema_context='omit',template_bundle=bundle,context_mode='preserve')
                        assert result['schema_valid']
                        row.update(status='valid_termination',output=result['output'],certificate=result['context_certificate'],trace=result['trace'])
                    except ContextAdmissionError as e:row.update(status='aot_rejection',certificate=e.certificate)
                    except Exception as e:row.update(status='execution_failure',error=repr(e))
                    finally:signal.alarm(0)
                    row.update(seconds=time.monotonic()-start,calls=session.calls,selected_tokens=sum(len(c['output_ids']) for c in session.calls))
                    rows.append(row);write_immutable(a.output/f'{len(rows):04}.json',row)
                    print('DONE',name,strategy,row['status'],row['selected_tokens'],row['seconds'],flush=True)
    from collections import Counter
    write_immutable(a.output/'summary.json',dict(counts=dict(Counter(r['status'] for r in rows)),rows=len(rows),universal_proof=False))

if __name__=='__main__':main()
