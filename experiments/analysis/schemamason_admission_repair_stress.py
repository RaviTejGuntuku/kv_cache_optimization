"""Exercise representative repaired admissions with real tokenizers, not inference."""
import argparse,hashlib,json,signal,tempfile,time
from pathlib import Path
import torch
import xgrammar as xgr
from transformers import AutoTokenizer,AutoConfig
from implementation.context_admission import ContextAdmissionError
from implementation.headroom_replay import export_vocabulary,write_immutable
from implementation.prepared_schema import PreparedSchema
from implementation.prompt_template_bundle import load_template_bundle
from implementation.prompt_model_catalog import PINS
from implementation.resident_experiment import instruction
from experiments.analysis.schemamason_termination_stress import Selector,timed_out


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    a.output.mkdir(exist_ok=False);torch.set_num_threads(1);signal.signal(signal.SIGALRM,timed_out)
    models=['Qwen/Qwen3-8B','mistralai/Mistral-7B-Instruct-v0.3']
    tasks=json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
    tasks=[next(t for t in tasks if t['id']==name) for name in ['M-eval-042','M-eval-140']]
    bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
    write_immutable(a.output/'manifest.json',dict(models={m:PINS[m] for m in models},tasks=tasks,
        policy={'max_value_bytes':4096},strategy='extension',seed=0,observation_cutoff_seconds=600,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        admission_sha256=hashlib.sha256(Path('implementation/preserved_context_admission.py').read_bytes()).hexdigest(),
        scope='CPU adversarial completion on original requests; not model semantic accuracy or GPU latency'))
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        for model in models:
            tok=AutoTokenizer.from_pretrained(model,revision=PINS[model],local_files_only=True)
            limit=AutoConfig.from_pretrained(model,revision=PINS[model],local_files_only=True).max_position_embeddings
            info=xgr.TokenizerInfo.from_huggingface(tok,vocab_size=len(tok),stop_token_ids=[tok.eos_token_id])
            v=Path(td)/(model.split('/')[-1]+'.json');export_vocabulary(info,tok,{tok.eos_token_id},v)
            vocabulary=json.loads(v.read_text())['vocabulary']
            for task in tasks:
                print('START',model,task['id'],flush=True)
                row=dict(model=model,task=task['id'],context_limit=limit);start=time.monotonic()
                session=Selector(tok,vocabulary,limit,model,'extension')
                try:
                    signal.alarm(600)
                    with PreparedSchema.prepare(task['schema'],v,tok,len(vocabulary),completion_policy={'max_value_bytes':4096},measure_mass=False) as h:
                        result=h.generate_semantic(session,instruction(task),task_id=task['id'],schema_context='omit',template_bundle=bundle,context_mode='preserve')
                        assert result['schema_valid']
                        row.update(status='valid_termination',output=result['output'],certificate=result['context_certificate'],trace=result['trace'])
                except ContextAdmissionError as e:
                    assert not session.calls
                    row.update(status='aot_rejection',certificate=e.certificate)
                except Exception as e:row.update(status='execution_failure',error=repr(e))
                finally:signal.alarm(0)
                row.update(seconds=time.monotonic()-start,calls=session.calls,selected_tokens=sum(len(c['output_ids']) for c in session.calls))
                rows.append(row);write_immutable(a.output/f'{len(rows):04}.json',row)
                print('DONE',model,task['id'],row['status'],row['selected_tokens'],flush=True)
    from collections import Counter
    write_immutable(a.output/'summary.json',dict(counts=dict(Counter(r['status'] for r in rows)),rows=len(rows)))


if __name__=='__main__':main()
