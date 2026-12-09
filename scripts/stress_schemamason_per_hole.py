"""CPU production masks with EOS-resistant selectors, using real Qwen tokens."""
import argparse
import json
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from implementation.prepared_schema import PreparedSchema
from implementation.context_admission import ContextAdmissionError
from implementation.prompt_template_bundle import load_template_bundle
from implementation.prompt_model_catalog import PINS
from implementation.experiment1_gpu import instruction
from experiments.analysis.schemamason_adversarial_termination import AdversarialSelector
from scripts.check_schemamason_per_hole import hole_limits


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['qwen8b','qwen4b'],required=True);parser.add_argument('--tasks',nargs='+',required=True);parser.add_argument('--output',type=Path);parser.add_argument('--selectors',nargs='+',default=['resist_eos','seeded_random_preferences']);args=parser.parse_args()
    torch.set_num_threads(1)
    root=(args.output or Path('experiments/results/schemamason-per-hole-20261209/stress'))/args.model;root.mkdir(parents=True,exist_ok=True)
    model='Qwen/Qwen3-'+('8B' if args.model=='qwen8b' else '4B');tok=AutoTokenizer.from_pretrained(model,revision=PINS[model],local_files_only=True)
    vp=Path('experiments/results/schemamason-preparation-fix-20261209/raw')/args.model/'full/vocabulary.json';vocab=json.loads(vp.read_text())['vocabulary']
    bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json');tasks=json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
    base=AdversarialSelector(tok,vocab,40960)
    for ident in args.tasks:
        task=next(t for t in tasks if t['id']==ident)
        with PreparedSchema.prepare(task['schema'],vp,tok,151936,max_hole_tokens=512,hole_token_limits=hole_limits(task['schema']),context_headroom_tokens=8,measure_mass=False) as handle:
            certificate=handle.preflight_context(instruction(task),context_limit=40960,mode='preserve',model_id=model,template_bundle=bundle)
            for selector in args.selectors:
                dest=root/(ident+'-'+selector+'.json')
                if dest.exists():continue
                session=object.__new__(AdversarialSelector);session.__dict__=dict(base.__dict__);session.ids=[];session.calls=[];session.model_id=model
                session.logits=base.logits.clone()
                if selector=='seeded_random_preferences':
                    session.logits=torch.rand(len(vocab),generator=torch.Generator().manual_seed(0))
                    for eos in session.eos:session.logits[eos]=-1000
                started=time.monotonic();print('START',ident,selector,flush=True)
                try:
                    result=handle.generate_semantic(session,instruction(task),task_id=ident,template_bundle=bundle,context_mode='preserve')
                    assert result['schema_valid'], result.get('result')
                    assert len(session.calls)<=certificate['maximum_holes']
                    for call in session.calls:assert call['finish_reason']=='eos'
                    row=dict(passed=True,id=ident,selector=selector,certificate=certificate,calls=len(session.calls),output_tokens=sum(len(c['output_ids']) for c in session.calls),result=result)
                except Exception as error:
                    row=dict(passed=False,id=ident,selector=selector,error=str(error),error_type=type(error).__name__,calls=len(session.calls),calls_detail=session.calls)
                row['seconds']=time.monotonic()-started
                dest.write_text(json.dumps(row,indent=2,default=str)+'\n')
                print('RESULT',ident,selector,row['passed'],round(row['seconds'],2),row.get('error',''),flush=True)
                if not row['passed']:raise RuntimeError('Adversarial gate failed: '+str(dest))

if __name__=='__main__':main()
