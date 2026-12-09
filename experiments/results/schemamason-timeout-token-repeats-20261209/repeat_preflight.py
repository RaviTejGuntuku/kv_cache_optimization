"""CPU-only full-suite request admission with the final pinned token policy."""
import argparse,json,time,tempfile
from pathlib import Path
import torch,xgrammar as xgr
from transformers import AutoTokenizer,AutoConfig
from implementation.prompt_model_catalog import PINS
from implementation.headroom_replay import export_vocabulary,write_immutable
from implementation.prepared_schema import PreparedSchema
from implementation.context_admission import ContextAdmissionError
from implementation.prompt_template_bundle import load_template_bundle
from implementation.resident_experiment import instruction

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
 tok=AutoTokenizer.from_pretrained(a.model,revision=PINS[a.model],local_files_only=True)
 config=AutoConfig.from_pretrained(a.model,revision=PINS[a.model],local_files_only=True)
 info=xgr.TokenizerInfo.from_huggingface(tok,vocab_size=config.vocab_size,stop_token_ids=[tok.eos_token_id])
 tasks=[t for t in json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks'] if t['id']=='B-kb_859_Normalized'] * 5
 bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json');rows=[]
 with tempfile.TemporaryDirectory() as td:
  v=Path(td)/'vocab.json';vh=export_vocabulary(info,tok,{tok.eos_token_id},v)
  write_immutable(a.output/'manifest.json',dict(model=a.model,revision=PINS[a.model],vocabulary_sha256=vh,max_hole_tokens=4096,context_headroom_tokens=8,context_limit=config.max_position_embeddings))
  for i,t in enumerate(tasks):
   print('START',i+1,t['id'],flush=True);start=time.monotonic();r=dict(task=t['id'])
   try:
    with PreparedSchema.prepare(t['schema'],v,tok,config.vocab_size,max_hole_tokens=4096,context_headroom_tokens=8,measure_mass=True) as h:
     r.update(status='admitted',certificate=h.preflight_context(instruction(t),context_limit=config.max_position_embeddings,mode='preserve',model_id=a.model,template_bundle=bundle))
   except ContextAdmissionError as e:r.update(status='context_rejection',certificate=e.certificate)
   except Exception as e:r.update(status='preparation_rejection',error=repr(e))
   r['seconds']=time.monotonic()-start;rows.append(r);write_immutable(a.output/f'{i+1:03}.json',r);print('DONE',i+1,t['id'],r['status'],round(r['seconds'],2),flush=True)
 from collections import Counter
 write_immutable(a.output/'summary.json',dict(counts=dict(Counter(r['status'] for r in rows)),rows=rows))
if __name__=='__main__':main()
