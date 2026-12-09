import json,tempfile,time
from pathlib import Path
import torch,xgrammar as xgr
from transformers import AutoTokenizer
from experiments.analysis.schemamason_adversarial_termination import AdversarialSelector
MODEL='mistralai/Ministral-8B-Instruct-2410'
REVISION='2f494a194c5b980dfb9772cb92d26cbb671fce5a'
from implementation.headroom_replay import export_vocabulary
from implementation.prepared_schema import PreparedSchema
from implementation.prompt_template_bundle import load_template_bundle
from implementation.context_admission import ContextAdmissionError

torch.set_num_threads(1)
out=Path('experiments/results/schemamason-final-ministral-20261209/cpu-smoke');out.mkdir(parents=True,exist_ok=True)
tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
info=xgr.TokenizerInfo.from_huggingface(tok,vocab_size=len(tok),stop_token_ids=[tok.eos_token_id])
bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
rows=[]
with tempfile.TemporaryDirectory() as td:
    path=Path(td)/'vocabulary.json';digest=export_vocabulary(info,tok,{tok.eos_token_id},path)
    vocab=json.loads(path.read_text())['vocabulary']
    for name,schema in [('scalar',dict(type='string',minLength=1,maxLength=12)),('collection',dict(type='array',items=dict(type='string',maxLength=5),minItems=1,maxItems=2))]:
        print('START',name,flush=True);start=time.monotonic()
        with PreparedSchema.prepare(schema,path,tok,len(vocab),max_hole_tokens=32,context_headroom_tokens=8,measure_mass=False) as handle:
            session=AdversarialSelector(tok,vocab);session.model_id=MODEL
            result=handle.generate_semantic(session,'Extract the source value.',template_bundle=bundle)
            assert result['schema_valid']
            assert all(len(c['output_ids'])<=32 and c['output_ids'][-1]==tok.eos_token_id for c in session.calls)
            limit=result['context_certificate']['required_context_tokens']+8
            try:handle.preflight_context('Extract the source value.',context_limit=limit,mode='preserve',model_id=MODEL,template_bundle=bundle)
            except ContextAdmissionError:boundary=True
            else:raise AssertionError('boundary admitted')
            rows.append(dict(name=name,schema=schema,output=result['output'],certificate=result['context_certificate'],calls=[dict(input_tokens=len(c['input_ids']),output_ids=c['output_ids']) for c in session.calls],boundary_rejected=boundary,seconds=time.monotonic()-start))
            print('PASS',name,flush=True)
(out/'mistral-smoke.json').write_text(json.dumps(dict(model=MODEL,revision=REVISION,vocabulary_sha256=digest,max_hole_tokens=32,eos_included=True,headroom_tokens=8,scope='CPU adversarial selector; no LLM/GPU; semantic accuracy not measured',rows=rows),indent=2)+'\n')
