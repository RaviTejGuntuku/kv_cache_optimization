import json,time,hashlib
from transformers import AutoTokenizer
from benchmarking.grammar_headroom.structured_generation_session import XGrammarEngine,LLGuidanceEngine
import xgrammar,torch
model='Qwen/Qwen3-8B';revision='b968826d9c46dd6066d109eabc6255188de91218'
t=AutoTokenizer.from_pretrained(model,revision=revision,local_files_only=True)
s={'type':'object','properties':{'kind':{'enum':['red','blue']}},'required':['kind'],'additionalProperties':False}
v=151936;eos={151645,151643};torch.set_num_threads(1)
def verify(engine,document):
 steps=[]
 for token in t.encode(document,add_special_tokens=False):
  scores=torch.zeros(v);engine.mask(scores);assert torch.isfinite(scores[token]);steps.append(hashlib.sha256(torch.isfinite(scores).numpy().tobytes()).hexdigest());engine.accept(token)
 scores=torch.zeros(v);engine.mask(scores);assert torch.isfinite(scores[151645]);return steps
out=[]
for order in [False,True]:
 info=xgrammar.TokenizerInfo.from_huggingface(t,vocab_size=v,stop_token_ids=sorted(eos));compiler=xgrammar.GrammarCompiler(info,max_threads=1,cache_enabled=True)
 a=time.perf_counter();c=compiler.compile_json_schema(s,strict_mode=False,any_order=order);cold=time.perf_counter()-a
 a=time.perf_counter();compiler.compile_json_schema(s,strict_mode=False,any_order=order);hit=time.perf_counter()-a
 serialized=c.serialize_json();a=time.perf_counter();loaded=xgrammar.CompiledGrammar.deserialize_json(serialized,info);load=time.perf_counter()-a
 for doc in ['{"kind":"red"}','{"kind":"blue"}']:
  fresh=XGrammarEngine(s,t,v,eos);fresh.matcher=xgrammar.GrammarMatcher(c)
  disk=XGrammarEngine(s,t,v,eos);disk.matcher=xgrammar.GrammarMatcher(loaded)
  assert verify(fresh,doc)==verify(disk,doc)
 out.append(dict(system='xgrammar',any_order=order,cold_compile_seconds=cold,cache_lookup_seconds=hit,deserialize_seconds=load,serialized_bytes=len(serialized.encode()),two_document_masks_equal=True))
engine=LLGuidanceEngine(s,t,v,eos,relaxed=False);template=engine.matcher.deep_copy()
for doc in ['{"kind":"red"}','{"kind":"blue"}']:
 engine.matcher=template.deep_copy();fresh=LLGuidanceEngine(s,t,v,eos,relaxed=False)
 assert verify(engine,doc)==verify(fresh,doc)
 assert engine.matcher.reset();assert verify(engine,doc)==verify(fresh:=LLGuidanceEngine(s,t,v,eos,relaxed=False),doc)
out.append(dict(system='llguidance',reset_and_clone_masks_equal=True,documents=2,public_compiled_disk_serialization=False))
print(json.dumps(dict(note='CPU functional smoke, one tiny schema; timings not comparative performance evidence',results=out),indent=2))
