import json,time
import lmql
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from benchmarking.grammar_headroom.structured_generation_manual import ManualAdapter
from benchmarking.grammar_headroom.structured_generation_session import Session,seed_phase
hf=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True)
seed_phase(1)
model=Qwen3ForCausalLM(Qwen3Config(vocab_size=151936,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=2048,eos_token_id=151645)).eval()
model.generation_config.eos_token_id=[151645,151643]
def boost_eos(module,args,output):
 output=output.clone()
 output[...,151645]+=5
 output[...,151643]+=5
 return output
model.lm_head.register_forward_hook(boost_eos)
from lmql.models.lmtp.backends.transformers_model import TransformersLLM
original_processors=TransformersLLM.logits_processors
def capture_bias(self,biases):
 print(json.dumps({'effective_bias':[ {str(t):float(b.get(t,0.)) for t in [151645,151643,3014,2236,5368,73,79]} for b in biases]}),flush=True)
 return original_processors(self,biases)
TransformersLLM.logits_processors=capture_bias
for constraint in ['REGEX(WORD, ENUM)','WORD in CHOICES']:
 source='''sample(temperature=0.6,top_p=0.95,top_k=20,chunksize=16)
    "{PREFIX}"
    "{QUOTE}"
    "[WORD]" where '''+constraint+'''
    "{QUOTE}"
    return context.prompt[len(PREFIX):]
'''
 for trial in range(1):
  seed_phase(trial+200)
  session=Session(model,hf,'Qwen/Qwen3-8B',time.monotonic()+40)
  a=ManualAdapter('benchmark-stress-35',hf,session)
  a.query=lmql.query_from_string(source,input_variables=['PREFIX','QUOTE','ENUM','CHOICES'],is_async=False)
  a.query_inputs={'QUOTE':'"','ENUM':'pojo|json','CHOICES':['pojo','json']}
  try:
   output,work=a.generate(session,dict(final_ids=hf.encode('Fixture: ',add_special_tokens=False)),96)
   print(json.dumps({'constraint':constraint,'trial':trial,'output':output,'valid':output in ['"pojo"','"json"'],'calls':len(session.calls),'generated':work['lmql_model_generated'],'tokens':[c['output_ids'][:3] for c in session.calls]}),flush=True)
  except Exception as e:print(json.dumps({'constraint':constraint,'trial':trial,'error':type(e).__name__,'message':str(e),'partial':getattr(session,'lmql_partial_output',None)}),flush=True)
