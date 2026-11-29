import json,re,time
from pathlib import Path
import lmql
from jsonschema.validators import validator_for
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from benchmarking.grammar_headroom.structured_generation_manual import ManualAdapter
from benchmarking.grammar_headroom.structured_generation_session import Session,seed_phase
hf=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True)
seed_phase(1)
model=Qwen3ForCausalLM(Qwen3Config(vocab_size=151936,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=2048,eos_token_id=151645)).eval();model.generation_config.eos_token_id=[151645,151643]
schema=json.loads(Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-35.schema.json').read_text());validator=validator_for(schema)(schema)
choices=dict(EMIT='true',ENABLED='false',NAME='""',SALT='"salt"',VENDOR='"vendor"',START='{',POJO='"user_id"',FIELD='"contexts"',PATHBODY='.x',PATHEND='"',CRITERION='"iglu:a/b/c/1-0-0"',TAIL=']',HASH='"MD5"')
for trial in range(6):
 seed_phase(300+trial)
 session=Session(model,hf,'Qwen/Qwen3-8B',time.monotonic()+60);adapter=ManualAdapter('benchmark-stress-35',hf,session)
 adapter.patterns.update(QUOTE='"',BRANCH_WORD='pojo|json')
 adapter.patterns.update({'FIX_'+k:re.escape(v) for k,v in choices.items()})
 source=adapter.query_source.replace("    STRING = PATTERNS['STRING']","    STRING = PATTERNS['STRING']\n    QUOTE = PATTERNS['QUOTE']")
 lines=[]
 for line in source.splitlines():
  if '"[BRANCH]" where ' in line:
   indent=line[:len(line)-len(line.lstrip())]
   lines += [indent+'"{QUOTE}"',indent+'"[BRANCH_WORD]" where REGEX(BRANCH_WORD, PATTERNS[\'BRANCH_WORD\'])',indent+'"{QUOTE}"',indent+'BRANCH = QUOTE + BRANCH_WORD + QUOTE']
   continue
  if ' where ' in line:
   statement,constraint=line.rsplit(' where ',1);variable=re.search(r'\[([A-Z_]+)\]',statement)[1]
   if variable in choices:line=statement+' where ('+constraint+') and REGEX('+variable+', PATTERNS["FIX_'+variable+'"])'
  lines.append(line)
 adapter.query=lmql.query_from_string('\n'.join(lines)+'\n',input_variables=['PREFIX','PATTERNS'],is_async=False)
 output,work=adapter.generate(session,dict(final_ids=hf.encode('Fixture: ',add_special_tokens=False)),1024)
 result=json.loads(output);valid=validator.is_valid(result)
 print(json.dumps({'trial':trial,'output':output,'oracle_valid':valid,'branch':list(result['parameters']['pii'][0])[0],'generated':work['lmql_model_generated']}),flush=True)
 assert valid,list(validator.iter_errors(result))
