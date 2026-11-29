import json,re,time,sys
from pathlib import Path
import lmql
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from jsonschema.validators import validator_for
from benchmarking.grammar_headroom.structured_generation_manual import ManualAdapter
from benchmarking.grammar_headroom.structured_generation_session import Session
T=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True)
M=Qwen3ForCausalLM(Qwen3Config(vocab_size=151936,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=2048,eos_token_id=151645)).eval();M.generation_config.eos_token_id=[151645,151643]
def run(n,choices):
 if len(sys.argv)>1 and str(n) not in sys.argv[1:]:return
 S=Session(M,T,'Qwen/Qwen3-8B',time.monotonic()+120)
 A=ManualAdapter(f'benchmark-stress-{n}',T,S)
 A.patterns.update({'FIX_'+k:re.escape(v) for k,v in choices.items()})
 lines=[];current='main'
 for line in A.query_source.splitlines():
  m=re.match(r'    (?:async )?def (\w+)\(',line)
  if m:current=m[1]
  if line == '    "{PREFIX}"':current='main'
  if ' where ' in line:
   statement,constraint=line.rsplit(' where ',1);m=re.search(r'\[([A-Z_]+)\]',statement)
   if m and current+'_'+m[1] in choices:
    env='PATTERNS' if current=='main' else 'P'
    line=statement+' where ('+constraint+') and REGEX('+m[1]+', '+env+'["FIX_'+current+'_'+m[1]+'"])'
  lines.append(line)
 A.query=lmql.query_from_string('\n'.join(lines)+'\n',input_variables=['PREFIX','PATTERNS'],is_async=False)
 out,work=A.generate(S,dict(final_ids=T.encode('Fixture: ',add_special_tokens=False)),2048)
 print('OUTPUT',n,repr(out));value=json.loads(out)
 schema=json.loads(Path(f'experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-{n}.schema.json').read_text());v=validator_for(schema)(schema);assert v.is_valid(value),list(v.iter_errors(value));print('VALID',n)
run(29,dict(main_SERVICE='"s"',main_PORT='9',main_HEALTH='}',main_PARTITION='"p"',main_BRANCH=',"iapp":',main_IAPP='"i"',stringmap_HEAD='}',main_NAME='"t"',columns_START=']',main_EXTRA='}'))

run(34,dict(main_BASE='"/"',main_PUB='"frontend"',main_APP='"frontend"',main_TITLE='""',main_NEXT='}',routes_PATH='""',routes_TYPE='"prefix"',routes_TAIL=']',details_NEXT='}',details_BODY='""',details_POLITICAL='false'))

run(33,dict(main_BASE='"/"',main_PUB='"frontend"',main_APP='"frontend"',main_TITLE='""',main_NEXT='}',routes_PATH='""',routes_TYPE='"prefix"',routes_TAIL=']',details_NEXT='}',labelvalue_HEAD='"',labelvalue_BODY='"'))

run(41,dict(contexts_HEAD=']',types_HEAD='"',types_BODY='"',subject_HEAD='{',objectvalue_HEAD='}',issuer_HEAD='"',issuer_BODY='"',main_DATE='""',metadata_METHOD='"DID"',metadata_VALUE='""',metadata_PROOF_NEXT='}',metadata_TYPE='"DID"',metadata_IDENTIFIER='""',metadata_NEXT='}',main_NEXT='}'))

run(30,dict(handle_BRANCH='"knownType":',handle_KNOWN_TYPE='"Dictionary"',handle_NEXT='}',manager_TAIL=']',manager_NEXT='}',main_TAIL=']',main_NEXT='}'))
