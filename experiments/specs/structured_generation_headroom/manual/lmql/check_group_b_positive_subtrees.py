"""CPU-only positive native-program fixtures for completed-subtree cases.

The stock syntax primitive/state machine and all its native constraints remain.
An in-memory test copy intersects each native REGEX variable with one singleton
route from a handconstructed field fixture. This is never a study input, schema
translation, token-mask callback, repair, or generation-time checker replacement.
"""
import copy
import json
import re
import time
import sys
from pathlib import Path
import lmql
from jsonschema.validators import validator_for
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from benchmarking.grammar_headroom.structured_generation_manual import ManualAdapter
from benchmarking.grammar_headroom.structured_generation_session import Session
import benchmarking.grammar_headroom.manual_lmql_primitives as primitives

HERE=Path(__file__).resolve().parent
SCHEMAS=HERE.parents[2]/'20261108__schema_stress_24/schemas'
T=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True)
M=Qwen3ForCausalLM(Qwen3Config(vocab_size=151936,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=4096,eos_token_id=151645)).eval()
M.generation_config.eos_token_id=[151645,151643]

matrix={'meta':{},'data':[{'name':'','source':''}],
    'canvas':{'width':None,'height':0,'padding':dict.fromkeys(('left','right','top','bottom'))},
    'scales':{'x':{'type':'ordinal','domain':[],'range':'width'},'y':{'type':'ordinal','domain':[],'range':'height'},
        'z':{'type':'linear','domain':{'min':None,'max':0},'range':{'min':0,'max':1}},'color':{'type':'ordinal','domain':[],'range':[]}},
    'axes':{'x':{'scale':'','label':''},'y':{'scale':'','label':''}},
    'marks':[{'type':'rect','data':{'name':''},'properties':{'fill':{'scale':'color','field':None},'fillOpacity':{'scale':'z','field':''}}}],
    'legend':{'fill':{'label':''},'fillOpacity':{'label':''}}}
config38={'tcHmiServer':{},'userControls':[],'content':[],'views':[],'userFunctions':[],
    'symbols':{'internal':{}},'trigger':[],'actionTemplates':[],'languages':{},
    'creatorSettings':{'viewport':{'defaultHeight':0,'defaultWidth':0}}}
model={'service':{'_type':'nemo'},'model_name':''}
config40={'input':{},'engine':{'agent':{'model':copy.deepcopy(model)},'checklist_model':copy.deepcopy(model),
    'justification_model':copy.deepcopy(model),'summary_model':copy.deepcopy(model),'rag_embedding':{}},'output':{'_type':'print'}}
CURRENT={}

def select(prefix):
    for key,value in CURRENT.items():
        if prefix.endswith(json.dumps(key)+':'):
            return json.dumps(value,ensure_ascii=True,separators=(',',':'))
    raise AssertionError('unknown fixture field '+prefix[-100:])

def singleton(variable,prefix,target):
    # Only chooses a native *variable value*. It neither emits output nor
    # computes token masks; every original native constraint is intersected.
    assert target.startswith(prefix),(variable,prefix,target)
    tail=target[len(prefix):]
    if variable in ('HEAD','TAIL'):value=tail[:1]
    elif variable=='FIRST':value=tail[:1] if tail.startswith(('}',']')) else ''
    elif variable=='KEY':
        _,end=json.JSONDecoder().raw_decode(tail);value=tail[:end]
    elif variable=='BODY':
        _,end=json.JSONDecoder().raw_decode('"'+tail);value=tail[:end-1]
    elif variable in ('INTEGER','DIGITS'):
        m=re.match(r'[0-9]*',tail);value=m[0]
    elif variable=='FRACTION':
        m=re.match(r'\.[0-9]+',tail);value=m[0] if m else ''
    elif variable=='EXPONENT':
        m=re.match(r'[eE][+-]?[0-9]+',tail);value=m[0] if m else ''
    else:raise AssertionError(variable)
    return re.escape(value)

native=primitives.json_value
try:
    source=native.lmql_code
    lines=[]
    for line in source.splitlines():
        if line.strip()=='start = len(context.prompt)':
            lines.append(line)
            lines.append(line[:len(line)-len(line.lstrip())]+'target = select(PREFIX)')
            continue
        if ' where ' in line:
            statement,constraint=line.rsplit(' where ',1)
            variable=re.search(r'\[([A-Z]+)\]',statement)[1]
            indent=line[:len(line)-len(line.lstrip())]
            lines.append(indent+'fixture_pattern = singleton('+repr(variable)+', context.prompt[start:], target)')
            line=statement+' where ('+constraint+') and REGEX('+variable+', fixture_pattern)'
        lines.append(line)
    # Use the stock decorator's lexical scope; query_from_string deliberately
    # has an empty closure and does not bind a `scope` extra argument.
    JSON_PATTERNS=primitives.JSON_PATTERNS
    async def fixture_json_value(ROOT_HEAD=None,PREFIX=None):
        pass
    fixture_json_value.__doc__='inline-lmql\n'+'\n'.join(lines)+'\n'
    primitives.json_value=lmql.query(fixture_json_value)
    for n,fields,choices in [(31,matrix,{'NAME':'""','NEXT':'}'}),
        (38,config38,{'BASE':'""','SCALE':'"None"','STARTUP':'""','ERROR':'"Ignore"','PROVIDER':'""','NEXT':'}'}),
        (40,config40,{'NEXT':'}'})]:
        if len(sys.argv)>1 and str(n) not in sys.argv[1:]:continue
        CURRENT.clear();CURRENT.update(fields)
        session=Session(M,T,'Qwen/Qwen3-8B',time.monotonic()+180)
        adapter=ManualAdapter(f'benchmark-stress-{n}',T,session)
        adapter.patterns.update({'FIX_'+k:re.escape(v) for k,v in choices.items()})
        lines=[]
        for line in adapter.query_source.splitlines():
            if ' where ' in line:
                statement,constraint=line.rsplit(' where ',1)
                m=re.search(r'\[([A-Z_]+)\]',statement)
                if m and m[1] in choices:
                    line=statement+' where ('+constraint+') and REGEX('+m[1]+', PATTERNS["FIX_'+m[1]+'"])'
            lines.append(line)
        adapter.query=lmql.query_from_string('\n'.join(lines)+'\n',input_variables=['PREFIX','PATTERNS'],is_async=False)
        output,work=adapter.generate(session,dict(final_ids=T.encode('Fixture: ',add_special_tokens=False)),4096)
        result=json.loads(output)
        original=json.loads((SCHEMAS/f'benchmark-stress-{n}.schema.json').read_text())
        validator=validator_for(original)(original)
        assert validator.is_valid(result),list(validator.iter_errors(result))
        assert work['lmql_model_generated']==sum(len(call['output_ids']) for call in session.calls)
        print('positive native subtree fixture',n,repr(output),'generated',work['lmql_model_generated'],flush=True)
finally:
    primitives.json_value=native
