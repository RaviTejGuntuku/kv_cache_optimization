"""CPU oracle agreement for handwritten completed-value checks; no gold inputs."""
import copy
import json
from pathlib import Path
from jsonschema.validators import validator_for
from benchmarking.grammar_headroom.manual_lmql_case31 import check31
from benchmarking.grammar_headroom.structured_generation_session import ManualConstraintDeadEnd

ROOT = Path(__file__).resolve().parents[3] / '20261108__schema_stress_24/schemas'

def matrix():
    return {'name':'','type':'matrix-diagram','meta':{},
        'data':[{'name':'','source':''}],
        'canvas':{'width':None,'height':0,'padding':dict.fromkeys(('left','right','top','bottom'))},
        'scales':{'x':{'type':'ordinal','domain':[],'range':'width'},
            'y':{'type':'ordinal','domain':[],'range':'height'},
            'z':{'type':'linear','domain':{'min':None,'max':0},'range':{'min':0,'max':1}},
            'color':{'type':'ordinal','domain':[],'range':[]}},
        'axes':{'x':{'label':'','scale':''},'y':{'label':'','scale':''}},
        'marks':[{'type':'rect','data':{'name':''},'properties':{'fill':{'scale':'color','field':None},'fillOpacity':{'scale':'z','field':''}}}],
        'legend':{'fill':{'label':''},'fillOpacity':{'label':''}}}

def accepts31(x):
    try:
        for key in ('data','canvas','scales','axes','marks','legend','settings','brushes'):
            if key in x: check31(key, x[key])
        return True
    except ManualConstraintDeadEnd:
        return False

original = json.loads((ROOT / 'benchmark-stress-31.schema.json').read_text())
v = validator_for(original)(original)
fixtures = [matrix()]
for data in [
    [{'name':'','url':'','source':None}],
    [{'name':'','source':'','url':False}],
    [{'name':'','rownames':[],'colnames':[],'values':[[]]}],
    [{'name':'','rownames':[],'colnames':[],'values':[[]],'source':42,'url':None}],
    [{'name':'','source':'','url':''}],
    [{'name':'','rownames':[],'colnames':[],'values':[[]],'source':''}],
    [{'name':'','rownames':[],'colnames':[],'values':[]}],
    []]:
    x=matrix();x['data']=data;fixtures.append(x)
for value in [0, 1.0, None, -1, True, 1.5]:
    x=matrix();x['canvas']['width']=value;fixtures.append(x)
for value in [-0.1, 0, .5, 1, 1.1, True, None]:
    x=matrix();x['scales']['z']['range']['min']=value;fixtures.append(x)
for value in [None, '', 0, True, [], {}]:
    x=matrix();x['marks'][0]['properties']['fill']['field']=value;fixtures.append(x)
for x in fixtures:
    assert accepts31(x)==v.is_valid(x), (x,list(v.iter_errors(x)))
print('case31 oracle agreement',len(fixtures),'fixtures')

from benchmarking.grammar_headroom.manual_lmql_case40 import check40

def model40(kind='nemo'):
    return {'model_name':'','service':{'_type':kind}}

def config40():
    m=model40()
    return {'input':{},'engine':{'agent':{'model':copy.deepcopy(m)},'checklist_model':copy.deepcopy(m),'justification_model':copy.deepcopy(m),'summary_model':copy.deepcopy(m),'rag_embedding':{}},'output':{'_type':'print'}}

def accepts40(x):
    try:
        for key in ('input','engine','output','general'):
            if key in x:check40(key,x[key])
        return True
    except ManualConstraintDeadEnd:return False

original=json.loads((ROOT/'benchmark-stress-40.schema.json').read_text());v=validator_for(original)(original)
fixtures=[config40()]
for value in [{},{'file':''},{'file':123},{'_type':'file','file':''},{'_type':'http'},{'_type':'plugin','plugin_name':'','plugin_config':{}},{'_type':'nope'},{'_type':'http','http_method':'DELETE'}]:
    x=config40();x['input']=value;fixtures.append(x)
for value in [{},{'_type':'print'},{'file_path':123},{'file_path':None},{'_type':'http','url':'','endpoint':''},{'_type':'plugin','plugin_name':''},{'_type':'file','overwrite':True},{'_type':'file','overwrite':1}]:
    x=config40();x['output']=value;fixtures.append(x)
for value in [model40('nemo'),model40('openai'),model40('nvfoundation'),{'service':{},'model_name':''},{'service':{},'model_name':'','_type':'invalid','temperature':2},{'service':{'_type':'nemo'},'model_name':'','temperature':2},{'service':{'_type':'nvfoundation'},'model_name':'','max_tokens':0},{'service':{'_type':'openai'},'model_name':'','seed':None}]:
    x=config40();x['engine']['agent']['model']=value;fixtures.append(x)
for value in [{},{'model_name':''},{'model_name':123},{'_type':'huggingface','model_name':'','model_kwargs':{}},{'_type':'nim','model':''},{'_type':'nim','model':'','truncate':'END'},{'_type':'openai','openai_api_key':None}]:
    x=config40();x['engine']['rag_embedding']=value;fixtures.append(x)
for field,value in [('model_max_batch_size',0),('model_max_batch_size',1),('num_threads',True),('max_retries',-1),('max_retries',0),('cache_dir',None),('cache_dir',3)]:
    x=config40();x['general']={field:value};fixtures.append(x)
for x in fixtures:
    assert accepts40(x)==v.is_valid(x),(x,list(v.iter_errors(x)))
print('case40 oracle agreement',len(fixtures),'fixtures')

from benchmarking.grammar_headroom.manual_lmql_case38 import check38

def config38():
    return {'basePath':'','scaleMode':'None','startupView':'','tcHmiServer':{},
        'userControls':[],'content':[],'views':[],'userFunctions':[],
        'symbols':{'internal':{}},'trigger':[],'actionTemplates':[],'languages':{},
        'creatorSettings':{'viewport':{'defaultWidth':0,'defaultHeight':0}},
        'binding':{'symbolError':'Ignore'},'systemPopups':{'providerName':''}}

def accepts38(x):
    try:
        for k,v in x.items():check38(k,v)
        return True
    except ManualConstraintDeadEnd:return False

original=json.loads((ROOT/'benchmark-stress-38.schema.json').read_text());v=validator_for(original)(original)
fixtures=[config38()]
for a in [
    {'objectType':'Comment'},
    {'objectType':'Comment','target':3},
    {'objectType':'Condition','true':None,'false':42},
    {'objectType':'Condition','true':{},'false':[],'parts':[{'then':3}]},
    {'objectType':'Condition','true':{},'false':[],'parts':[{'then':3,'else':3}]},
    {'objectType':'Condition','true':{},'false':[],'parts':[{'if':None}]},
    {'objectType':'Condition','true':{},'false':[],'parts':[{'showThenActions':None}]},
    {'objectType':'ControlApiFunction','control':'','fn':''},
    {'objectType':'Function','fn':'','fnParams':[]},
    {'objectType':'Function','fn':''},
    {'objectType':'ActionTemplate','templateName':'','fnParams':[]},
    {'objectType':'JavaScript','sourceLines':[],'waitMode':'Synchronous'},
    {'objectType':'WriteToSymbol','symbolExpression':'%s%x%s%','value':{'objectType':'StaticValue','value':0,'valueType':''}},
    {'objectType':'WriteToSymbol','symbolExpression':'%s%x%i%','value':{'objectType':'StaticValue','value':0,'valueType':''}},
    {'objectType':'WriteToSymbol','symbolExpression':'%s%x%s%\n','value':{'objectType':'StaticValue','value':None,'valueType':''}},
    {'objectType':'WriteToSymbol','symbolExpression':'%ctrl%x%ctrl%\n','value':{'objectType':'Symbol','symbolExpression':'%i%a%i%'}},
]:
    x=config38();x['trigger']=[{'event':'e','actions':[a]}];fixtures.append(x)
for field,vals in {
    'tcHmiServer':[{'websocketIntervalTime':0},{'websocketIntervalTime':-1},{'websocketIntervalTime':1.0},{'websocketIntervalTime':True},{'websocketTimeout':1.5},{'websocketSystemTimeout':1.0}],
    'languages':[{}, {'en':''},{'en':[]},{'en':['a','b']},{'en':False},{'en':{}}],
    'languagesForControls':[{'x':{'languages':42}}, {'x':42}],
    'symbols':[{'internal':{'x':{'type':'tchmi:'}}},{'internal':{'x':{'type':'tchmi:\n'}}},{'internal':{'x':{'type':'short'}}}],
    'themes':[{'x':{'resources':[{}]}},{'x':{'resources':[{'name':''}]}},{'x':3}],
    'tcspeech':[{'defaultVolume':0},{'defaultVolume':1},{'defaultVolume':True},{'defaultVolume':1.1}],
    'binding':[{'symbolError':'Reset'},{'symbolError':'Ignore','x':0}],
    'systemKeyboard':[{'providerName':'','projectKeyboardMapping':{'x':{'decimal':'','numeric':'','text':'','extra':'yes'}}},{'providerName':'','projectKeyboardMapping':{'x':{'decimal':'','numeric':'','text':'','extra':3}}}],
}.items():
    for val in vals:
        x=config38();x[field]=val;fixtures.append(x)
for x in fixtures:
    assert accepts38(x)==v.is_valid(x),(x,list(v.iter_errors(x)))
print('case38 oracle agreement',len(fixtures),'fixtures')

from benchmarking.grammar_headroom.manual_lmql_case30 import check_expiration30,check_handle_oneof30
original=json.loads((ROOT/'benchmark-stress-30.schema.json').read_text());defs=original['definitions']
refs=lambda name:validator_for(original)({'$ref':'#/definitions/'+name,'definitions':defs})
expiry=refs('expirationTimeout');count=0
for text in ['', '0','23','24','1:59','1:60','1:2:3.1234567','1:2:3.12345678','-١.02:00:00','0\n','0\nx','1:2.','01:00059:0059.١٢']:
    try:check_expiration30(text);actual=True
    except ManualConstraintDeadEnd:actual=False
    assert actual==expiry.is_valid(text),(text,list(expiry.iter_errors(text)));count+=1
handle=refs('handle')
for haskey in (False,True):
    for kind in ('SystemRuntime','Dictionary','SystemWeb','MsMemory','Redis','Couchbase','Memcached','other',None,False,3,{},[]):
        x={'type':'custom','knownType':kind}
        if haskey:x['key']='k'
        try:check_handle_oneof30(x);actual=True
        except ManualConstraintDeadEnd:actual=False
        assert actual==handle.is_valid(x),(x,list(handle.iter_errors(x)));count+=1
for x in [
    {'knownType':'Dictionary','type':'custom','key':None},
    {'knownType':'Dictionary','type':'custom','key':''},
    {'knownType':'Dictionary','type':'custom','key':5},
    {'knownType':'Dictionary','type':'custom','key':{}},
    {'knownType':'Dictionary','type':'custom','key':[]},
    {'knownType':'Dictionary','type':'custom','key':'k'},
    {'knownType':'Dictionary','type':'custom'},
    {'knownType':'Redis','type':'custom','key':None},
    {'knownType':'Redis','type':'custom'},
    {'knownType':'Redis','type':'custom','key':'k'},
    {'knownType':'Dictionary','key':None,'type':None},
    {'knownType':'Dictionary','type':''}]:
    try:check_handle_oneof30(x);actual=True
    except ManualConstraintDeadEnd:actual=False
    assert actual==handle.is_valid(x),(x,list(handle.iter_errors(x)));count+=1
host=refs('host')
for value in ('example.com','127.0.0.1','::1','',None,False,3,[],{}):
    assert not host.is_valid(value);count+=1
print('case30 oracle agreement',count,'fixtures')
