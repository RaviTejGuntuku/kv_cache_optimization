"""Handwritten RunConfig completed-value assertions, not a schema interpreter."""
from .structured_generation_session import ManualConstraintDeadEnd


def fail(keyword, path, message): raise ManualConstraintDeadEnd(keyword, path, message)
def obj(x, keys, p):
    if not isinstance(x, dict): fail('type', p, 'expected object')
    for k in keys:
        if k not in x: fail('required', p+[k], 'missing required member')
def string(x,p):
    if not isinstance(x,str): fail('type',p,'expected string')
def num(x,p):
    if not isinstance(x,(int,float)) or isinstance(x,bool): fail('type',p,'expected number')
def integer(x,p):
    num(x,p)
    if x%1!=0: fail('type',p,'expected integer')
def boolean(x,p):
    if not isinstance(x,bool): fail('type',p,'expected boolean')
def nullable(x,p,check):
    if x is not None: check(x,p)
def optional(x,keys,p,check):
    for k in keys:
        if k in x: check(x[k],p+[k])
def strnull(x,p): nullable(x,p,string)
def intnull(x,p): nullable(x,p,integer)
def numnull(x,p): nullable(x,p,num)
def objectonly(x,p): obj(x,(),p)
def array(x,p,minimum=0):
    if not isinstance(x,list): fail('type',p,'expected array')
    if len(x)<minimum: fail('minItems',p,'array too short')
def stringarray(x,p):
    array(x,p)
    for i,v in enumerate(x): string(v,p+[i])
def constant(x,k,wanted,p):
    if k in x and x[k]!=wanted: fail('const',p+[k],'unexpected discriminator value')
def oneof(x,branches,p):
    matches=0
    for check in branches:
        try: check(x,p); matches+=1
        except ManualConstraintDeadEnd: pass
    if matches!=1: fail('oneOf',p,'matched '+str(matches)+' alternatives; exactly one required')
def nonnegative(x,p):
    integer(x,p)
    if x<0: fail('minimum',p,'expected >= 0')
def positive(x,p):
    integer(x,p)
    if x<=0: fail('exclusiveMinimum',p,'expected > 0')


def source_document(x,p):
    obj(x,('type','git_repo','ref'),p)
    if x['type'] not in ('code','doc'): fail('enum',p+['type'],'unknown source type')
    for k in ('git_repo','ref'):
        string(x[k],p+[k])
        if not x[k]: fail('minLength',p+[k],'expected nonempty string')
    optional(x,('include','exclude'),p,stringarray)
def package(x,p):
    obj(x,('name','version','system'),p)
    for k in ('name','version','system'): string(x[k],p+[k])
    optional(x,('path',),p,strnull)
def sbom_manual(x,p):
    obj(x,('packages',),p);constant(x,'_type','manual',p)
    array(x['packages'],p+['packages'])
    for i,v in enumerate(x['packages']):package(v,p+['packages',i])
def sbom_file(x,p):
    obj(x,('file_path',),p);constant(x,'_type','file',p);string(x['file_path'],p+['file_path'])
def image(x,p):
    obj(x,('source_info','sbom_info'),p)
    optional(x,('name','tag','digest','platform','feed_group'),p,strnull)
    array(x['source_info'],p+['source_info'])
    for i,v in enumerate(x['source_info']):source_document(v,p+['source_info',i])
    oneof(x['sbom_info'],(sbom_manual,sbom_file),p+['sbom_info'])
def vuln(x,p):
    obj(x,('vuln_id',),p);string(x['vuln_id'],p+['vuln_id'])
    optional(x,('description','severity','published_date','last_modified_date','url','feed_group','package','package_version','package_name','package_type'),p,strnull)
    optional(x,('score',),p,numnull)
def scan(x,p):
    obj(x,('vulns',),p);optional(x,('id',),p,string)
    optional(x,('type','started_at','completed_at'),p,strnull)
    array(x['vulns'],p+['vulns'],1)
    for i,v in enumerate(x['vulns']):vuln(v,p+['vulns',i])
def message(x,p):
    obj(x,('scan','image'),p);scan(x['scan'],p+['scan']);image(x['image'],p+['image'])
def input_manual(x,p):
    obj(x,('message',),p);constant(x,'_type','manual',p);message(x['message'],p+['message']);optional(x,('repeat_count',),p,integer)
def input_file(x,p):
    obj(x,('file',),p);constant(x,'_type','file',p);string(x['file'],p+['file']);optional(x,('repeat_count',),p,integer)
def input_http(x,p):
    obj(x,(),p);constant(x,'_type','http',p)
    optional(x,('address','endpoint'),p,string);optional(x,('port','stop_after'),p,integer)
    if 'http_method' in x and x['http_method'] not in ('GET','PATCH','POST','PUT'):fail('enum',p+['http_method'],'invalid HTTP method')
def input_plugin(x,p):
    obj(x,('plugin_name',),p);constant(x,'_type','plugin',p);string(x['plugin_name'],p+['plugin_name']);optional(x,('plugin_config',),p,objectonly)


def service_nemo(x,p):
    obj(x,(),p);constant(x,'_type','nemo',p);optional(x,('api_key','org_id'),p,strnull);optional(x,('retry_count',),p,nonnegative)
def service_openai(x,p):
    obj(x,(),p);constant(x,'_type','openai',p);optional(x,('api_key','base_url'),p,strnull)
def service_nv(x,p):
    obj(x,(),p);constant(x,'_type','nvfoundation',p);optional(x,('api_key','base_url'),p,strnull)
def model_base(x,p):
    obj(x,('service','model_name'),p);string(x['model_name'],p+['model_name']);optional(x,('prompt',),p,strnull)
def model_nemo(x,p):
    model_base(x,p);service_nemo(x['service'],p+['service'])
    optional(x,('customization_id',),p,strnull)
    optional(x,('temperature','top_p','beam_search_diversity_rate','repetition_penalty','length_penalty'),p,num)
    if 'temperature' in x and not 0<=x['temperature']<=1:fail('minimum/maximum',p+['temperature'],'expected [0,1]')
    optional(x,('top_k',),p,nonnegative);optional(x,('random_seed',),p,intnull)
    optional(x,('tokens_to_generate','beam_width'),p,integer);optional(x,('logprobs',),p,boolean)
def model_openai(x,p):
    model_base(x,p);service_openai(x['service'],p+['service'])
    optional(x,('temperature','top_p'),p,num);optional(x,('seed',),p,intnull);optional(x,('max_retries',),p,integer);optional(x,('json',),p,boolean)
def model_nv(x,p):
    model_base(x,p);constant(x,'_type','nvfoundation',p);service_nv(x['service'],p+['service'])
    optional(x,('temperature',),p,num);optional(x,('top_p',),p,numnull);optional(x,('max_tokens',),p,positive);optional(x,('seed',),p,intnull)
def models(x,p):oneof(x,(model_nemo,model_openai,model_nv),p)
def embed_hf(x,p):
    obj(x,('model_name',),p);constant(x,'_type','huggingface',p);string(x['model_name'],p+['model_name']);optional(x,('model_kwargs','encode_kwargs'),p,objectonly)
def embed_openai(x,p):
    obj(x,(),p);constant(x,'_type','openai',p);optional(x,('openai_api_key',),p,strnull);optional(x,('max_retries','chunk_size'),p,integer)
def embed_nim(x,p):
    obj(x,('model',),p);constant(x,'_type','nim',p);string(x['model'],p+['model']);optional(x,('api_key',),p,strnull);optional(x,('max_batch_size',),p,integer)
    if 'truncate' in x and x['truncate'] not in ('NONE','START','END'):fail('enum',p+['truncate'],'invalid truncate mode')
def engine(x,p):
    obj(x,('agent','checklist_model','justification_model','rag_embedding','summary_model'),p)
    agent=x['agent'];q=p+['agent'];obj(agent,('model',),q);models(agent['model'],q+['model'])
    optional(agent,('version_compare_tool','prompt_examples','verbose','return_intermediate_steps','return_source_documents'),q,boolean)
    for k in ('checklist_model','justification_model','summary_model'):models(x[k],p+[k])
    oneof(x['rag_embedding'],(embed_hf,embed_openai,embed_nim),p+['rag_embedding'])
    optional(x,('sbom_faiss_dir',),p,strnull)


def output_print(x,p):obj(x,(),p);constant(x,'_type','print',p)
def output_file(x,p):
    obj(x,(),p);constant(x,'_type','file',p);optional(x,('file_path','markdown_dir'),p,strnull);optional(x,('overwrite',),p,boolean)
def output_http(x,p):
    obj(x,('url','endpoint'),p);constant(x,'_type','http',p)
    for k in ('url','endpoint'):string(x[k],p+[k])
def output_plugin(x,p):
    obj(x,('plugin_name',),p);constant(x,'_type','plugin',p);string(x['plugin_name'],p+['plugin_name']);optional(x,('plugin_config',),p,objectonly)
def general(x,p):
    obj(x,(),p);optional(x,('base_vdb_dir','base_git_dir'),p,string);optional(x,('cache_dir',),p,strnull)
    optional(x,('enable_llm_list_parsing','ignore_build_vdb_errors','use_uvloop','code_search_tool'),p,boolean)
    optional(x,('max_retries',),p,nonnegative);optional(x,('model_max_batch_size','num_threads','pipeline_batch_size'),p,positive)


def check40(key,x):
    if key=='input':oneof(x,(input_manual,input_file,input_http,input_plugin),[key])
    elif key=='engine':engine(x,[key])
    elif key=='output':oneof(x,(output_print,output_file,output_http,output_plugin),[key])
    elif key=='general':general(x,[key])
