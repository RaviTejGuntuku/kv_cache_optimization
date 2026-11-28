"""Handwritten completed-subtree checks, never a JSON Schema interpreter.

These ordinary Python checks run in native LMQL program control flow, not where
callbacks. A failed check is terminal; no generation is retried or repaired.
"""
import json
import re


def _pairs(pairs):
    value={}
    for key,item in pairs:
        if key in value:raise ValueError('duplicate key')
        value[key]=item
    return value


def decode(text):
    return json.loads(text,object_pairs_hook=_pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def string(x):return isinstance(x,str)
def boolean(x):return type(x) is bool
def number(x):return type(x) in (int,float)
def integer(x):return number(x) and x==int(x)
def anything(x):return True

def equal(a,b):
    if boolean(a) or boolean(b):return type(a) is type(b) and a==b
    if number(a) or number(b):return number(a) and number(b) and a==b
    if type(a) is not type(b):return False
    if isinstance(a,list):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    return a==b

def enum(*values):return lambda x:any(equal(x,v) for v in values)
def nullable(check):return lambda x:x is None or check(x)
def pattern(regex):return lambda x:string(x) and re.search(regex,x) is not None
def bounded(low=0,high=None):return lambda x:string(x) and len(x)>=low and (high is None or len(x)<=high)
def array(check,minimum=0,unique=False):
    return lambda x:isinstance(x,list) and len(x)>=minimum and all(check(v) for v in x) and (not unique or all(not equal(v,w) for i,v in enumerate(x) for w in x[:i]))
def record(x,required,checks,closed=False):
    return isinstance(x,dict) and set(required)<=x.keys() and (not closed or x.keys()<=checks.keys()) and all(checks[k](v) for k,v in x.items() if k in checks)
def one(*checks):return lambda x:sum(bool(check(x)) for check in checks)==1
def parse_check(check,text):
    try:return check(decode(text))
    except (ValueError,TypeError,OverflowError):return False


# 36: exactly-one checks count actual branch validity, including malformed extras.
def _36_suggestion(x):
    return record(x,('displayText',),{'displayText':bounded(1,25),
        'postback':lambda y:record(y,('data',),{'data':bounded(0,2048)})})
def _36_member(name,check):
    return lambda x:record(x,(name,),{name:check})
def _36_location(x):
    return record(x,(),{'latitude':number,'longitude':number,'label':bounded(1,100),'query':bounded(1,200)}) and (({'latitude','longitude'}<=x.keys()) != ('query'in x))
def _36_url(x):
    def opening(y):
        return one(lambda z:record(z,('url','application'),{'url':string,'application':enum('browser')}),
            lambda z:record(z,('url','application'),{'url':string,'application':enum('webview'),
                'viewMode':enum('full','half','tall'),'parameters':bounded(1,200)}))(y)
    return _36_member('openUrl',opening)(x)
def _36_dialer(x):
    ordinary=lambda y:record(y,('phoneNumber',),{'phoneNumber':string,'fallbackUrl':string})
    enriched=lambda y:record(y,('phoneNumber',),{'phoneNumber':string,'fallbackUrl':string,'subject':bounded(0,60)})
    return one(_36_member('dialPhoneNumber',ordinary),_36_member('dialEnrichedCall',enriched),_36_member('dialVideoCall',ordinary))(x)
def _36_map(x):
    return one(_36_member('showLocation',lambda y:record(y,('location',),{'location':_36_location,'fallbackUrl':string})),
        _36_member('requestLocationPush',lambda y:isinstance(y,dict)))(x)
def _36_calendar(x):
    return _36_member('createCalendarEvent',lambda y:record(y,('startTime','endTime','title'),{
        'startTime':string,'endTime':string,'title':bounded(1,100),'description':bounded(1,500),'fallbackUrl':string}))(x)
def _36_compose(x):
    return one(_36_member('composeTextMessage',lambda y:record(y,('phoneNumber','text'),{'phoneNumber':string,'text':bounded(0,100)})),
        _36_member('composeRecordingMessage',lambda y:record(y,('phoneNumber','type'),{'phoneNumber':string,'type':enum('AUDIO','VIDEO')})))(x)
def _36_action(x):
    def typed(check):return lambda y:isinstance(y,dict) and check(y)
    return _36_suggestion(x) and one(_36_member('urlAction',typed(_36_url)),
        _36_member('dialerAction',typed(_36_dialer)),_36_member('mapAction',typed(_36_map)),
        _36_member('calendarAction',typed(_36_calendar)),_36_member('composeAction',typed(_36_compose)),
        _36_member('deviceAction',typed(_36_member('requestDeviceSpecifics',lambda y:isinstance(y,dict)))),
        _36_member('settingsAction',typed(one(_36_member('disableAnonymization',lambda y:isinstance(y,dict)),
            _36_member('enableDisplayedNotifications',lambda y:isinstance(y,dict))))))(x)
def _36_entry(x,level):
    choices=[_36_member('reply',_36_suggestion),_36_member('action',_36_action)]
    if level<2:
        choices.append(_36_member('menu',lambda y:record(y,('displayText','entries'),{
            'displayText':bounded(1,25),'entries':lambda z:_36_entries(z,level+1)})))
    return one(*choices)(x)
def _36_entries(x,level):return array(lambda y:_36_entry(y,level),1)(x) and len(x)<=5
def check36_menu(text):
    return parse_check(lambda x:record(x,('entries',),{'entries':lambda y:_36_entries(y,0)}),text)


# 37: JSON-value uniqueness uses structural JSON equality, never raw spelling.
def integer4(x):return type(x) is int

def _37_unique(check):return array(check,1,True)
def _37_constraints(x,kind):
    checks={'required':boolean}
    if kind!='boolean':checks['unique']=boolean
    if kind in ('string','number','integer','yearmonth'):checks['pattern']=string
    if kind in ('string','object','geojson','array'):
        checks.update(minLength=integer4,maxLength=integer4)
    if kind in ('number','integer','year','date','time','datetime','yearmonth','duration'):
        limit=number if kind=='number' else integer4 if kind in ('integer','year') else string
        checks.update(minimum=lambda y:string(y) or limit(y),maximum=lambda y:string(y) or limit(y))
    if kind in ('number','integer','year','object','geojson','array','geopoint'):
        alternate=number if kind=='number' else integer4 if kind in ('integer','year') else (lambda y:isinstance(y,dict)) if kind in ('object','geojson') else (lambda y:isinstance(y,list))
        options=[_37_unique(string),_37_unique(alternate)]
        if kind=='geopoint':options=[_37_unique(string),_37_unique(lambda y:isinstance(y,list)),_37_unique(lambda y:isinstance(y,dict))]
        checks['enum']=one(*options)
    else:
        checks['enum']=_37_unique(boolean if kind=='boolean' else anything if kind=='any' else string)
    return record(x,(),checks)
def _37_field_branch(x,kind):
    checks={'name':string,'title':string,'description':string,'rdfType':string,
        'type':enum(kind),'constraints':lambda y:_37_constraints(y,kind)}
    if kind=='string':checks['format']=enum('default','email','uri','binary','uuid')
    elif kind=='geopoint':checks['format']=enum('default','array','object')
    elif kind=='geojson':checks['format']=enum('default','topojson')
    elif kind not in ('date','time','datetime','any'):checks['format']=enum('default')
    if kind in ('number','integer'):checks['bareNumber']=boolean
    if kind=='number':checks.update(decimalChar=string,groupChar=string)
    if kind=='boolean':checks.update(trueValues=array(string,1),falseValues=array(string,1))
    return record(x,('name',) if kind in ('string','number') else ('name','type'),checks)
def _37_field(x):
    return any(_37_field_branch(x,kind) for kind in ('string','number','integer','date','time','datetime','year','yearmonth','boolean','object','geopoint','geojson','array','duration','any'))
def _37_foreign(x):
    def branch(array_form):
        ref=lambda y:record(y,('resource','fields'),{'resource':string,'fields':_37_unique(string) if array_form else string})
        return record(x,('fields','reference'),{'fields':array(string) if array_form else string,'reference':ref})
    return branch(True)!=branch(False)
def check37_fields(text):return parse_check(array(_37_field,1),text)
def check37_primary(text):return parse_check(lambda x:string(x) or _37_unique(string)(x),text)
def check37_foreign(text):return parse_check(array(_37_foreign,1),text)
def check37_missing(text):return parse_check(array(string,1),text)


# 44: open visualization records, including the missing-series-type overlap.
def _44_nonnegative_number(x):return number(x) and x>=0
def _44_nonnegative_integer(x):return integer(x) and x>=0
def _44_channel(x):return integer(x) and 0<=x<=255
def _44_rgb(x):return record(x,('red','green','blue'),dict.fromkeys(('red','green','blue'),_44_channel))
def _44_rgba(x):return record(x,('alpha','red','green','blue'),dict.fromkeys(('alpha','red','green','blue'),_44_channel))
def _44_xy(x):return record(x,('x','y'),{'x':number,'y':number})
def _44_xyz(x):return record(x,('x','y','z'),dict.fromkeys(('x','y','z'),number))
def _44_minmax(x):return record(x,('max','min'),{'max':number,'min':number})
def _44_bounds(x):return record(x,('x','y','z'),dict.fromkeys(('x','y','z'),_44_minmax))
def _44_target(x):return record(x,('keep-ratio',),{'keep-ratio':boolean,**dict.fromkeys(('height','width','depth'),_44_nonnegative_number)})
def _44_axis(x):
    return record(x,('bound-mode','max','min','name','scale'),{'bound-mode':enum('fixed','highest value'),
        'max':number,'min':number,'name':string,'scale':enum('linear','logarithmic')})
def _44_category_axis(x):return record(x,('name','values'),{'name':string,'values':array(lambda y:record(y,('id','value'),{'id':integer,'value':string}))})
def _44_area(x):
    return record(x,('border-color','border-mode','fill-color','fill-mode','height','id','name','points','type'),{
        'border-color':_44_rgb,'fill-color':_44_rgb,'border-mode':enum('solid','hidden'),'fill-mode':enum('solid','hidden'),
        'height':number,'id':integer,'name':string,'type':enum('rectangular-area'),
        'points':lambda y:array(_44_xy,4)(y) and len(y)==4})
def _44_building(x):
    return record(x,('bounds','color','floors','id','rooms','type','visible'),{'bounds':_44_bounds,'color':_44_rgb,
        'floors':_44_nonnegative_integer,'id':integer,'rooms':lambda y:record(y,('x','y'),{'x':_44_nonnegative_integer,'y':_44_nonnegative_integer}),
        'type':enum('building'),'visible':boolean})
def _44_configuration(x):
    return record(x,('module-version',),{'max-time-ms':_44_nonnegative_integer,'time-step':_44_nonnegative_integer,
        'module-version':lambda y:record(y,('major','minor','patch','suffix'),{'major':integer,'minor':integer,'patch':integer,'suffix':string})})
def _44_decoration(x):
    return record(x,('target-scale','id','model','opacity','orientation','position','scale','type'),{
        'target-scale':_44_target,'id':integer,'model':string,'orientation':_44_xyz,'position':_44_xyz,
        'scale':_44_nonnegative_number,'type':enum('decoration')})
def _44_node(x):
    return record(x,('target-scale','id','model','name','offset','orientation','position','trail-enabled','trail-color','scale','type','visible'),{
        'target-scale':_44_target,'id':integer,'model':string,'name':string,'offset':_44_xyz,'orientation':_44_xyz,'position':_44_xyz,
        'base-color':_44_rgb,'highlight-color':_44_rgb,'trail-color':_44_rgb,'trail-enabled':boolean,
        'scale':_44_nonnegative_number,'visible':boolean,'type':enum('node')})
def _44_stream(x):return record(x,('id','name','type','visible'),{'id':integer,'name':string,'type':enum('stream'),'visible':boolean,'color':_44_rgb})
def _44_event(x):
    if not record(x,('nanoseconds','type'),{'nanoseconds':integer,'type':string}):return False
    kind=x['type']
    if kind in ('node-position','node-orientation','decoration-position','decoration-orientation'):
        return record(x,('id','x','y','z'),{'id':integer,'x':number,'y':number,'z':number})
    if kind=='node-model-change':return record(x,('id','model'),{'id':integer,'model':string})
    if kind=='node-color':return record(x,('id','color-type'),{'id':integer,'color-type':enum('base','highlight'),'color':_44_rgb})
    if kind=='xy-series-append':return record(x,('series-id','x','y'),{'series-id':integer,'x':number,'y':number})
    if kind=='xy-series-append-array':return record(x,('series-id','points'),{'series-id':integer,'points':array(_44_xy)})
    if kind=='xy-series-clear':return record(x,('series-id',),{'series-id':integer})
    if kind=='category-series-append':return record(x,('series-id','category','value'),{'series-id':integer,'category':integer,'value':number})
    if kind=='stream-append':return record(x,('stream-id','data'),{'stream-id':integer,'data':string})
    if kind in ('logical-link-create','logical-link-update'):
        return record(x,('link-id','nodes','active','color','diameter'),{'link-id':integer,'nodes':array(integer),
            'active':boolean,'color':_44_rgb,'diameter':_44_nonnegative_integer})
    return True

def _44_series(x):
    if not isinstance(x,dict):return False
    absent='type'not in x
    kind=x.get('type')
    if absent or kind=='xy-series':
        if not record(x,('color','connection','id','labels','legend','name','visible','x-axis','y-axis'),{
            'color':_44_rgba,'connection':enum('none','line','spline'),'id':integer,'labels':enum('hidden','shown'),
            'legend':string,'name':string,'visible':boolean,'x-axis':_44_axis,'y-axis':_44_axis}):return False
    if absent or kind=='category-value-series':
        if not record(x,('auto-update','color','id','legend','name','visible','x-axis','y-axis'),{
            'auto-update':boolean,'auto-update-interval':_44_nonnegative_number,'auto-update-increment':number,
            'color':_44_rgba,'id':integer,'legend':string,'name':string,'visible':boolean,
            'x-axis':_44_axis,'y-axis':_44_category_axis}):return False
    if absent or kind=='series-collection':
        if not record(x,('child-series','id','name','x-axis','y-axis'),{'child-series':array(integer),'id':integer,
            'name':string,'x-axis':_44_axis,'y-axis':_44_axis}):return False
    return True

def _44_link(x):
    if not record(x,('type',),{'type':string}):return False
    if x['type']=='point-to-point':return record(x,('node-ids',),{'node-ids':array(integer)})
    if x['type']=='logical':return record(x,('id','color','active','diameter','nodes'),{'id':_44_nonnegative_integer,
        'color':_44_rgb,'active':boolean,'diameter':_44_nonnegative_integer,'nodes':array(integer)})
    return True

def check44_areas(text):return parse_check(array(_44_area),text)
def check44_buildings(text):return parse_check(array(_44_building),text)
def check44_configuration(text):return parse_check(_44_configuration,text)
def check44_decorations(text):return parse_check(array(_44_decoration),text)
def check44_events(text):return parse_check(array(_44_event),text)
def check44_nodes(text):return parse_check(array(_44_node),text)
def check44_series(text):return parse_check(array(_44_series),text)
def check44_streams(text):return parse_check(array(_44_stream),text)
def check44_links(text):return parse_check(array(_44_link),text)


# 39: manually written closed biological record checks.
def _39_record(x,required,fields):return record(x,required,fields,True)
_39_id=pattern(r'^[^, ]*$')
_39_subcluster=pattern(r'^[^,\- ]*$')
_39_smiles=pattern(r'^[\[\]a-zA-Z0-9\@()=\/\\#+.%*-]+$')
_39_module=pattern(r'^[A-Z]*[0-9]+[A-Z]*$')
_39_aa=enum('alanine','arginine','asparagine','aspartic acid','cysteine','glutamic acid','glutamine','glycine','histidine','isoleucine','leucine','lysine','methionine','phenylalanine','proline','serine','threonine','tryptophan','tyrosine','valine')
_39_evidence=enum('Activity assay','ACVS assay','ATP-PPi exchange assay','Enzyme-coupled assay','Feeding study','Heterologous expression','Homology','HPLC','In-vitro experiments','Knock-out studies','Mass spectrometry','NMR','Radio labelling','Sequence-based prediction','Steady-state kinetics','Structure-based inference','X-ray crystallography')
_39_activity=enum('adhesion','anthelmintic','antialgal','antibacterial','antibacterial (Gram-negative)','antibacterial (Gram-positive)','anticancer','anticoccidial','antifungal','antiinflammatory','antimalarial','antineoplastic','antioomycete','antioxidant','antiparasidal','antiplasmodial','antiproliferative','antiprotozoal','antitubulin','antitumor','antiviral','biofilm','carbon storage','cell differentiation','cell envelope','cell protectant','cell wall','cold stress','cyst formation','cytotoxic','denitrificative','dermatotoxic','DNA-interfering','emulsifier','enterotoxic','exopolysaccharide','extracelluar capsule','flavor','fluorescent','hemolytic','hepatotoxic','herbicidal','immunomodulatory','immunosuppressive','inducer','inhibitor','insecticidal','ionophore','iron reducing','irritant','morphogen','neuroprotective','neurotoxic','nitrogen reduction','odorous metabolite','osmolytic','other','phytotoxic','pigment','predation','radical scavenging','regulatory','siderophore','signalling','sodium channel blocking','surfactant','swarming motility','toxic','tumor promoter','UV protective','vesicant','virulence factor')
_39_publication=one(pattern(r'^pubmed:(\d+)$'),pattern(r'^doi:10\.\d{4,9}/[-\._;()/:a-zA-Z0-9]+$'),
    pattern(r'^patent:(.+)$'),pattern(r'^url:https?:\/\/(www\.)?[-a-zA-Z0-9@:%._\+~#=]{2,256}\.[a-z]{2,6}\b([-a-zA-Z0-9@:%_\+.~#?&//=]*)$'))
_39_database=one(pattern(r'^pubchem:(\d+)$'),pattern(r'^chebi:(\d+)$'),pattern(r'^chembl:CHEMBL(\d+)$'),pattern(r'^chemspider:(\d+)$'),pattern(r'^npatlas:NPA(\d+)$'),pattern(r'^lotus:Q(\d+)$'))
def _39_tool(x):return _39_record(x,(),{'name':string,'version':string})
def _39_chemical_activity(x):
    return _39_record(x,('activity',),{'activity':_39_activity,'comment':string}) and (x['activity']!='other' or 'comment'in x)
def _39_compound(x):
    return _39_record(x,(),{'chem_acts':array(_39_chemical_activity),
        'chem_moieties':array(lambda y:_39_record(y,('moiety',),{'moiety':string,'subcluster':array(_39_subcluster)})),
        'chem_struct':_39_smiles,'chem_synonyms':array(string),
        'chem_targets':array(lambda y:_39_record(y,(),{'publications':array(_39_publication),'target':string})),
        'compound':pattern(r"^[a-zA-Zα-ωΑ-Ω0-9\[\]'()/&,. +-]+$"),'database_id':array(_39_database),
        'evidence':array(string),'mass_spec_ion_type':string,'mol_mass':lambda y:number(y) and y>=0,'molecular_formula':string})
def _39_substrate(x):
    return _39_record(x,('name','structure'),{'name':string,'structure':_39_smiles,'evidence':array(_39_evidence),
        'publications':array(anything),'tool':_39_tool})  # original misspells items as itmes

def _39_domain(x):
    return _39_record(x,('location','name'),{'location':lambda y:_39_record(y,('begin','end'),{
        'begin':lambda z:number(z) and z>=0,'end':lambda z:number(z) and z>=1}),
        'name':string,'substrates':array(_39_substrate)})
def _39_annotation(x):
    return _39_record(x,(),{'comments':string,'domains':array(_39_domain),
        'functions':array(lambda y:_39_record(y,('category','evidence'),{'category':string,
            'evidence':array(enum('Sequence-based prediction','Other in vivo study','Heterologous expression','Knock-out','Activity assay'))})),
        'id':_39_id,'mut_pheno':string,'name':_39_id,'product':string,'publications':array(_39_publication),'tailoring':array(string)})
def _39_gene_location(x):
    return _39_record(x,('exons','strand'),{'strand':enum(-1,1),'exons':array(lambda y:_39_record(y,('start','end'),{
        'start':lambda z:integer(z) and z>=1,'end':lambda z:integer(z) and z>=2}),1)})
def _39_genes(x):
    return _39_record(x,(),{'annotations':array(_39_annotation),
        'extra_genes':array(lambda y:_39_record(y,('id','location'),{'id':_39_id,'location':_39_gene_location,'translation':string})),
        'operons':array(lambda y:_39_record(y,('genes','evidence'),{'genes':array(string,1),
            'evidence':array(enum('Sequence-based prediction','RACE','ChIPseq','RNAseq'))}))})
def _39_loci(x):
    return _39_record(x,('completeness','accession'),{'accession':pattern(r'^([A-Za-z0-9_]{3,}\.\d)|(MIBIG\.BGC\d{7}\.\d)$'),
        'completeness':enum('incomplete','complete','Unknown'),'end_coord':lambda y:integer(y) and y>=2,
        'start_coord':lambda y:integer(y) and y>=1,'mixs_compliant':boolean,
        'evidence':array(enum('Homology-based prediction','Correlation of genomic and metabolomic data',
            'Gene expression correlated with compound production','Knock-out studies','Enzymatic assays','Heterologous expression','In vitro expression'))})
def _39_noncanonical(x):
    return _39_record(x,(),{'evidence':array(enum('Sequence-based prediction','Structure-based inference','Activity assay')),
        'iterated':boolean,'non_elongating':boolean,'skipped':boolean})
def _39_named_structure(x):
    return _39_record(x,('name','structure'),{'name':string,'structure':_39_smiles,'evidence':array(_39_evidence),'publications':array(_39_publication)})
def _39_amino_substrate(x):
    return _39_record(x,('name','proteinogenic','structure'),{'name':string,'proteinogenic':boolean,'structure':_39_smiles}) and (_39_aa(x['name'])==x['proteinogenic'])
def _39_a_specificity(x):
    return _39_record(x,(),{'aa_subcluster':array(string),'epimerized':boolean,'evidence':array(_39_evidence),
        'publications':array(_39_publication),'substrates':array(_39_amino_substrate)})
def _39_nrp_module(x):
    return _39_record(x,(),{'a_substr_spec':_39_a_specificity,'active':boolean,
        'c_dom_subtype':enum('Dual','Starter','LCL','Unknown','DCL','Ester bond-forming','Heterocyclization'),
        'comments':string,'integrated_monomers':array(_39_named_structure),'modification_domains':array(string),
        'module_number':_39_module,'non_canonical':_39_noncanonical})
def _39_thioesterase(x):return _39_record(x,(),{'gene':_39_id,'thioesterase_type':enum('Unknown','Type II','Type I')})
def _39_nrp(x):
    return _39_record(x,(),{'cyclic':boolean,'lipid_moiety':string,
        'nrps_genes':array(lambda y:_39_record(y,(),{'gene_id':_39_id,'modules':array(_39_nrp_module)})),
        'release_type':array(string),'subclass':string,'thioesterases':array(_39_thioesterase)})
def _39_iterative(x):
    return _39_record(x,('subtype','cyclization_type'),{'cyclization_type':string,
        'evidence':enum('Sequence-based prediction','Structure-based inference','Activity assay'),'genes':array(_39_id,1),
        'nr_iterations':lambda y:integer(y) and y>=1,'subtype':enum('Partially reducing','Non-reducing','Highly reducing')})
def _39_pk_module(x):
    return _39_record(x,(),{'at_specificities':array(string),'comments':string,'domains':array(string),
        'evidence':enum('Sequence-based prediction','Structure-based inference','Feeding study','Activity assay'),
        'genes':array(_39_id,1),'kr_stereochem':enum('Unknown','Inactive','L-OH','D-OH'),'module_number':_39_module,
        'non_canonical':_39_noncanonical,'pks_mod_doms':array(string)})
def _39_synthase(x):
    return _39_record(x,('genes',),{'genes':array(_39_id,1),'iterative':_39_iterative,'modules':array(_39_pk_module),
        'pufa_modification_domains':array(string),'subclass':array(string),'thioesterases':array(_39_thioesterase),
        'trans_at':lambda y:_39_record(y,(),{'genes':array(string,1)})})
def _39_polyketide(x):
    return _39_record(x,(),{'cyclases':array(string),'cyclic':boolean,'ketide_length':lambda y:integer(y) and y>=0,
        'release_type':array(string),'starter_unit':string,'subclasses':array(string),'synthases':array(_39_synthase)})
def _39_precursor(x):
    return _39_record(x,('gene_id','core_sequence'),{'cleavage_recogn_site':array(string),'core_sequence':array(string),
        'crosslinks':array(lambda y:_39_record(y,('crosslink_type',),{'crosslink_type':string,'first_AA':integer,'second_AA':integer})),
        'follower_sequence':string,'gene_id':_39_id,'leader_sequence':string,'recognition_motif':string})
def _39_ripp(x):
    return _39_record(x,(),{'cyclic':boolean,'peptidases':array(string),'precursor_genes':array(_39_precursor,1),'subclass':string})
def _39_saccharide(x):
    return _39_record(x,(),{'glycosyltransferases':array(lambda y:_39_record(y,('gene_id','specificity','evidence'),{
        'gene_id':_39_id,'specificity':string,'evidence':array(enum('Sequence-based prediction','Structure-based inference','Knock-out construct','Activity assay'))})),
        'subclass':string,'sugar_subclusters':array(array(string,1))})
def _39_terpene(x):
    return _39_record(x,(),{'carbon_count_subclass':string,'prenyltransferases':array(string),'structural_subclass':string,
        'terpene_precursor':string,'terpene_synth_cycl':array(string)})
def _39_cluster(x):
    if not _39_record(x,('mibig_accession','biosyn_class','compounds','organism_name','ncbi_tax_id','minimal','status'),{
        'alkaloid':lambda y:_39_record(y,(),{'subclass':string}),
        'biosyn_class':array(enum('Alkaloid','Polyketide','RiPP','NRP','Saccharide','Terpene','Other'),1),
        'compounds':array(_39_compound,1),'genes':_39_genes,'loci':_39_loci,'mibig_accession':string,'minimal':boolean,
        'ncbi_tax_id':string,'nrp':_39_nrp,'organism_name':string,'other':lambda y:_39_record(y,(),{'subclass':string}),
        'polyketide':_39_polyketide,'publications':array(_39_publication),'retirement_reasons':array(string),'ripp':_39_ripp,
        'saccharide':_39_saccharide,'see_also':array(pattern(r'^BGC[0-9]{7,7}$')),'status':enum('pending','active','retired'),'terpene':_39_terpene}):return False
    if x['status']=='active' and ('publications'not in x or not x['publications']):return False
    if x['status']=='retired':return 'retirement_reasons'in x and bool(x['retirement_reasons'])
    return 'retirement_reasons'not in x

def check39_changelog(text):
    return parse_check(array(lambda x:_39_record(x,('comments','contributors','version'),{'comments':array(string),
        'contributors':array(string),'updated_at':array(string),'version':pattern(r'^(\d+(\.\d+)*|next)$')}),1),text)
def check39_cluster(text):return parse_check(_39_cluster,text)
