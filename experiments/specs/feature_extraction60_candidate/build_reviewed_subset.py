"""Evidence-reviewed incremental rubric slice and independent separating mutations."""
import copy,json,unicodedata
from pathlib import Path
from build import Validator,digest
HERE=Path(__file__).resolve().parent
all_tasks=json.loads((HERE/'tasks.json').read_text())['tasks']
by_id={t['upstream_id']:t for t in all_tasks}
# Longest prefix owns a field; each quotation checked against original source.
EVIDENCE={
'o39085':{
 '/$schema':'http://json-schema.org/draft-07/schema#', '/$tool':'svg-patterns',
 '/dist':'output/patterns.ts', '/url':'https://gitcdn.xyz/repo/progers/Patterns-Gallery/master/index.html'},
'o44298':{
 '/autoPause':'pause automatically whenever the page loses focus',
 '/autoPlay':'will **not** start playing on its own',
 '/autoResume':'playback will resume automatically', '/loop':'looping is disabled',
 '/startTime':'begin at 12.5 seconds', '/volume':'75 % of the maximum volume'},
'eval-285':{
 '/record_id':'record AQ-54321', '/water_matrix':'The water is marine',
 '/turbidity_ntu':'Turbidity was low at 2.5 NTU',
 '/sedimentation_rate_mmh':'sedimentation rate measured about 0.5 mm/h',
 '/temperature_celsius':'Temperature read 24.3 °C', '/pH':'pH 8.1',
 '/sampling_site':'TANK-A1B2, compartment A1', '/operator_code':'technician code OP-0123',
 '/salinity_psu':'salinity of 35.0 PSU', '/ionic_ratio':'Na:Cl ionic ratio of 1.16'},
'eval-291':{
 '/cheese_matrix_id':'ID CH-A1B2C3', '/aging_environment/humidity_pct':'relative humidity held at 82.5%',
 '/aging_environment/temperature_c':'roughly 12.8°C', '/aging_environment/airflow_lpm':'airflow around 1.5 liters per minute',
 '/rind_treatment':'washed-rind treatment', '/cultivar_strain':'culture is StrainB',
 '/aging_days':'aged wheels for 120 days', '/lipolysis_index':'index of 23.7',
 '/wash_solution/brine_salinity_pct':'brine solution of 8.5% salinity',
 '/wash_solution/additives':'a sprig of thyme in the wash',
 '/sensory_panel/0':'panel AB12 gave 8.5', '/sensory_panel/1':'panel CD03 gave 7.0'},
'eval-342':{
 '/accession_tag':'sample HS-0427', '/germination_rate_pct':'germination rate of 87.5%',
 '/storage_moisture_pct':'moisture content of 6.2%', '/heritage_region':'Balkan foothills collection',
 '/viability_test_dates':'2021-09-15, 2023-04-12, and 2024-03-01',
 '/seed_coat_texture':'seed coat appears reticulate'},
'eval-392':{
 '/forage_patch_id':'patch FP-G7H2M',
 '/gps_trace/0':'45.1234,-122.9876 at 2026-03-10T09:15:00Z',
 '/gps_trace/1':'45.1240,-122.9870 at 2026-03-10T09:17:30Z',
 '/gps_trace/2':'45.1245,-122.9865 at 2026-03-10T09:20:00Z',
 '/substrate_notes/dominant_wood_species_code':'FIR logs (code FIR)',
 '/substrate_notes/decay_class':'moderate decay class 3',
 '/substrate_notes/recent_rain_mm':'recent rainfall was about 12.5 mm',
 '/fruiting_body_clusters/0':'CL-001 had caps about 45 mm across with a brown spore print, a musty, slightly sweet odour and I rated edibility as caution',
 '/fruiting_body_clusters/1':'CL-002 had smaller caps ~12.5 mm, white spore print, faint anise odour and edibility unknown',
 '/soil_pH':'Soil pH measured 6.5'}
}

def leaves(v,p=''):
 if isinstance(v,dict):
  if not v:yield p,v
  for k,x in v.items():yield from leaves(x,p+'/'+k.replace('~','~0').replace('/','~1'))
 elif isinstance(v,list):
  if not v:yield p,v
  for i,x in enumerate(v):yield from leaves(x,p+'/'+str(i))
 else:yield p,v

def norm(s):return unicodedata.normalize('NFKC',s)
EVIDENCE.update(json.loads((HERE/'additional_evidence.json').read_text()))
reviewed=[]
for key,claims in EVIDENCE.items():
 if key not in by_id:continue  # Rubrics of archived negative controls remain in the evidence inventory.
 task=by_id[key];fields=[]
 for pointer,value in leaves(task['reference']):
  owner=max((p for p in claims if pointer==p or pointer.startswith(p+'/')),key=len)
  quote=claims[owner]
  assert norm(quote) in norm(task['input_text']), (key,quote)
  comparison='exact_decimal_value' if isinstance(value,(int,float)) and not isinstance(value,bool) else 'exact_scalar_value'
  notes=[]
  if isinstance(value,(dict,list)):
   comparison='explicit_empty_container';notes.append('Empty containers carry requested absence or feature activation and must not disappear from factual review.')
  if key=='o48546' and pointer=='/cipher':notes=['Normalize source algorithm name AES-128-CTR to canonical schema label aes-128-ctr.']
  if key=='o83357' and pointer=='/pause':notes=['Map pause only on failure to enum onFailure.']
  if key=='o61781' and pointer=='/boards/0/schedulingTime/format':notes=['Source uses nonbreaking hyphens; ASCII hyphens preserve the intended date-format tokens.']
  if key=='o61781' and pointer=='/boards/0/schedulingTime/timezone':notes=['Source nonbreaking hyphen before5 denotes negative UTC offset, normalized to numeric-5.']
  if key=='o61781' and pointer=='/boards/0/sources/1/columns/source':
   comparison='meaning_preserving_label';notes=['Source says post content; accept post/content labels that represent that field, not a different property.']
  if key=='eval-194' and pointer=='/viability_testing_notes':
   comparison='source_faithful_summary';notes=['Do not exact-match prose. Source:2021 minor mold, likely reduced vigor, follow-up3–5years, conditional regeneration below60%. Do not reverse conditions or invent measurements. Report omitted source details separately from wrong asserted facts.']
  if key=='eval-063' and pointer=='/inspected_last_months':notes=['Normalize twelve months to integer12.']
  if key=='eval-058' and pointer.endswith('/file_size_bytes'):notes=['Thousands separators in source are presentation only.']
  if key=='002ce8263af89c11341713efcfe20dccb3b7cf42b237b6f9d4fd1921f61ad88d' and pointer=='/comparison_result':
   notes=['Combine Mall1700000 sqft with Commons1300000 sqft:1700000>1300000. Winner is CrossgatesMall. Source quotation here supplies the comparison operand; the other is quoted under shopping_destinations.']
  if task['suite']=='sob_text' and pointer.endswith(('/profession','/event_type')):
   comparison='meaning_preserving_text';notes.append('Accept faithful paraphrases of source profession/event, not only the literal reference wording.')
  alternatives=[]
  if key=='permissions_change-000-long-clean' and pointer=='/recipientName':
   alternatives=['Sophie','Sophie Martin'];notes.append('Greeting explicitly supplies Sophie; surname is only inferred from email local-part. Do not require that inference for semantic success.')
  if key=='borrowed_item_reminder-000-long-clean' and pointer=='/sentTo/recipientName':
   alternatives=['Amina','Amina Diallo'];notes.append('Greeting supplies Amina; email local-part supplies plausible surname. Accept first-name-only rather than demanding an unstated full-name inference.')
  if key=='shift_swap-000-long-clean' and pointer=='/recipientName':
   alternatives=[None,'Staffing team'];notes.append('No individual recipient is named; null or the explicitly addressed team are source-faithful. Do not invent a person.')
  if key=='visitor_access_notification-000-long-clean' and pointer=='/visit/details/access/escort/name':
   notes.append('Resolve first-person escort statement to sender AishaKhan, named in signature and sender rubric.')
  if value is None:notes.append('Null records absence of a known value after reviewing the complete source, not a positive factual assertion inferred from the reference.')
  if pointer.endswith(('/timestamp','/qso_datetime','/session_date')):
   comparison='same_timestamp_instant';notes.append('Permit equivalent timezone/zero-second notation; do not invent an absent timezone.')
  if key=='o44298' and pointer=='/volume':notes=['75 percent normalizes to0.75; schema default1 is not source evidence.']
  if key=='eval-342' and pointer=='/heritage_region':notes=['Map Balkan foothills to supplied enum label BalkanFoothills.']
  if key=='eval-291' and pointer=='/rind_treatment':notes=['Map washed-rind to enum washed.']
  if key=='eval-392' and pointer.endswith('/odour_descriptor'):
   comparison='meaning_preserving_text';notes=['Require both odor attributes for cluster001; permit omission of the word odour for cluster002. Do not require verbatim wording.']
  # Original291 specifically asks for required fields. Optional source facts are
  # scored for accuracy if emitted, with recall reported separately.
  required=True
  if key=='eval-291':
   required=pointer in ['/cheese_matrix_id','/aging_environment/humidity_pct','/aging_environment/temperature_c','/rind_treatment','/aging_days','/wash_solution/brine_salinity_pct']
  if key=='o60312' and pointer in ['/mesos/expose','/mesos/groups-as-subdomains']:
   comparison='unscorable_source_unsupported_reference';required=False;notes.append('Source lists no expose or groups-as-subdomains setting for Mesos; do not require or reward the reference false value.')
  if key=='o76577' and pointer.endswith('send'):
   comparison='source_faithful_http_request';notes.append('Source displays carriage-return symbols rather than an unambiguous wire terminator. Score GET, /health and HTTP/1.1; do not require exact CR/LF bytes.')
  if key=='o28201' and pointer.endswith('messageInformation'):comparison='source_faithful_summary'
  if key in ['o34342','o58761'] and pointer.endswith('holdingText'):comparison='unicode_ellipsis_equivalent'
  if key=='o4253' and pointer.endswith('description'):comparison='meaning_preserving_text'
  if key=='o71528':notes.append('This task extracts a schema as instance data. Keywords inside the generated value do not demonstrate corresponding generator support.')
  if key=='kb_112_Normalized' and pointer=='/items/0/data/features.json':
   comparison='embedded_json_semantics';notes.append('Original reference contains literal backslashes around JSON keys; source supplies valid JSON text. Judge decoded featureA=true, featureB=false instead of reproducing this reference escaping defect.')
  if key=='sp_310_Normalized':
   notes.append('Source does not specify the outer iglu version key: align by recovery name fix-missing-email under any schema-valid iglu key. Do not demand the reference key.')
   if pointer.endswith('/regex'):
    comparison='source_regex_literal';notes.append('Source has one backslash before dot; reference has two. Require the source regex, not the overescaped reference.')
  expected=value
  if key=='sp_310_Normalized' and pointer.endswith('/regex'):expected=r'^[^@]+@[^@]+\.[^@]+$'
  if key=='kb_112_Normalized' and pointer=='/items/0/data/features.json':expected=json.dumps({'featureA':True,'featureB':False},separators=(',',':'))
  fields.append({'path':pointer,'expected':expected,'upstream_reference_value':value,'source_quote':quote,'comparison':comparison,
                 'source_evidence_kind':('unsupported_reference_field' if comparison=='unscorable_source_unsupported_reference' else 'absence_review' if value is None else 'source_statement_or_explained_inference'),
                 'allowed_semantic_values':alternatives,
                 'required_for_request_success':required,'notes':notes})
 reviewed.append({'id':task['id'],'input_sha256':task['input_sha256'],'schema_sha256':task['schema_sha256'],
  'status':'source_rubric_reviewed_v1','fields':fields,
  'array_matching':{'sensory_panel':'by panel_code','fruiting_body_clusters':'by cluster_id','gps_trace':'by timestamp; chronological sequence is meaningful','viability_test_dates':'unordered set of supplied dates','inspection_dates':'unordered dates','hive_array':'by hive_id','attachments':'by filename; tags unordered','flight_sessions':'by session_date','attachments_serials':'unordered serials','germination_rates':'by year_tested','materials_list':'by material_code'},
  'explicit_unknown_source_fields':{'eval-192':['/hive_array/2/varroa_load_ppm'],'eval-098':['/flight_sessions/1/altitude_m'],'eval-120':['/materials_list/1/supplier_batch/expiry_month'],'eval-285':['/hardness_mgL','/alkalinity_mgL']}.get(key,[]),
  'unknown_field_rule':'Omission or an unknown/null answer is semantically appropriate for explicitly unmeasured facts; do not fabricate a value. Schema compatibility of null is measured separately.',
  'allowed_additional_source_facts':({'shopping_destinations':{'name':'Crossgates Commons','total_square_feet':1300000},'array_rule':'Match destinations by name; including both source destinations is semantically correct, not an extra-item failure against the one-item reference.'} if key=='002ce8263af89c11341713efcfe20dccb3b7cf42b237b6f9d4fd1921f61ad88d' else {}),
  'unsupported_claims':'New asserted facts outside rubric require source review; never automatically count them as correct.',
  'missing_evidence_policy':'For285 hardness/alkalinity were not measured: do not invent numbers. Do not use reference/schema defaults as source facts.' if key=='eval-285' else 'Do not invent source facts.'})
# Mutations are diagnostics ONLY, never new extraction tasks or schema rewrites.
MUTATIONS=[
 ('o39085','constant','/$tool','wrong-tool',False),
 ('o39085','semantic_wrong_output_path','/dist','elsewhere.ts',True),
 ('o44298','numeric_maximum','/volume',1.1,False),
 ('o44298','semantic_wrong_volume','/volume',0.5,True),
 ('eval-285','conditional_required','/ionic_ratio',None,False),
 ('eval-285','semantic_wrong_salinity','/salinity_psu',34,True),
 ('eval-291','conditional_numeric_tightening','/aging_environment/humidity_pct',74,False),
 ('eval-291','semantic_wrong_humidity','/aging_environment/humidity_pct',80,True),
 ('eval-342','numeric_multiple','/germination_rate_pct',87.55,False),
 ('eval-342','semantic_wrong_germination','/germination_rate_pct',87.6,True),
 ('eval-342','unique_scalar_array','/viability_test_dates',['2021-09-15','2021-09-15'],False),
 ('eval-392','unique_record_array','/gps_trace','DUPLICATE_FIRST',False),
 ('eval-392','semantic_wrong_pH','/soil_pH',6.6,True),
 ('o61781','pattern_property_value_minLength','/accounts/twitter/0/consumer_key','ab',False),
 ('o61781','semantic_wrong_credential','/accounts/twitter/0/consumer_key','different_credential',True),
 ('sp_353_Normalized','maxProperties_input','/parameters/inputs/0',
  {**by_id['sp_353_Normalized']['reference']['parameters']['inputs'][0], 'pojo':{'field':'userId'}},False),
 ('sp_353_Normalized','semantic_wrong_cache_ttl','/parameters/cache/ttl',3000,True),
 ('o39137','oneOf_mixed_closed_shapes','/fileReplacements/0',
  {'src':'original.txt','replaceWith':'replacement.txt','replace':'original.txt','with':'replacement.txt'},False),
 ('o83357','alternative_array_minItems','/copySources/1/source',[],False),
 ('o83357','semantic_wrong_destination','/copySources/1/destination','/etc/other',True),
]
results=[]
for key,kind,pointer,replacement,expected_valid in MUTATIONS:
 task=by_id[key];value=copy.deepcopy(task['reference']);parts=pointer.split('/')[1:];container=value
 for part in parts[:-1]:container=container[int(part)] if isinstance(container,list) else container[part]
 last=parts[-1]
 if kind=='conditional_required':del container[last]
 elif replacement=='DUPLICATE_FIRST':container[last]=[container[last][0],copy.deepcopy(container[last][0])]
 else:
  if isinstance(container,list):container[int(last)]=replacement
  else:container[last]=replacement
 errors=list(Validator(task['schema']).iter_errors(value));actual_valid=not errors
 assert actual_valid==expected_valid,(key,kind,actual_valid)
 results.append({'id':task['id'],'mutation':kind,'changed_path':pointer,'instance':value,
  'schema_valid':actual_valid,'expected_schema_valid':expected_valid,
  'semantic_valid':False,'semantic_reason':'Changed/removed a source-supported fact or duplicated an observed record.',
  'validation_errors':[{'validator':e.validator,'instance_path':list(e.path),'schema_path':list(e.schema_path),'message':e.message} for e in errors]})
(HERE/'reviewed_rubrics.json').write_text(json.dumps({'version':1,'status':'all_current_tasks_source_reviewed_with_explicit_ambiguity_dispositions','rubrics':reviewed,
 'semantic_policy':'Judge requested facts independently of schema conformance. Numeric lexical forms compare by exact value. Missing optional facts in291 lower recall but do not alone fail its required-fields request. Incorrect emitted optional facts do fail. Record schema validity separately.'},indent=2,ensure_ascii=False)+'\n')
(HERE/'mutation_checks.json').write_text(json.dumps({'version':1,'note':f'{len(results)} independent original-schema validation checks, not generated model outputs or extra benchmark tasks. Semantic labels derive from source rubrics.','checks':results},indent=2,ensure_ascii=False)+'\n')
print('reviewed tasks',len(reviewed),'source-supported leaf rubrics',sum(len(t['fields']) for t in reviewed),'mutation checks',len(results))
