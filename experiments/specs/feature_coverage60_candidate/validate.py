"""Validate selected source identity, coverage diagnostics, and positive readiness."""
import hashlib,json
from pathlib import Path
from experiments.specs.feature_extraction60_candidate.build import Validator,digest,parse
HERE=Path(__file__).resolve().parent
m=json.loads((HERE/'tasks.json').read_text());tasks=m['tasks']
assert len(tasks)==len({t['id'] for t in tasks})==len({t['schema_sha256'] for t in tasks})==60
runtime={r['id']:r for r in json.loads((HERE/'runtime_preflight.json').read_text())['results']}
assert set(runtime)=={t['id']for t in tasks}
for t in tasks:
 r=t['upstream_record'];assert json.loads(t['original_record_line'])==r
 assert t['schema']==parse(r['schema'])
 assert t['reference']==parse(r.get('reference_json',r.get('reference_output')))
 assert t['input_text']==r.get('description',r.get('prompt'))
 assert t['input']['prompt_or_description']==t['input_text']
 assert digest(t['schema'])==t['schema_sha256']
 assert hashlib.sha256(t['input_text'].encode()).hexdigest()==t['input_sha256']
 assert digest(r)==t['upstream_record_sha256']
 assert Validator(t['schema']).is_valid(t['reference'])
 assert t['compiler']['status']=='compiled'
 assert runtime[t['id']]['preparation']=='prepared'
 assert runtime[t['id']]['semantic_start'] in {'need_input','success'}
 assert runtime[t['id']]['stream_start']=='need_stream_input'
 if t['contrast']=='xgrammar_rejection':assert t['xgrammar']['status']=='rejected' and t['xgrammar']['error']
 elif t['contrast']=='xgrammar_admits_invalid':
  assert t['xgrammar']['status']=='accepted'
  assert t['enforcement_probe']['admitted_invalid']
  for probe in t['enforcement_probe']['admitted_invalid']:
   assert not Validator(t['schema']).is_valid(probe['instance'])
   assert json.loads(probe['xgrammar_admission']['wire'])==probe['instance']
   assert hashlib.sha256(probe['xgrammar_admission']['wire'].encode()).hexdigest()==probe['xgrammar_admission']['sha256']
  assert runtime[t['id']]['invalid_runtime']['accepted_value'] is False
 else:assert t['contrast']=='shared_coverage_control'
assert sum(r['reference_runtime']['accepted_value'] for r in runtime.values())==59
alternate=json.loads((HERE/'large_identifier_diagnostic.json').read_text())
assert alternate['independently_valid'] and alternate['result']['accepted_value']
assert not any(t['upstream_id']=='eval-287' for t in tasks)
assert m['summary']['contrasts']==dict(xgrammar_rejection=2,xgrammar_admits_invalid=28,shared_coverage_control=30)
print('PASS:60 distinct unchanged upstreamschemas/tasks;60 preparations;59 exactreferences+1 explicit stringIDequivalence;2 trueXGrejections;28 admitted-invaliddiagnostics; no model measurements claimed.')
