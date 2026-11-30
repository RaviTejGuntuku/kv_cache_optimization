"""Source-grounded semantic scoring for frozen feature60, independent of schema validity.

No model judge, repaired output, schema-validation gate, or system-specific rule.
Unrecognized paraphrases/additional facts remain unscored instead of false passes.
"""
from collections import Counter
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from implementation import targeted_semantic_scoring as historical

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'experiments/specs/feature_coverage60_candidate/tasks.json'
VERSION = 'feature60-source-facts-v1'
MISSING = object()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), default=lambda x: float(x) if isinstance(x, Decimal) else x).encode()).hexdigest()


@lru_cache(maxsize=1)
def catalog():
    raw = MANIFEST.read_bytes()
    tasks = json.loads(raw)['tasks']
    return {t['id']: t for t in tasks}, hashlib.sha256(raw).hexdigest()


def pointer(path, key):
    return path + '/' + str(key).replace('~', '~0').replace('/', '~1')


def leaves(value, path=''):
    if isinstance(value, dict) and value:
        for key, child in value.items():yield from leaves(child, pointer(path, key))
    elif isinstance(value, list) and value:
        for i, child in enumerate(value):yield from leaves(child, pointer(path, i))
    else:yield path, value


def number(value):
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def equal(a, b):
    if number(a) and number(b):
        try:return Fraction(str(a)) == Fraction(str(b))
        except (ValueError, OverflowError):return False
    return type(a) is type(b) and a == b


def fact_key(value):
    """Type-safe semantic identity, preserving exact numeric value."""
    if number(value):
        try:return ('number', Fraction(str(value)))
        except (ValueError, OverflowError):return ('nonfinite',str(value))
    if isinstance(value,dict):return ('object',tuple(sorted((k,fact_key(v)) for k,v in value.items())))
    if isinstance(value,list):return ('array',tuple(fact_key(v) for v in value))
    return (type(value).__name__,value)


def text(value):
    return ' '.join(unicodedata.normalize('NFC', value).split())


def instant(a, b):
    if number(a):return equal(a, b)  # Source Unix timestamp, not ISO8601.
    try:
        left, right = (datetime.fromisoformat(x.replace('Z', '+00:00')) for x in (a,b))
        return left.tzinfo is not None and right.tzinfo is not None and left == right
    except (TypeError, ValueError, AttributeError):return False


def rules_for(task):
    """Translate already-reviewed specifications; no schema-driven factual rules."""
    review = task.get('source_reviewed_rubric')
    if review:
        if review['schema_sha256'] != digest(task['schema']) or review['input_sha256'] != hashlib.sha256(task['input_text'].encode()).hexdigest():
            raise ValueError('REVIEW_IDENTITY_MISMATCH')
        rules = {f['path']: dict(f) for f in review['fields']}
        if set(rules) != {p for p, _ in leaves(task['reference'])}:
            raise ValueError('INCOMPLETE_SOURCE_REVIEW')
        for p,v in leaves(task['reference']):
            if not equal(rules[p]['upstream_reference_value'],v):raise ValueError('REVIEW_REFERENCE_MISMATCH')
        return rules, set(review['explicit_unknown_source_fields'])
    addition = task.get('source_review_addition')
    if not addition or addition['id'] != task['id']:raise ValueError('MISSING_SOURCE_REVIEW')
    rules = {}
    for p,v in leaves(task['reference']):
        mode = 'exact_decimal_value' if number(v) else 'exact_scalar_value'
        if isinstance(v,str) and re.fullmatch(r'\d{4}-\d\d-\d\dT.*(?:Z|[+-]\d\d:\d\d)',v):mode='same_timestamp_instant'
        rules[p] = dict(expected=v,comparison=mode,required_for_request_success=True)
    if task['id']=='benchson_test-sp_18_Normalized':
        for p in rules:
            if p.endswith('/bio') or p=='/bio':rules[p]['comparison']='meaning_preserving_text'
        rules['/twitter/id']['comparison']='decimal_identifier'
    if task['id']=='benchson_train-sp_332_Normalized':rules['/payload']['comparison']='embedded_json_value'
    return rules, set()


def array_rule(task, path):
    name = path.rsplit('/',1)[-1]
    if task['id']=='mdonigian-eval-402':
        if name=='machine_operational_windows':return 'keyed', ('start_date','end_date')
        if name in {'allowed_machines','adjacent_parcel_codes'}:return 'set', None
    if task['id']=='mdonigian-eval-386' and name=='pH_measurements':return 'ordered', None
    if task['id']=='benchson_test-sp_18_Normalized':
        if path=='/gravatar/avatars':return 'keyed', ('type',)
        if path=='/gravatar/urls':return 'keyed', ('title',)
    reviewed=task.get('source_reviewed_rubric',{}).get('array_matching',{})
    rule=reviewed.get(name,'')
    if rule.startswith('by ') and '; chronological' not in rule:return 'keyed', (rule.split()[1].rstrip(';'),)
    if rule.startswith('unordered') or (name=='tags' and '/attachments/' in path):return 'set', None
    if name=='gps_trace' and 'chronological' in rule:return 'ordered', None
    return 'order_review', None


def score(task, value):
    frozen, checksum = catalog()
    expected_task = frozen.get(task.get('id'))
    base=dict(rubric_version=VERSION,rubric_manifest_sha256=checksum,
        scoring_scope='Source-reviewed facts; semantic scoring independent of schema validation')
    def unscored(reason, **detail):
        return dict(base,status='unscored',passed=None,issues=[dict(reason=reason,**detail)])
    if expected_task is None:return unscored('missing_rubric')
    for component in ('schema','input','reference'):
        if digest(task.get(component)) != digest(expected_task[component]):
            return unscored('rubric_task_mismatch',component=component)
    if 'input_text' in task and task['input_text'] != expected_task['input_text']:
        return unscored('rubric_task_mismatch',component='input_text')
    task=expected_task  # Caller cannot replace trusted rubric/alias metadata.
    if task.get('historical_task_id'):
        result=historical.score(dict(task,id=task['historical_task_id']),value)
        return dict(result,candidate_rubric_version=VERSION,candidate_manifest_sha256=checksum,
                    historical_rubric_id=task['historical_task_id'])
    try:rules,unknown=rules_for(task)
    except ValueError as error:return unscored(str(error))
    counts=Counter();issues=[];identity=task['id']
    def issue(path,reason,kind='fail',expected=None,actual=None):
        counts[kind]+=1
        issues.append(dict(path=path,reason=reason,disposition=kind,expected=expected,actual=actual))
    def required(path):
        return any(rule.get('required_for_request_success',True) for p,rule in rules.items()
                   if p==path or p.startswith(path+'/'))
    def scalar(expected,actual,path):
        rule=rules[path];mode=rule['comparison'];matched=False;expected=rule['expected']
        if mode=='source_regex_literal':expected=r'^[^@]+@[^@]+\.[^@]+$'
        if mode=='decimal_identifier':
            matched=(isinstance(actual,str) and actual==str(expected)) or equal(expected,actual)
        elif mode=='same_timestamp_instant':matched=instant(expected,actual)
        elif mode=='embedded_json_value':
            try:
                parsed=json.loads(actual,parse_float=Decimal)
                original=json.loads(expected,parse_float=Decimal)
                matched=fact_key(parsed)==fact_key(original)
            except (ValueError,TypeError):pass
        elif mode=='source_faithful_http_request':
            matched=isinstance(actual,str) and re.fullmatch(r'GET /health HTTP/1\.1[\r\n␍␊]*',actual) is not None
            if not matched and isinstance(actual,str) and actual.startswith('GET /health HTTP/1.1'):
                issue(path,'Unspecified HTTP framing or headers require review','review',expected,actual);return
        elif mode=='meaning_preserving_label':matched=isinstance(actual,str) and actual in {'post','content','post content'}
        elif mode=='meaning_preserving_text':
            normalized=text(actual) if isinstance(actual,str) else None
            wanted=text(expected)
            if identity=='benchson_test-sp_18_Normalized' and path=='/aboutme/bio' and normalized:
                normalized=normalized.replace('‑','-')
            if identity=='mdonigian-eval-392':
                alternatives={'musty, slightly sweet':{'musty, slightly sweet','musty, slightly sweet odour','musty, slightly sweet odor'},
                              'faint anise odour':{'faint anise odour','faint anise odor','faint anise'}}
                matched=normalized in alternatives.get(wanted,{wanted})
            else:matched=normalized==wanted
            if not matched:
                issue(path,'Paraphrase or changed fact requires source review','review',expected,actual);return
        elif mode in {'exact_scalar_value','exact_decimal_value','source_regex_literal','explicit_empty_container'}:
            if (identity,path) in {('benchson_test-sp_18_Normalized','/linkedin/handle'),
                                  ('benchson_train-o61781','/boards/0/schedulingTime/format')} and isinstance(actual,str):
                actual=actual.replace('‑','-')
            matched=equal(expected,actual)
        else:
            issue(path,'Unsupported reviewed comparison: '+mode,'review',expected,actual);return
        if not matched and any(equal(a,actual) for a in rule.get('allowed_semantic_values',[])):matched=True
        if matched:counts['pass']+=1
        else:issue(path,'source_fact_mismatch',expected=expected,actual=actual)

    def compare(expected,actual,path=''):
        if path in rules and (not isinstance(expected,(dict,list)) or not expected):
            scalar(expected,actual,path);return
        if isinstance(expected,dict):
            if not isinstance(actual,dict):issue(path,'object_required',expected=expected,actual=actual);return
            for key,child in expected.items():
                sub=pointer(path,key)
                if key in actual:compare(child,actual[key],sub)
                elif required(sub):issue(sub,'missing_source_fact',expected=child)
                else:counts['optional_omission']+=1
            for key in actual.keys()-expected.keys():
                sub=pointer(path,key)
                if sub in unknown:
                    if actual[key] is None or actual[key]=='unknown':counts['pass']+=1
                    else:issue(sub,'Fact explicitly unknown in source',actual=actual[key])
                else:issue(sub,'Additional content requires source review','review',actual=actual[key])
            return
        if isinstance(expected,list):
            if not isinstance(actual,list):issue(path,'array_required',expected=expected,actual=actual);return
            mode,keys=array_rule(task,path)
            if mode=='set':
                if {fact_key(v) for v in expected}=={fact_key(v) for v in actual}:counts['pass']+=max(1,len(expected))
                else:issue(path,'source_membership_mismatch',expected=expected,actual=actual)
                return
            if len(expected)!=len(actual):issue(path,'source_collection_cardinality',expected=len(expected),actual=len(actual));return
            if mode=='keyed':
                def key(row):return tuple(fact_key(row[k]) for k in keys)
                try:
                    wanted=[key(v) for v in expected];observed=[key(v) for v in actual]
                except (TypeError,KeyError):issue(path,'missing_source_record_identity',expected=keys);return
                if len(set(observed))!=len(observed) or Counter(wanted)!=Counter(observed):
                    issue(path,'source_record_identity_mismatch',expected=wanted,actual=observed);return
                lookup=dict(zip(observed,actual));actual=[lookup[k] for k in wanted]
            elif mode=='order_review' and fact_key(expected)!=fact_key(actual) and Counter(map(fact_key,expected))==Counter(map(fact_key,actual)):
                issue(path,'Order changed; source ordering needs review','review',expected,actual);return
            for i,(a,b) in enumerate(zip(expected,actual)):compare(a,b,pointer(path,i))
            return
        issue(path,'Missing leaf rubric','review',expected,actual)

    reference=task['reference']
    strict_reference_match=fact_key(value)==fact_key(reference)
    # Recovery schema's version key is not specified in source. Align the sole
    # recovery group by its named flow; schema checking remains a separate metric.
    if identity=='benchson_train-sp_310_Normalized' and isinstance(value,dict):
        wanted_key=next(iter(reference))
        if len(value)==1:
            actual_key=next(iter(value))
            records=value[actual_key]
            if actual_key.startswith('iglu:') and isinstance(records,list) and any(isinstance(v,dict) and v.get('name')=='fix-missing-email' for v in records):
                value={wanted_key:records}
    compare(reference,value)
    status='semantic_fail' if counts['fail'] else 'unscored' if counts['review'] else 'semantic_pass'
    return dict(base,status=status,passed=True if status=='semantic_pass' else False if status=='semantic_fail' else None,
                field_counts=dict(counts),issues=issues,exact_reference_match=strict_reference_match)
