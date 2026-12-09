"""Conservative, frozen reference-fact rubrics; not an LLM semantic judge.

score(task, parsed_value) is independent of schema validation and generation.
Ambiguous paraphrases/extra facts require review rather than becoming false fails.
"""
from collections import Counter
from datetime import datetime, time
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

RUBRICS = Path(__file__).resolve().parents[1] / 'experiments/specs/targeted_semantic60/semantic_rubrics.json'
VERSION = 'reference-facts-v2'


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    default=lambda x: float(x) if isinstance(x, Decimal) else x).encode()).hexdigest()


def _pointer(path, key):
    return path + '/' + str(key).replace('~', '~0').replace('/', '~1')


def _prose(value):
    return ' '.join(unicodedata.normalize('NFC', value).split())


def _number(value):
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


@lru_cache(maxsize=1)
def _rubrics():
    raw = RUBRICS.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def score(task, value, *, ignored_paths=()):
    """Return semantic_pass/semantic_fail/unscored and field-level diagnostics.

    Schema validity MUST be checked separately. Missing, ambiguous, or unsupported
    evidence cannot silently become a semantic pass. No source/reference is sent
    to the generation model by this function.
    """
    manifest, checksum = _rubrics()
    rubric = manifest['tasks'].get(task.get('id'))
    base = dict(rubric_version=VERSION, rubric_manifest_sha256=checksum,
                scoring_scope='Frozen reference facts; unresolved prose requires manual review')
    if rubric is None:
        return dict(base, status='unscored', passed=None, issues=[dict(reason='missing_rubric')])
    for name in ('schema', 'input', 'reference'):
        if _digest(task.get(name)) != rubric[name + '_sha256']:
            return dict(base, status='unscored', passed=None,
                        issues=[dict(reason='rubric_task_mismatch', component=name)])
    fields = rubric['fields']
    arrays = rubric['arrays']
    ignored_paths = frozenset(ignored_paths)
    issues = []
    counts = Counter()

    def issue(path, reason, kind='fail', expected=None, actual=None):
        counts[kind] += 1
        issues.append(dict(path=path, reason=reason, disposition=kind,
                           expected=expected, actual=actual))

    def has_scored_content(expected, path):
        if path in ignored_paths:
            return False
        if isinstance(expected, dict) and expected:
            return any(has_scored_content(child, _pointer(path, key))
                       for key, child in expected.items())
        return True

    def compare(expected, actual, path=''):
        if path in ignored_paths:
            return
        rule = fields.get(path, {})
        mode = rule.get('mode')
        if mode == 'manual_review_always':
            issue(path, 'Source does not uniquely support upstream free-text reference', 'review', expected, actual)
            return
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                issue(path, 'object_required', expected=expected, actual=actual); return
            for key, child in expected.items():
                sub = _pointer(path, key)
                if key not in actual:
                    if ignored_paths and not has_scored_content(child, sub):
                        continue
                    if fields.get(sub, {}).get('optional_omission'):
                        counts['pass'] += 1
                    elif fields.get(sub, {}).get('omission_review'):
                        issue(sub, 'Source does not specify exact representation/name; omission needs review', 'review', child)
                    else:
                        issue(sub, 'missing_reference_fact', expected=child)
                else:
                    compare(child, actual[key], sub)
            for key in actual.keys() - expected.keys():
                sub = _pointer(path, key)
                if sub not in ignored_paths:
                    issue(sub, 'Extra content requires source review', 'review', actual=actual[key])
            return
        if isinstance(expected, list):
            if not isinstance(actual, list):
                issue(path, 'array_required', expected=expected, actual=actual); return
            if len(expected) != len(actual):
                issue(path, 'collection_cardinality', expected=len(expected), actual=len(actual)); return
            array_rule = arrays[path]
            if array_rule['mode'] == 'keyed_unordered':
                key = array_rule['key']
                if any(not isinstance(x, dict) or key not in x for x in actual):
                    issue(path, 'missing_collection_identity', expected=key); return
                observed = [json.dumps(x[key], sort_keys=True, default=str) for x in actual]
                wanted = [json.dumps(x[key], sort_keys=True, default=str) for x in expected]
                if Counter(observed) != Counter(wanted):
                    issue(path, 'collection_identities', expected=wanted, actual=observed); return
                lookup = dict(zip(observed, actual))
                actual = [lookup[k] for k in wanted]
            elif array_rule['mode'] == 'order_review':
                serialize = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'), default=str)
                if actual != expected and Counter(map(serialize, expected)) == Counter(map(serialize, actual)):
                    issue(path, 'Order changed; source-order requirement needs review', 'review', expected, actual); return
            elif array_rule['mode'] == 'unordered_exact':
                # Multisets preserve multiplicity. No fuzzy content matching.
                serialize = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'), default=str)
                if Counter(map(serialize, expected)) == Counter(map(serialize, actual)):
                    counts['pass'] += max(1, len(expected)); return
                issue(path, 'unordered_values_differ', expected=expected, actual=actual); return
            for i, (a, b) in enumerate(zip(expected, actual)):
                compare(a, b, _pointer(path, i))
            if not expected: counts['pass'] += 1
            return
        matched = False
        if mode == 'generated_id':
            matched = isinstance(actual, str) and re.fullmatch(rule['pattern'], actual) is not None
        elif mode == 'datetime':
            try:
                a = datetime.fromisoformat(actual.replace('Z', '+00:00'))
                b = datetime.fromisoformat(expected.replace('Z', '+00:00'))
                matched = a.tzinfo is not None and b.tzinfo is not None and a == b
            except (ValueError, AttributeError, TypeError): pass
        elif mode == 'local_time':
            try:
                a, b = time.fromisoformat(actual), time.fromisoformat(expected)
                matched = a.replace(tzinfo=None) == b.replace(tzinfo=None)
            except (ValueError, TypeError): pass
        elif mode == 'hex_case_insensitive':
            matched = isinstance(actual, str) and actual.lower() == expected.lower()
        elif mode == 'default_reference_review':
            if type(actual) is type(expected) and actual == expected:
                matched = True
            else:
                issue(path, 'Literal supplied only by schema default; alternative requires review', 'review', expected, actual)
                return
        elif mode == 'prose':
            if isinstance(actual, str) and _prose(actual) == _prose(expected):
                matched = True
            else:
                issue(path, 'Paraphrase or changed fact requires source review', 'review', expected, actual)
                return
        elif _number(expected):
            try: matched = _number(actual) and Fraction(str(actual)) == Fraction(str(expected))
            except (ValueError, OverflowError): pass
        else:
            matched = type(actual) is type(expected) and actual == expected
        if matched:
            counts['pass'] += 1
        else:
            issue(path, 'reference_fact_mismatch', expected=expected, actual=actual)

    compare(task['reference'], value)
    status = 'semantic_fail' if counts['fail'] else 'unscored' if counts['review'] else 'semantic_pass'
    return dict(base, status=status, passed=True if status == 'semantic_pass' else False if status == 'semantic_fail' else None,
                field_counts=dict(counts), issues=issues,
                exact_reference_match=value == task['reference'])


# Source-reviewed exceptions; numeric-series order remains significant.
KEYED_ARRAYS = {
    'M-eval-179': {'/harvest_units':'unit_code'},
    'M-eval-176': {'/race_leg_records':'pigeon_token'},
    'M-eval-446': {'/training_sessions':'session_date'},
    'T09': {'/cut_units':'unit_id'}, 'T20': {'/hives':'hive_tag'},
    'M-eval-219': {'/strata_records':'fossil_tag'},
    'M-eval-304': {'/sensors':'sensor_id'},
    'T19': {'/accession_batches':'batch_id'},
}
UNORDERED_ARRAYS = {
    'M-eval-042': ['/sample_frame_ids'], 'M-eval-052': ['/waypoint_markers'],
    'M-eval-219': ['/dating_methods'], 'M-eval-272': ['/complications'],
    'M-eval-286': ['/botanical_list'], 'M-eval-274': ['/materials'],
    'B-kb_47_Normalized': ['/policy/stages'],
}
PROSE_PATHS = {
    'M-eval-140': ['/structural_notes'],
    'M-eval-076': ['/hull_plating/coating_integrity'],
    'M-eval-086': ['/site_phytocoenosis/substrate_type','/spore_observations/microscopy/reaction_kOH'],
    'M-eval-364': ['/odor_profile'], 'M-eval-462': ['/required'],
    'T20': ['/notes_registry'], 'M-eval-219': ['/notes_ref'],
    'M-eval-262': ['/mitigation_actions/0','/mitigation_actions/1','/mitigation_actions/2'],
    'M-eval-304': ['/maintenance_events/0/notes'],
    'M-eval-269': ['/provenance_records/0','/provenance_records/1','/provenance_records/2'],
    'M-eval-324': ['/tasting_notes'],
}


def freeze():
    """Build the reviewable rubric manifest without reading generated outputs."""
    tasks = json.loads((RUBRICS.parent/'tasks.json').read_text())['tasks']
    result = dict(version=VERSION, policy='Conservative reference-fact agreement; not an official upstream semantic scorer',
                  limitations=['Paraphrases, extra source-supported fields and underdetermined prose require manual review.',
                               'Full-reference coverage requires source facts beyond schema-required fields; missing reference facts fail.',
                               'Source wording versus reference contradictions require review; no runtime model judge.',
                               'Numeric/explicit sequences use source order; unclassified pure reorderings require review; multiset and keyed exceptions are enumerated.'], tasks={})
    for task in tasks:
        fields = {}; arrays = {}; identity=task['id']
        def walk(value, path=''):
            if isinstance(value, dict):
                for k,v in value.items(): walk(v,_pointer(path,k))
            elif isinstance(value,list):
                mode='ordered' if (identity,path) in {('M-eval-267','/plating_micron_measurements'),('M-eval-324','/kombucha_pH_profile'),('T11','/dbh_distribution/classes'),('T17','/sample_events'),('B-kb_1095_Normalized','/admissionReviewVersions')} else 'order_review'
                if path in UNORDERED_ARRAYS.get(identity,[]):mode='unordered_exact'
                arrays[path]=dict(mode=mode, rationale='Source/reference sequence retained unless explicitly unordered membership or identified records')
                if path in KEYED_ARRAYS.get(identity,{}): arrays[path]=dict(mode='keyed_unordered',key=KEYED_ARRAYS[identity][path],rationale='Distinct source records identified by stable ID; ordering is not a factual requirement')
                for i,v in enumerate(value):walk(v,_pointer(path,i))
            else:
                mode='exact'
                if isinstance(value,str) and re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)',value):mode='datetime'
                if path in PROSE_PATHS.get(identity,[]) or '/annotations/description' in path:mode='prose'
                fields[path]=dict(mode=mode,expected=value,evidence='Unchanged upstream reference; source prompt retained in tasks.json')
        walk(task['reference'])
        if identity=='T12':
            fields['/log_entry_id'].update(mode='generated_id',pattern=r'AR-[A-Z0-9]{6}',evidence='Source explicitly requests a generated ID; upstream example is not mandatory')
            fields['/ft8_sequence/decoded_hash']['mode']='hex_case_insensitive'
        if identity in ('T01','B-generate_calendar_event_ede388c2'):
            fields['/event_time'].update(mode='local_time',evidence='Source specifies local clock time; timezone inference is not scored')
        if identity=='T15':
            fields['/finds/0/laboratory_notes'].update(mode='manual_review_always',optional_omission=True,evidence='Source requests a summary, but upstream reference adds abrasion, matrix and bagging details absent from source; do not accept reference equality as evidence')
        if identity=='B-o60293':
            for path in ('/control-center/confluent-license', '/control-center/keystore_secret'):
                fields[path].update(optional_omission=True, evidence='Source explicitly says no value supplied; optional omission and empty string both encode absence')
            fields['/control-center/virtual_network_plugin_labels']=dict(optional_omission=True,evidence='Source says no plugin labels defined; optional omission and empty list both encode absence')
            fields['/control-center/virtual_network_name'].update(mode='default_reference_review',optional_omission=True,evidence='dcos is only a schema default; source disables virtual networking and does not name a network')
            for path in ('/kafka/kerberos_jaas_secret','/kafka/kerberos_keytab_secret','/kafka/kerberos_krb5_secret'):
                fields[path].update(mode='default_reference_review',omission_review=True,evidence='Source says secrets are present/inactive but does not specify literal reference names; schema-default spelling accepted, omissions/alternatives require review')
        result['tasks'][identity]=dict(**{k+'_sha256':_digest(task[k]) for k in ('schema','input','reference')}, fields=fields,arrays=arrays)
    RUBRICS.write_text(json.dumps(result,indent=2)+'\n')
    print(f'Frozen {len(tasks)} task rubrics at {RUBRICS}')


if __name__=='__main__':
    freeze()
