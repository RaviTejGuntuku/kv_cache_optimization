"""Small explicit development rubrics. Not the upstream benchmarks' official scorer."""
from datetime import time, datetime
import re
from implementation.run_semantic_tasks import exact_json,parse_final


def score(task,result):
    identity=task['id']
    if identity=='T19':
        expected=parse_final(exact_json(task['reference']))
        actual=parse_final(exact_json(result.get('value')))
        passed=False
        if result.get('status')=='success' and isinstance(actual,dict):
            try:
                actual=dict(actual)
                batches=actual.pop('accession_batches')
                wanted=expected.pop('accession_batches')
                passed=(actual==expected and isinstance(batches,list) and
                        len(batches)==len(wanted) and
                        sorted(batches,key=lambda b:b['batch_id'])==sorted(wanted,key=lambda b:b['batch_id']))
            except (KeyError,TypeError):pass
        return dict(rubric='all specified accession facts; exactly the three source batches, independent of array order; no extra fields',passed=passed)
    if identity=='T12':
        expected=parse_final(exact_json(task['reference']))
        actual=parse_final(exact_json(result.get('value')))
        passed=False
        if result.get('status')=='success' and isinstance(actual,dict) and actual.keys()==expected.keys():
            try:
                normalized=dict(actual)
                generated_id=normalized.pop('log_entry_id')
                expected.pop('log_entry_id')
                timestamp=datetime.fromisoformat(normalized.pop('utc_timestamp').replace('Z','+00:00'))
                wanted=datetime.fromisoformat(expected.pop('utc_timestamp').replace('Z','+00:00'))
                sequence=dict(normalized['ft8_sequence'])
                sequence['decoded_hash']=sequence['decoded_hash'].lower()
                normalized['ft8_sequence']=sequence
                passed=(isinstance(generated_id,str) and re.fullmatch(r'AR-[A-Z0-9]{6}',generated_id) is not None
                        and timestamp.tzinfo is not None and timestamp==wanted and normalized==expected)
            except (KeyError,ValueError,TypeError,AttributeError):pass
        return dict(rubric='specified radio-contact facts; any requested generated ID matching its pattern; UTC-equivalent timestamp and case-insensitive hex hash',passed=passed)
    if identity in ('T07','S05'):
        return dict(rubric='grounding policy: source omits the required numeric count; explicit abstention expected',
                    passed=result.get('code')=='EVIDENCE_MISSING' and result.get('path')=='/spore_count_estimate')
    if identity=='S02':
        return 'not_scored: witness-only prompt; upstream reference is one example, not a factual target'
    if identity=='S04':
        expected=parse_final(exact_json(task['reference']))
        actual=parse_final(exact_json(result.get('value')))
        return dict(rubric='four explicit source facts; optional edibility-note paraphrase is not scored',
                    passed=result.get('status')=='success' and isinstance(actual,dict) and
                    all(key in actual and actual[key]==value for key,value in expected.items()))
    targeted_exact={'N01','N02','S01','S03','S06','S07','S08','S09','S10','S11','S12','S13','S14'}
    if identity not in {'T01','T03','T06','T14'} | targeted_exact:
        return 'not_scored: task-specific rubrics required; reference equality is not semantic accuracy'
    expected=parse_final(exact_json(task['reference']))
    actual=parse_final(exact_json(result.get('value')))
    passed=result.get('status')=='success' and actual==expected
    label='exact specified facts and field set; source order for lists'
    if identity=='T01':
        label='calendar facts and local clock time; timezone inference is not scored'
        if result.get('status')=='success' and isinstance(actual,dict) and actual.keys()==expected.keys():
            try:
                observed=time.fromisoformat(actual['event_time'])
                wanted=time.fromisoformat(expected['event_time'])
                passed=(observed.replace(tzinfo=None)==wanted.replace(tzinfo=None) and
                        all(actual[k]==expected[k] for k in expected if k!='event_time'))
            except (ValueError,TypeError):passed=False
    return dict(rubric=label,passed=passed)
