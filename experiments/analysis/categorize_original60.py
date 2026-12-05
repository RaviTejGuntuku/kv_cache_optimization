"""Observed output failures, kept separate from causal hypotheses and raw scores."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

RUN = Path('experiments/results/20261201T201857Z__prompt_comparison_tacc_full')
VIEW = Path('experiments/results/20261201_best_prompt_review')


def classify(row, dismissals=()):
    categories=[];findings=[]
    status=row['status']
    outcome={'valid_completion':'Schema-valid completion','compiler_rejection':'Unsupported schema',
             'schema_invalid':'Schema violation','invalid_json':'Invalid JSON / framing',
             'generation_deadline':'Incomplete at time deadline'}.get(status,'Execution error')
    if status=='invalid_json' and 'duplicate key' in str(row.get('error','')):
        outcome='Duplicate JSON keys'
    if status!='valid_completion': categories.append(outcome)
    for issue in row.get('semantic_score',{}).get('issues',[]):
        path=issue.get('path','');reason=issue.get('reason','')
        dismissed=any(r['path']==path and r['reason']==reason and r['decision']=='dismiss' for r in dismissals)
        if dismissed:label='Accepted semantic equivalent'
        elif issue.get('disposition')=='review':label='Ambiguous reference / needs source review'
        elif reason=='missing_reference_fact':
            expected=issue.get('expected')
            label='Omitted reference fact'
            if expected=={} or expected==[] or expected=='':label='Omitted explicit empty value'
            elif expected is False:label='Omitted explicit false value'
        elif reason=='reference_fact_mismatch':label='Wrong reference value'
        elif reason=='collection_cardinality':label='Collection size mismatch'
        elif reason in ('collection_identities','unordered_values_differ'):label='Collection membership mismatch'
        else:label='Other semantic mismatch'
        if row.get('id')=='B-kb_159_Normalized' and path.startswith('/metadata/annotations/'):
            label='Potential scorer overconstraint: unspecified annotation key'
        explanation=None
        if row.get('id')=='B-kb_1028_Normalized' and path=='/metadata/managedFields/0/fieldsV1':
            label='Omitted explicitly stated empty field set'
            explanation='The source explicitly says an empty fields set. fieldsV1 is optional in the schema; omission is schema-valid but loses this stated fact. User confirmed this finding.'
        findings.append(dict(path=path,category=label,explanation=explanation,
                             original_reason=reason,original_disposition=issue.get('disposition'),dismissed=dismissed))
        if not dismissed:categories.append(label)
    if not categories:
        categories=['Automatic semantic pass' if row.get('semantic_score',{}).get('passed') is True else 'Semantics unassessed']
    return dict(outcome=outcome,categories=sorted(set(categories)),findings=findings,
        scope='Observed symptoms / scorer findings; not proven prompting or mask causes. Categories overlap. Automatic and user verdicts remain separate.')


def build():
    review=Path('docs/optimization/source_issue_reviews.json')
    reviews=json.loads(review.read_text()) if review.exists() else []
    records={};summary=defaultdict(Counter)
    for file in sorted((RUN/'raw/evaluations').glob('*/result.json')):
        raw=file.read_bytes();row=json.loads(raw);sha=hashlib.sha256(raw).hexdigest()
        result=classify(row,[r for r in reviews if r['raw_result_sha256']==sha])
        records[sha]=dict(task=row['id'],system=row['system'],raw_result_sha256=sha,**result)
        summary[row['system']].update(result['categories'])
    output=dict(records=records,summary={k:dict(v) for k,v in summary.items()},
                note='Counts are numbers of outputs with each category, not mutually exclusive totals. No score changes.')
    destination=RUN/'analysis/output_categories.json';destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(output,indent=2)+'\n')
    report=json.loads((VIEW/'report.json').read_text())
    for cohort in report['cohorts']:
        if cohort['id']!='deterministic60':continue
        for row in cohort['rows']:
            file=VIEW/row['file'];task=json.loads(file.read_text())
            for method,card in zip(row['methods'],task['cards']):
                card['classification']=records[card['raw_result_sha256']]
                method['categories']=card['classification']['categories']
            file.write_text(json.dumps(task,ensure_ascii=False))
    (VIEW/'report.json').write_text(json.dumps(report,ensure_ascii=False))
    print(json.dumps(output['summary'],indent=2))


if __name__=='__main__':build()
