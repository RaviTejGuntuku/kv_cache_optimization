"""Analyst adjudication overlay; never changes frozen scores or model inputs."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/'results/schemamason-20261208/analysis'
# These are reviewed benchmark findings, not rules used by generation or scoring.
FINDINGS = {
 'B-kb_859_Normalized': ('fail', 'The source gives resourceVersion 123456 and a self-link for the LIST, not the individual bindings. It does not specify the service-account subject API version. Added per-object versions/URLs or differently placed annotations are unsupported.', 'Its metadata indicates a resource version of **123456**'),
 'B-kb_95_Normalized': ('fail', 'The aggregation selector identifies OTHER roles to aggregate; it does not assert that this role itself carries that label.', 'selects any ClusterRole that carries the label'),
 'B-kb_97_Normalized': ('fail', 'The source assigns resourceVersion 12345 and the self-link to the list. Copying or inventing these as member metadata is not source-supported.', 'the list metadata reports a resource version'),
 'B-sp_266_Normalized': ('fail', 'The self object was copied from schema metadata into the instance. It is not a supplied session fact and additionalProperties:false also rejects it.', 'The session data will be persisted using **LOCAL_STORAGE**'),
 'M-eval-086': ('pass', 'Strong yellow reaction, with or without the stated 3% KOH concentration, preserves the reference fact. The longer wording is directly supported.', 'a strong yellow reaction under 3% KOH'),
 'M-eval-088': ('pass', 'Rack 4 is explicitly stated. This nested object permits additional properties and the instruction does not prohibit this source-supported rack identifier.', 'shelved in rack 4'),
 'M-eval-269': ('pass', 'The articles the/a do not change the identity or content of the three provenance documents.', 'the 1972 original sales invoice from Hamilton & Co.'),
 'M-eval-274': ('pass', 'False is directly supported: no floating coating was used. It is a declared optional property; its absence from the reference is not a model error.', 'No floating coating was used'),
 'M-eval-283': ('pass', 'Zero grams faithfully represents the explicit absence of additional weighting wire. The optional declared field allows zero.', 'no additional internal weighting wire was used'),
 'M-eval-293': ('fail', 'No reporting authority is supplied. Selecting coastguard from a schema enum invents a fact.', 'Inspectors explicitly recorded the inspection category as drydock.'),
 'M-eval-304': ('fail', 'No offset recorded does not mean a measured offset of zero; null also violates the numeric field schema. No ammonia measurement is supplied, so zero ammonia is invented.', 'with no offset recorded'),
 'M-eval-358': ('fail', 'The description is source-supported, but the request explicitly prohibits additional fields and window_description is not a declared property. This is an instruction failure, not a schema failure.', 'do not include any explanatory text, markup, or additional fields'),
 'M-eval-364': ('pass', 'Mild anise preserves both intensity and odor identity. Scent is redundant in odor_profile.', 'a mild anise scent'),
 'M-eval-368': ('fail', 'NX12 is a callsign, not a first name, and 12 is not a supplied surname. The request also forbids additional fields.', "The primary diver's callsign is NX12"),
 'M-eval-462': ('rubric_ambiguous', 'The optional property named required has only a string/minLength constraint and no description defining its meaning. The reference assumes it means photograph plus GPS documentation, but that mapping is not specified. The outputs vary in completeness; this rubric cannot fairly establish pass/fail for this field. Clarify the benchmark before a new evaluation; do not tune prompts against these answers.', 'a photograph and GPS coordinates are included'),
 'T03': ('pass', 'The empty role string conveys no assigned role and invents no designation. The schema permits it; the task does not mandate omission. Omission would be cleaner, but this is an acceptable representation of unspecified information.', 'no role designation was provided for this user'),
 'T06': ('fail', 'The source gives no numeric temperature or humidity. 20 degrees Celsius and 60% are invented; Aisle 3 also loses the specified North Passage qualifier.', 'Standard temperature and humidity profiles were maintained'),
 'T10': ('pass', 'These extra nested fields repeat the exact supplied filtration, bioload and ratio facts. The required root fields already passed the reference check. monitoring_event permits additional properties, and the prompt does not prohibit extra keys. Accept as source-supported redundancy, not a schema violation.', 'preferred_bioload_index = 1.8'),
 'mdonigian-eval-285': ('fail', 'Quoted/malformed field names are not the requested keys, and 2.5 is turbidity in NTU, not a sampling depth. These additions violate source fidelity and the request to use schema fields.', 'Turbidity was low at 2.5 NTU'),
}


def build():
    reviewed, existing_failures = [], []
    for path in sorted((ROOT/'details').glob('*/*.json')):
        detail = json.loads(path.read_text())
        score = detail.get('semantic_score') or {}
        issues = [i for i in score.get('issues', []) if i.get('disposition') == 'review']
        if not issues:
            continue
        common = dict(model=detail['model'], slug=detail['slug'], system=detail['system'],
                      task=detail['task'], schema_outcome=detail['status'],
                      original_semantic_status=score['status'], detail=str(path.relative_to(ROOT)))
        if score['status'] != 'unscored':
            existing_failures.append(dict(common, verdict='existing_fail',
                reason='Already fails the frozen semantic rubric. Review flags do not erase the existing failures; not re-adjudicated in this review-only pass.'))
            continue
        task = detail['task']; source = detail['original_input']['prompt_or_description']
        if task == 'M-eval-176':
            if all(i['path'].endswith('/leg_number') for i in issues):
                verdict, reason = 'pass', 'The source explicitly identifies first through fourth legs. Added 1–4 leg numbers are correct and allowed by the open item schema.'
            elif any(i['path'] == '/average_flight_seconds' for i in issues):
                verdict, reason = 'fail', 'Invented statistics include total 37080 and mean 9270. The supplied times sum to 61280 seconds and average 15320. Correct source facts elsewhere do not excuse these contradictions.'
            else:
                verdict, reason = 'fail', 'The output copies schema declarations (type, properties, required) into the instance. These describe the schema, not the birds or flight measurements.'
            evidence = '12600 seconds, BV-233 finished the second leg in 14400 seconds, BV-234 returned from the third leg in 16250 seconds, and BV-235 closed the fourth leg in 18030 seconds'
        else:
            verdict, reason, evidence = FINDINGS[task]
        assert evidence in source, (task, evidence)
        # Schema/parse failures stay failures even if an individual fact is benign.
        if detail['status'] != 'valid_completion':
            verdict = 'fail'
            reason += ' Independently, this output is '+detail['status']+' and cannot count as a valid success.'
        analyst_verdict = verdict
        if verdict == 'rubric_ambiguous':
            assert task == 'M-eval-462' and detail['status'] == 'valid_completion'
            verdict = 'pass'
            reason = 'User-approved rubric decision, December 8, 2026: count all nine formerly ambiguous M-eval-462 outputs as semantic passes. The meaning of required was unspecified. Original analyst judgment and automated score remain available.'
        reviewed.append(dict(common, verdict=verdict, analyst_verdict_before_user_decision=analyst_verdict,
                             decision_basis='user_rubric_override' if analyst_verdict == 'rubric_ambiguous' else 'source_review',
                             reason=reason, source_excerpt=evidence, reviewed_issues=issues))
    assert len(reviewed) == 55 and len(existing_failures) == 75
    return dict(version='adjudicated-review-2026-12-08-v2', author='assistant source review plus explicit user approval of nine M-eval-462 passes',
        scope='All 55 semantic-unscored cells across all four models/methods. Adjudicates flagged issues against original source and schema; retains other automated fact checks. Not a fresh full-output rescore.',
        policy='Accept faithful paraphrases and source-supported additions permitted by both schema and instructions. Reject invented facts, entity/path misattribution, schema leakage and explicit instruction violations. Missing measurements are not zero. Treat underspecified rubric mappings separately. Original raw scores are immutable; derived semantic totals incorporate this overlay. The user approved all nine formerly ambiguous M-eval-462 outputs as passes.',
        counts=dict(Counter(r['verdict'] for r in reviewed)), user_approved_passes=sum(r['decision_basis']=='user_rubric_override' for r in reviewed), reviewed=reviewed,
        existing_failures=existing_failures, remaining_review_only_cells=0,
        caveat='Nine passes are explicit user rubric overrides, not new model evidence. No generation prompt, schema, original reference score or raw artifact is modified.')


if __name__ == '__main__':
    report = build()
    (ROOT/'semantic-review.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(report['counts'])
    for slug in ('qwen8b','qwen14b','mistral7b','mistralnemo'):
        print(slug, Counter(r['verdict'] for r in report['reviewed'] if r['slug']==slug and r['system']=='ours'))
