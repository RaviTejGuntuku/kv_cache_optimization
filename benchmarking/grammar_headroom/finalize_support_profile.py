"""Combine evidence into explicit proposed-policy dispositions, not compiler results.

No generic review bucket: distinguish feature rejection, dependency failures,
and named construction certificates that the implementation must provide.
"""
import json
from collections import Counter,defaultdict
from pathlib import Path
from .audit_cumulative_scope import ident
from .resolve_scope_reviews import POLICY


def main():
    old=json.loads(Path('docs/scope_design_space_audit.json').read_text())['rows']
    refined={ident(r):r for r in json.loads(Path('docs/resolved_scope_reviews.json').read_text())['rows']}
    coll={ident(r):r for r in json.loads(Path('docs/collection_support_resolution.json').read_text())['rows']}
    dialects={ident(r):r for r in json.loads(Path('docs/schema_dialect_audit.json').read_text())['rows']}
    regex={r['pattern']:r for r in json.loads(Path('docs/regex_aot_measurements.json').read_text())['rows']}
    rows=[];by=defaultdict(Counter)
    for r in old:
        key=ident(r);u=refined.get(key);c=coll.get(key)
        outside=set(r['exclusions'])-{'outside_conservative_conditionals','general_object_uniqueness'}
        certificates=set();dependencies=[]
        if not r['conditionals']['local']['pass']:outside.add('conditional_outside_isolated_controller_rules')
        if any(cat=='extended' for _,_,cat in r['patterns']):outside.add('regex_outside_selected_syntax')
        if r['oneof_outside_local']:outside.add('oneof_outside_exact_local_constructions')
        if r['dependencies_present'] and not r['dependencies_simple']:outside.add('presence_dependency_interaction')
        if r['closure_present'] and not r['closure_static']:outside.add('branch_dependent_unevaluated_closure')
        if r['negation_present'] and not r['negation_simple']:outside.add('negation_outside_local_exclusions')
        if r['tuple_interaction']:outside.add('tuple_uniqueness_or_matching_interaction')
        if c:
            dependencies.extend(c.get('reference_errors',[]))
            if c.get('analysis_error'):certificates.add('source_dialect_resolution')
            elif not c['eligible']:
                domains={x['domain'] for x in c['sites'] if not x['eligible']}
                for d in domains:
                    if d in {'missing_reference','unmapped_reference_context'}:certificates.add('item_reference_resolution')
                    else:outside.add('unique_item_domain:'+d)
            # Enum filtering and cost-aware capacities remain compiler gates for
            # all candidates, not a special unexplained review class.
        if u:
            for reason in u['remaining_reasons']:
                if reason=='bounded_recursion_completion':certificates.add('bounded_recursive_procedure_analysis')
                elif reason=='missing_or_invalid_reference':dependencies.extend(u['reference_analysis']['errors'])
                elif reason=='applicator_interaction':
                    ca=u['composition_analysis']
                    if ca['reviews'] or ca['conflicts']:outside.add('choice_interaction_outside_proved_independence_rules')
                    if ca['issues']:certificates.add('reference_context_independence')
                elif reason in {'general_object_uniqueness','review_unique_item_shape','review_restricted_object_uniqueness'}:
                    if not c:certificates.add('item_domain_classification')
                elif reason=='contains_domain_construction_review':
                    # Only one such row in this saved corpus; the exact unchanged
                    # excerpt and instances were checked by build_support_examples.
                    if (r['benchmark'],r['id'])!=('SchemaBench-Complex-subset','watchdogpolska_fajne-dane_campaign_template-schema.json'):
                        certificates.add('matching_domain_classification')
                elif reason=='regex_adapter_or_construction':certificates.add('exact_regex_adapter_and_completed_automaton')
                else:certificates.add(reason)
        else:
            # Existing exclusions can coexist with old unresolved flags; retain
            # those facts rather than treating an excluded row as fully analyzed.
            reasons=set(r['reviews'])-{'review_unique_item_shape','review_restricted_object_uniqueness','regex_dialect_review'}
            if r['dependencies_simple']:reasons-={'unfinalized_dependencies','unfinalized_dependentSchemas','unfinalized_dependentRequired'}
            if r['closure_static']:reasons-={'unfinalized_unevaluatedProperties','unfinalized_unevaluatedItems'}
            if r['negation_simple']:reasons.discard('general_negation_review')
            for reason in reasons:certificates.add(reason)
        if any(regex.get(p,{}).get('status')!='compiled' for _,p,cat in r['patterns'] if cat!='extended'):
            certificates.add('exact_regex_adapter_and_completed_automaton')
        dialect=dialects[key]
        if dialect['validator']=='Draft3Validator':outside.add('draft3_frontend_deferred')
        if dependencies:certificates.discard('item_reference_resolution')
        status=dialect['status'] if dialect['status']!='valid_schema' else 'outside_initial_profile' if outside else 'dependency_error' if dependencies else 'construction_certificate_required' if certificates else 'feature_candidate'
        row={k:r[k] for k in ('benchmark','id','schema_sha256')}|dict(status=status,outside_reasons=sorted(outside),certificate_requirements=sorted(certificates),reference_errors=dependencies,dialect_status=dialect['status'])
        rows.append(row);by[r['benchmark']][status]+=1
    totals=Counter(r['status'] for r in rows)
    output=dict(note='Proposed feature eligibility only. All feature candidates still require schema validity, exact dialect handling, AOT feasibility and generation-limit checks. No implemented coverage claim.',policy=POLICY,collection_policy='scalars_finite_enums_closed_acyclic_independent_records',dfa_state_cap=None,total=dict(totals),by_benchmark={k:dict(v) for k,v in by.items()},outside_reasons=dict(Counter(k for r in rows for k in r['outside_reasons'])),certificate_requirements=dict(Counter(k for r in rows if r['status']=='construction_certificate_required' for k in r['certificate_requirements'])),rows=rows)
    assert len(rows)==5223 and sum(totals.values())==5223
    Path('docs/final_support_profile.json').write_text(json.dumps(output,indent=2)+'\n')
    print(dict(totals));print(output['certificate_requirements']);print(json.dumps(output['by_benchmark'],indent=2))

if __name__=='__main__':main()
