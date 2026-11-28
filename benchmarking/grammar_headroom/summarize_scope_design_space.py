"""Report and research plot from saved corpus screens and DFA measurements."""
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .audit_scope_design_space import profile_status


def main():
    data=json.loads(Path('docs/scope_design_space_audit.json').read_text());rows=data['rows']
    measurements=json.loads(Path('docs/regex_aot_measurements.json').read_text())['rows'];dfa={r['pattern']:r for r in measurements}
    common=dict(dependencies='simple',closure='static',negation='simple',tuples='ban_interactions')
    policies={
      'Strict proposals':dict(conditional='strict',regex='simple',oneof='disjoint',**common),
      'Recommended local rules':dict(conditional='local',regex='regular',oneof='local',**common),
      'Broader oneOf target':dict(conditional='local',regex='regular',oneof='existing',**common)}
    caps=[16,32,64,128,256,512,1024,2048]
    curves={name:[sum(profile_status(r,p)=='candidate' and all(dfa.get(q,{}).get('status')=='compiled' and dfa[q]['states']<=cap for _,q,_ in r['patterns']) for r in rows) for cap in caps] for name,p in policies.items()}
    p=policies['Recommended local rules']; controller_caps=[1,2,4,8,16,32,64]
    controller_curve=[sum(profile_status(r,p)=='candidate' and r['conditionals']['local']['max_cases']<=cap for r in rows) for cap in controller_caps]
    fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    colors=['#9a6b43','#146b63','#6679a8']
    for (name,values),color in zip(curves.items(),colors):axs[0].plot(caps,values,'o-',label=name,color=color,linewidth=2)
    axs[0].set_xscale('log',base=2);axs[0].set_xticks(caps,labels=[str(c) for c in caps]);axs[0].set_xlabel('Maximum states per individually compiled DFA\n(artifact-size cost proxy; not total compiler cost)')
    axs[0].set_ylabel('Whole-schema candidates remaining');axs[0].set_title('Regex representation size versus coverage');axs[0].legend(fontsize=8)
    axs[1].plot(controller_caps,controller_curve,'o-',color='#146b63',linewidth=2)
    axs[1].set_xscale('log',base=2);axs[1].set_xticks(controller_caps,labels=[str(c) for c in controller_caps]);axs[1].set_xlabel('Maximum values per independent controller\n(including absence; AOT enumeration-work proxy)');axs[1].set_ylabel('Whole-schema candidates remaining');axs[1].set_title('Local conditional planning versus coverage')
    for ax in axs:ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Coverage–cost levers on 5,223 cached schemas',fontsize=14)
    fig.savefig('docs/scope_coverage_cost.png',dpi=180);fig.savefig('docs/scope_coverage_cost.pdf');plt.close(fig)
    with Path('docs/scope_profile_combinations.csv').open('w') as f:
        fields=[*data['profiles'][0]['policy'],'candidate','excluded','review'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in data['profiles']:w.writerow(row['policy']|{k:row['total'].get(k,0) for k in fields if k not in row['policy']})
    order=[('benchson','Benchson'),('mdonigian','mdonigian'),('ExtractBench','ExtractBench'),('JSONSchemaBench-test','JSONSchemaBench'),('SchemaBench-Complex-subset','SchemaBench Complex'),('SchemaBench-Escape-local','SchemaBench Escape')]
    by=defaultdict(Counter)
    for r in rows:
        st=profile_status(r,p)
        if st=='candidate':
            if any(dfa.get(q,{}).get('status')!='compiled' for _,q,_ in r['patterns']):st='review'
        by[r['benchmark']][st]+=1
    table=['| Pool | Total | Candidate | Excluded by proposed profile | Review |','|---|---:|---:|---:|---:|']
    for b,label in order:
        c=by[b];table.append(f"| {label} | {sum(c.values()):,} | {c['candidate']:,} | {c['excluded']:,} | {c['review']:,} |")
    total=Counter()
    for c in by.values():total.update(c)
    table.append(f"| Total | 5,223 | {total['candidate']:,} | {total['excluded']:,} | {total['review']:,} |")
    ab=data['restriction_ablations'];allreasons=set().union(*(set(r['exclusions']) for r in rows));base=next(a for a in ab if set(a['active_restrictions'])==allreasons)
    abtable=['| Relax only this restriction | Additional candidates | Fewer exclusions (including rows still needing review) |','|---|---:|---:|']
    for reason in sorted(allreasons):
        a=next(a for a in ab if set(a['active_restrictions'])==allreasons-{reason});abtable.append(f"| `{reason}` | {a['candidate']-base['candidate']} | {base['excluded']-a['excluded']} |")
    good=[m for m in measurements if m['status']=='compiled'];times=sorted(m['seconds']*1000 for m in good)
    report='''# Schema support: measured coverage and cost design space

2026-11-24. Recommendation, not adoption of new scope or implemented compiler support.

## Recommendation

Keep the architecture fixed: prepare feasibility and constrained value generators
ahead of time; runtime uses lookups, counters, membership checks and DFA transitions.
Preserve every feasible alternative within accepted schemas and generation limits.
One-shot conformance is primary; bounded retries remain a separately measured
experimental option, not a hidden path behind one-shot results.

Keep the existing bans on dynamic references, interacting applicator composition,
overlapping key rules and general object uniqueness. Their isolated coverage gains
are small relative to the additional machinery (see ablation table).

Make these targeted conservative extensions/clarifications before expanding scope:

1. Allow optional finite conditional controllers, representing absence explicitly.
   Allow local nested property/type/numeric/length consequences with disjoint
   targets. Still reject controller changes, conditional chains and arbitrary
   interacting targets. This is a broader syntactic candidate fragment, not a proof
   that every base-schema intersection is feasible.
2. Use an existing DFA compiler rather than a tiny regex-syntax whitelist. An
   explicit DFA representation budget is a possible engineering lever, but no
   fixed state cutoff is selected. Measure larger DFAs and accept only complete DFAs.
   Exceeding a declared representation budget rejects the schema; it never keeps
   a partial language. This differs from truncating solutions after 64 witnesses.
   Combined automata for lengths/other predicates/token masks still need measuring.
3. Support `oneOf` with provably disjoint types/tags (including inherited required
   tags and local static refs), finite enums, exact-one single-key presence choices,
   or a single field whose branch value types are disjoint. Do not require redundant
   declarations in each branch. Defer other `oneOf` intersections. These specific
   constructions avoid arbitrary AllSAT enumeration.
4. Support simple presence dependencies, static evaluated-field closure, finite
   exclusions and ordinary tuples. Defer dependency/count/exclusion interactions,
   branch-dependent closure and tuple uniqueness/matching interactions initially.
   A broader interpretation of these features is not automatically hard; these
   are implementation boundaries to revisit with test cases.
5. Keep numeric assertions. Do not use a UUID/IPv4-only format policy as a blanket
   schema rejection rule. Separate annotation-only and asserted formats; prioritize
   standard dates/timestamps and URI/email support from actual demand. A validator
   alone is not a complete constructive generator, so asserted-format coverage
   remains an explicit work item rather than silently falling back to annotations.

## What was actually evaluated

- 5,223 cached original schemas; hashes and identities inherited from the checked
  corpus. Definitions and conditional branches are included; no source rewriting.
- All **64 subsets** of the six existing exclusion rules, keeping review flags.
- All **288 conservative configurations**: 3 conditional policies × 2 regex
  syntax policies × 3 oneOf policies × 2 dependency policies × 2 closure policies
  × 2 negation policies × 2 tuple-interaction policies. Fixed bans stay fixed here.
- An actual individual-regex DFA construction microbenchmark with interegular 0.3.3.
- No model serving, complete schema compiler, token-mask engine, SAT solver, or
  retry experiment was run. Cost rankings beyond the DFA microbenchmark are
  architectural estimates, not measured speedups or a certified Pareto frontier.

## Coverage versus cost

![Coverage and cost levers](scope_coverage_cost.png)

The axes are explicit cost proxies, NOT invented runtime milliseconds. The left
plot varies representation size for individual regexes; the right varies the
number of values considered for each independent conditional controller. The
curves do not capture every other compiler cost. The broader-oneOf line is an
optimistic existing-scope target, not an implemented conservative algorithm.

For sensitivity only, 256 DFA states yields **4,092 candidates**; 2,048 states
yields **4,101**, the same as this audit without a state cap. These are not
selected limits. Measure token-mask memory/compilation cost before choosing one. The local-rule syntactic screen before actual
DFA construction has 4,120 candidates; 19 need regex-adapter/construction review.
The old 4,193-candidate estimate had not imposed these new oneOf/regex/closure
eligibility rules; it is not an apples-to-apples stronger implementation result.

The conditional curve saturates at 32 for the eligible whole-schema candidates.
Across all schemas passing the local conditional shape test, the largest observed
controller domain has 57 states including absence. This supports compiling their
complete finite domains; there is no need to truncate an assignment list.

### Proposed profile without a fixed DFA-state cutoff

This is the initial screen. See [reference review refinement](schema_review_resolution.md)
for subsequent resolution of generic review flags.

TABLE

These are feature-screen outcomes. "Candidate" is not a proof of satisfiability,
full reference compatibility, exact regex dialect semantics, preservation of all
alternatives, or guaranteed generation under a chosen output budget. A regex audit
timeout is review, not unsatisfiability or an automatic scope exclusion.

### AOT versus runtime costs

| Capability | AOT work | Runtime work | Recommendation |
|---|---|---|---|
| Numeric bounds and multiples | Exact domain arithmetic, feasibility under output limits | Constrained numeric construction; bit-length matters | Keep |
| DFA regexes | Construction and completion information; token-mask preparation still unmeasured | DFA transition per character; token masking and caches are additional costs | Keep, with a declared representation budget |
| Independent finite conditionals | Visit complete controller domains and intersect local consequences | Controller dispatch and execute its plan | Broaden conservatively |
| Supported local oneOf constructions | Disjointness/presence/finite-domain analysis | Select a certified alternative | Keep; defer general overlap |
| Presence dependencies | Graph propagation, including cycles | Emit/check forced fields | Keep without coupled quotas/exclusions |
| Static object closure | Collect evaluated-field information | Membership check per key | Keep; dynamic annotations later |
| Enum/string uniqueness | Domain capacity and exclusion machinery | Used-index set or string trie/automaton | Keep; object uniqueness deferred |
| Ordinary tuples and lengths | Position schemas and feasible counts | Position/length counters | Keep; coupled tuple constraints deferred |
| One effective contains | Construct feasible matching/nonmatching domains and capacity checks | Match/remaining-capacity counters | Keep only where those domains are constructible |
| Bounded static recursion | Finite-completion analysis and reusable procedures | Procedure stack and budget counters | Keep as target; unresolved refs remain review |
| General Boolean interactions | Potentially large feasibility representation | Can be cheap after successful AOT work | Leave as future lever |
| Retries | Less static analysis may be needed | Extra model work and variable latency; failure remains possible | Separate experimental baseline |

## Is conservative support leaving little out?

Not uniformly. The strict-regex/type-tag-oneOf profile has only 3,734 candidates
before DFA construction; the recommended local-rule profile has 4,120. The broader
oneOf target has 4,236. Those differences include overlapping restrictions and
must not be added as independent feature gains.

- A no-alternation/no-grouped-repeat regex syntax screen flags 565 schemas.
  A broader regular-syntax screen flags 30 for extended syntax. Neither syntactic
  screen alone proves a small DFA or a polynomial determinization bound.
- Type/tag-only oneOf screening without inherited context flags 492 schemas;
  local constructions and inherited context recover useful ordinary schemas.
- If all format strings were asserted, UUID/IPv4-only support would flag 1,004
  schemas: 115 mdonigian and 3 of the 5 ExtractBench templates. This is a separate
  hypothetical format-enforcement contract, not a rejection count under default
  annotation semantics. The local experiment configs currently set format checking
  false; that is not evidence that every upstream benchmark uses the same policy.
- Conservative conditional widening recovers 29 mdonigian schemas at the conditional
  screen alone; other restrictions leave 27 extra mdonigian whole-schema candidates
  versus strict conditionals under the same recommended profile (400 → 427).

## Existing restriction ablations

Removing a rule is only a coverage upper-bound experiment, not an implementation.
The baseline is 4,193 candidates / 262 excluded / 768 review from the previous
cumulative screen. Other restrictions and review flags are unchanged.

ABLATION

## Concrete separating examples from the corpus

- **mdonigian eval-319:** optional Boolean `toxicity_assay_performed`; true requires
  `assay_result_mg`, otherwise `edibility_notes`. Allowing an explicit absent state
  recovers the conditional shape. A `required` inside the guard controls how absence
  is evaluated; do not assume missing means false for every guard.
- **mdonigian eval-171:** `threshold_exceeded: true` requires
  `miticide_application` and constrains it to object type. The old consequence
  whitelist rejects this simple type constraint; the local-value extension admits it.
- **mdonigian eval-252:** oneOf branches test `queen_status` present/absent and
  require different fields. Requiredness/type established by the containing schema
  matters when proving disjointness; do not require duplicate tags in each branch.
- **ExtractBench research:** `number_of_pages` is integer 1–1,000; keep numeric
  bounds. All five ExtractBench schemas remain candidates under the recommended
  annotation-mode profile, but three contain formats outside UUID/IPv4.
- **JSONSchemaBench ansible:** unanchored key patterns `name` and `vars` overlap
  on `namevars`; remains outside the overlap policy even though ordinary fields
  individually look easy.

These descriptions refer to actual source fragments, not claims of fully generated
instances. Base constraints still apply. Definitions/references may make a local
example insufficient to establish support for the entire containing schema.

## Reproduction and limitations

Run `audit_scope_design_space`, `measure_regex_aot`, then
`summarize_scope_design_space` as modules under `benchmarking.grammar_headroom`.
The DFA step needs interegular 0.3.3 on PYTHONPATH. Files:
[all profile combinations](scope_profile_combinations.csv),
[screen evidence](scope_design_space_audit.json),
[DFA measurements](regex_aot_measurements.json).

The screen uses sufficient syntactic tests, not a finished compiler. It retains
older composition/reference review flags; those can hide gains from static-reference
support. It includes unused definitions and does not flatten all effective key or
annotation rules across references. It does not certify conditional isolation
against every base constraint. General object uniqueness and unfinalized shapes
remain as defined in the prior cumulative audit.

The regex adapter translates search/anchor behavior for a subset; Unicode and full
ECMA equivalence require additional verification. Only individual pattern DFAs are
measured, not products with length constraints, other value predicates, used-string
exclusions, tokenizer states, or format rules. Construction timings are a single
local run, not a statistically controlled performance benchmark. The 0.5-second
per-pattern audit deadline records unknown results and is not a compiler policy.

Complex is 888 of 936 listed files; Escape uses cached model_schema, not verify_schema;
Custom is absent. Counts are schemas, not task instances, and pooled results are
dominated by JSONSchemaBench. Report per-suite coverage and semantic quality separately.
'''
    report=report.replace('TABLE','\n'.join(table)).replace('ABLATION','\n'.join(abtable))
    report+='\n## Individual DFA construction measurements\n\n'
    report+=f"Of {len(measurements):,} regular-looking distinct patterns, {len(good):,} compiled; 26 require adapter work and 10 hit the audit deadline. Successful constructions: median {statistics.median(times):.3f} ms, p95 {times[int(.95*(len(times)-1))]:.3f} ms, maximum {max(times):.3f} ms. Median states: {statistics.median(m['states'] for m in good):g}; maximum: {max(m['states'] for m in good):,}. Successful-case timing excludes unresolved patterns.\n"
    Path('docs/schema_support_design_space.md').write_text(report)
    Path('docs/scope_design_space_summary.json').write_text(json.dumps({'proposed_no_state_cap':dict(by),'totals':dict(total),'dfa_caps':caps,'dfa_curves':curves,'controller_caps':controller_caps,'controller_curve':controller_curve},indent=2)+'\n')
    print(dict(total));print('Wrote report, CSV, summary, PNG and PDF.')


if __name__=='__main__':main()
