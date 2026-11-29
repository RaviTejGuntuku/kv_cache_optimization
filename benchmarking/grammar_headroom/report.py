"""Summarize locally verified exports; never reads or scores remote measurements."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def report(analysis):
    bundle=json.loads((analysis/'latest.json').read_text())
    study=bundle['study'];cohort=study['manifest']['cohort']
    tasks=[];rows=[]
    for task in bundle['tasks']:
        unique={r['measurement_id']:r for r in task['runs']}
        if not unique:continue
        tasks.append((task,list(unique.values())))
        for run in unique.values():
            rows.append({'task_id':task['task_id'],'band':task['benchmark'].split(' / ')[-1],
                         'prompt_tokens':task['prompt_tokens'],'measurement_id':run['measurement_id'],
                         'policy':run['policy'],'capacity':run['capacity'],
                         'reused_from':run.get('reused_from',''),'outcome':run['outcome'],
                         **{k:run.get(k) for k in ['error_category','error_subtype','grammar_compliance']},
                         **{k:run['scores'].get(k) for k in ['json_validity','schema_compliance','actual_final_evicted_fraction','prefill_removed_entries','decode_removed_entries']},
                         'elapsed_seconds':run['elapsed_seconds'],'peak_hbm_bytes':run['peak_hbm_bytes'],
                         'diagnostic':run['diagnostic']})
    if rows:
        with (analysis/'cases.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    complete=sum(len(rs)==1+2*len(cohort['capacities']) for _,rs in tasks)
    lines=['# JSONSchemaBench KV eviction pilot','',
           f"Model: {cohort['model']}. GPU: {study['manifest']['gpu']}. Greedy, BF16, unconstrained, 2048-token output limit.",'',
           f"Coverage: {len(tasks)}/{len(cohort['tasks'])} selected tasks attempted; {complete} complete task matrices. {study['completed_unique_cases']} actual GPU generations and {study['reused_unpressured_cases']} explicitly reused unpressured controls.",'',
           'This is a small exploratory pilot, not a benchmark-wide accuracy estimate. A single fixed random seed does not measure eviction-seed variance. Task order was fixed before outputs; completed-case coverage is runtime limited.','',
           '## Accuracy by task and KV capacity','',
           'P = pass; W = schema violation; C = output cutoff; S = syntax failure; O = output-contract failure; I = unscorable infrastructure failure; — = not run. `*` denotes a provably unpressured reused full-KV control.','',
           '| Task | Prompt tokens | Policy | Full | 2048 | 4096 | 6144 | 8192 | 12288 |',
           '|---|---:|---|---|---|---|---|---|---|']
    labels={'pass':'P','wrong_result':'W','generation_cut_off':'C','syntactic_failure':'S','output_contract_failure':'O','infrastructure_failure':'I'}
    for task,runs in tasks:
        by={(r['policy'],r['capacity']):r for r in runs}
        base=by.get(('full_kv',None))
        for policy in ['random','h2o']:
            cells=[labels[base['outcome']] if base else '—']
            for cap in cohort['capacities']:
                r=by.get((policy,cap));cells.append(labels[r['outcome']]+('*' if r.get('reused_from') else '') if r else '—')
            lines.append(f"| {task['task_id']} | {task['prompt_tokens']} | {policy} | "+' | '.join(cells)+' |')
    lines+=['','## Budget mapping','',
            '| MAX_CTX reference | 25% preserved | 50% preserved | 75% preserved |',
            '|---:|---:|---:|---:|','| 8192 | 2048 | 4096 | 6144 |','| 16384 | 4096 | 8192 | 12288 |','',
            'MAX_CTX is a memory-budget reference, not prompt truncation or the model positional limit. The two 4096-capacity cells share the same measurement. Actual eviction fraction depends on each prompt and generated length; it is recorded per case in cases.csv and the viewer. No-eviction cases provide controls rather than pressure evidence.','',
            '## Failure modes among actual GPU generations','',
            '| Outcome | Count |','|---|---:|']
    counts=Counter(r['outcome'] for r in rows if not r['reused_from'])
    for name in [*labels]:lines.append(f'| {name} | {counts[name]} |')
    lines+=['','Grammar violation combines syntactic_failure and wrong_result (schema constraint); these are subtypes of the same language-compliance failure. Schema checks use JSON Schema validation rather than assuming exact CFG compiler coverage.','',
            'These pooled counts describe the executed workload, not an accuracy estimator across policies or task bands. Cutoff has primary precedence; independent JSON and schema validity are preserved in cases.csv. Schema compliance does not establish factual correctness. Format annotations are not enforced.','',
            '## Scope and reproducibility','',
            '- H2O is the documented GQA adaptation with accumulated attention and half-budget recent reserve. Random uses the same reserve. Research tracing overhead is included in timing.',
            '- Fixed KV payload caps emulate an allocation under shared-device memory pressure. This single-request run does not exhaust the H100 or demonstrate production throughput gains; full prefill still needs the uncompressed prompt cache.',
            '- Full prefill precedes eviction. The first output token uses full-prefill logits; recorded step-0 removals affect later predictions.',
            '- JSON CFG annotations describe syntax productions, not a CFG encoding of every schema constraint.',
            '- Raw gzip files and SHA256 sidecars are in the parent directory; manifest.json pins the exact model, dataset, schemas, inputs, and decoding settings.',
            '- The local viewer at http://127.0.0.1:8766 shows prefix-only production spans and removed original KV positions at every recorded step.',
            '- Proven unpressured controls reuse output/trace only; they have no independent policy timing, peak-HBM, or metadata measurement.','']
    (analysis/'REPORT.md').write_text('\n'.join(lines))
    print(f'Reported {len(rows)} records across {len(tasks)} tasks; {complete} complete matrices.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--analysis',type=Path,required=True);a=ap.parse_args();report(a.analysis)
