"""Analyze verified Mac copies only; keep the scheduled denominator at 60."""
import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    a = p.parse_args()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from implementation.run_semantic_tasks import parse_json
    from implementation.schema_validation import validator_for
    systems = ['ours', 'xgrammar_any_order', 'llguidance', 'unconstrained']
    names = ['SchemaMason', 'XGrammar', 'LLGuidance', 'Vanilla']
    tasks = json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
    ids = [t['id'] for t in tasks]
    task_by_id = {t['id']:t for t in tasks}
    assert len(ids) == 60
    output = a.run/'analysis'
    output.mkdir(exist_ok=True)
    summaries, cells, paired, audits = [], [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for ax, control in zip(axes.flat, sorted((a.run/'control').glob('*.json'))):
        state = json.loads(control.read_text())
        raw = Path(state['local_results'])
        verification = json.loads((raw/'local-verification.json').read_text())
        assert verification['passed'], raw
        records = {}
        for task, system in itertools.product(ids, systems):
            cell = raw/'full/evaluations'/f'{task}__{system}'
            file = cell/'result.json'
            row = json.loads(file.read_text()) if file.exists() else {}
            if row:
                records[task, system] = row
            status = row.get('status', 'job_interrupted' if (cell/'reservation.json').exists() else 'unfinished_at_termination')
            verified_schema_valid = False
            if status in {'valid_completion','schema_invalid','invalid_json'}:
                try:
                    verified_schema_valid = validator_for(task_by_id[task]['schema']).is_valid(parse_json(row['output']))
                except (ValueError, TypeError, KeyError):
                    pass
            cells.append(dict(model=state['model'], pod_id=state['pod_id'], task=task, system=system,
                status=status, record_present=bool(row), schema_valid=verified_schema_valid,
                schema_verdict_agrees=(row.get('schema_valid') is True)==verified_schema_valid,
                semantic_pass=row.get('semantic_score', {}).get('passed') is True,
                joint_pass=verified_schema_valid and row.get('semantic_score', {}).get('passed') is True,
                semantic_status=row.get('semantic_score', {}).get('status', 'missing'),
                warm_seconds=row.get('timing', {}).get('warm_compilation_to_fulfillment_seconds'),
                cold_seconds=row.get('timing', {}).get('cold_generation_with_static_artifact_seconds'),
                actual_model_input_tokens=row.get('token_accounting', {}).get('actual_model_input_tokens'),
                model_selected_output_tokens=row.get('token_accounting', {}).get('model_selected_output_tokens'),
                final_document_tokens=row.get('token_accounting', {}).get('final_document_tokens'),
                raw_path=str(file) if row else ''))
        for index, system in enumerate(systems):
            cohort = [c for c in cells if c['model']==state['model'] and c['system']==system]
            measured = [r for (task, arm), r in records.items() if arm==system]
            summary = dict(model=state['model'], system=system, scheduled=60,
                records=len(measured), statuses=dict(Counter(c['status'] for c in cohort)),
                semantic_statuses=dict(Counter(r.get('semantic_score', {}).get('status', 'missing') for r in measured)),
                needs_review=sum(r.get('semantic_score', {}).get('passed') is None and any(i.get('disposition')=='review' for i in r.get('semantic_score', {}).get('issues', [])) for r in measured),
                records_with_review_flags=sum(any(i.get('disposition')=='review' for i in r.get('semantic_score', {}).get('issues', [])) for r in measured))
            for metric in ('schema_valid','semantic_pass','joint_pass'):
                summary[metric] = sum(c[metric] for c in cohort)
            for metric in ('warm_compilation_to_fulfillment_seconds','cold_generation_with_static_artifact_seconds'):
                values = [r['timing'][metric] for r in measured if r.get('status')=='valid_completion' and metric in r.get('timing', {})]
                summary[metric] = dict(n=len(values), median=float(np.median(values)) if values else None)
            masses=[]; forced=0
            for r in measured:
                for call in r.get('calls', []):
                    for event in call.get('token_events', []):
                        mass=event.get('mask_measurement', event).get('removed_mass')
                        if mass is not None: masses.append(mass)
                        else: forced+=1
            summary['mask_pressure'] = dict(measured_positions=len(masses), bypass_positions=forced,
                constructor_serialization_positions=sum(len(r.get('constructor_emission', {}).get('token_ids', [])) for r in measured),
                sum=float(sum(masses)), mean=float(np.mean(masses)) if masses else None,
                p95=float(np.percentile(masses,95)) if masses else None,
                p99=float(np.percentile(masses,99)) if masses else None)
            summary['token_totals'] = dict(sum((Counter(r.get('token_accounting', {})) for r in measured), Counter()))
            inputs = [event for r in measured for call in r.get('calls', []) for event in call.get('model_inputs', [])]
            summary['input_work'] = dict(completed_forward_tokens=sum(len(e['token_ids']) for e in inputs if e.get('completed')),
                attempted_forward_tokens=sum(len(e['token_ids']) for e in inputs),
                note='Raw completed flags distinguish successful model forwards from interrupted/OOM attempts; partial GPU work is not inferred.')
            summaries.append(summary)
            for offset, metric, color in [(-.24,'schema_valid','#4C78A8'),(0,'semantic_pass','#F58518'),(.24,'joint_pass','#54A24B')]:
                ax.bar(index+offset, summary[metric]/60, width=.23, color=color,
                    label=metric.replace('_',' ') if index==0 else None)
        for left,right in itertools.combinations(systems,2):
            common=[task for task in ids if (task,left) in records and (task,right) in records]
            timing_key = 'warm_compilation_to_fulfillment_seconds'
            ratios = [records[t,right]['timing'][timing_key]/records[t,left]['timing'][timing_key]
                for t in common if records[t,left].get('joint_valid') is True and records[t,right].get('joint_valid') is True
                and records[t,left].get('timing', {}).get(timing_key, 0)>0
                and records[t,right].get('timing', {}).get(timing_key, 0)>0]
            paired.append(dict(model=state['model'],left=left,right=right,paired_denominator=len(common),
                jointly_successful_warm_timing=dict(n=len(ratios), median_right_over_left=float(np.median(ratios)) if ratios else None),
                joint_pass_difference=(sum((records[t,left].get('joint_valid') is True)-(records[t,right].get('joint_valid') is True) for t in common)/len(common)) if common else None))
        audit = dict(model=state['model'], calls=0, positions=0, prompt_pairs=0, issues=[])
        for (task, system), row in records.items():
            for call in row.get('calls', []):
                events = call.get('token_events', [])
                audit['calls'] += 1
                audit['positions'] += len(events)
                if [e['token_id'] for e in events] != call.get('output_ids', []):
                    audit['issues'].append([task, system, 'output trace mismatch'])
                if system == 'unconstrained' and any(e.get('mask_measurement', e).get('removed_mass') != 0 for e in events):
                    audit['issues'].append([task, system, 'nonzero or missing vanilla mask mass'])
        for task in ids:
            prompts = [(system, records[task,system]['calls'][0]['input_ids']) for system in systems[1:]
                if (task,system) in records and records[task,system].get('calls')]
            for (left, pleft), (right, pright) in itertools.combinations(prompts, 2):
                audit['prompt_pairs'] += 1
                if pleft != pright:
                    audit['issues'].append([task, left, right, 'baseline prompt mismatch'])
        audits.append(audit)
        ax.set_title(state['model'])
        ax.set_xticks(range(4),names,rotation=15)
        ax.set_ylim(0,1)
        ax.set_ylabel('Pass rate / 60 scheduled tasks')
        ax.grid(axis='y',alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('SchemaMason · BF16 · strict deterministic greedy · seed 0\nAutomatic semantic verdicts; no adjudication', fontsize=13)
    fig.tight_layout()
    fig.savefig(output/'four-model-headlines.png',dpi=180)
    (output/'summary.json').write_text(json.dumps(dict(cohorts=summaries,paired=paired,trace_audits=audits,
        timing_labels={'warm':'Warm · compilation to fulfillment: request entry before preparation through returned response',
            'cold':'Cold · generation with static artifact: artifact ready and fresh document KV through returned response'},
        timing='instrumented; GPU events and overlapping wall stages must not be summed',
        semantic='automatic revised60-facts-v1; unresolved review outcomes retained; no adjudication',
        mask_pressure='sum across positions is cumulative pressure, not a probability'),indent=2))
    with (output/'scheduled-cells.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(cells[0]));writer.writeheader();writer.writerows(cells)
    print(output)


if __name__ == '__main__':
    main()
