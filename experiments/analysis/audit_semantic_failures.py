"""Index immutable targeted60 failures and trace evidence without changing scores."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def related(path, target):
    return path == target or path.startswith(target + '/') or target.startswith(path + '/')


def build(root):
    rows = []
    outcome_counts = Counter()
    variants = {}
    for path in sorted((root/'report/tasks').glob('*.json')):
        task = json.loads(path.read_text())
        ours = [r for r in task['records'] if r['system'] == 'ours']
        representative = next((r for r in ours if r['condition'] == 'resident' and r['repetition'] == 2), None)
        if representative is None:
            raise ValueError('Missing frozen representative: ' + task['id'])
        outcome_counts[representative['semantic_score']['status']] += 1
        grouped = defaultdict(list)
        for record in ours:
            grouped[digest_bytes(record['output'].encode())].append({
                'repetition': record['repetition'], 'condition': record['condition'],
                'source': record['source'], 'status': record['status'],
                'semantic_status': record['semantic_score']['status']})
        variants[task['id']] = list(grouped.values())
        if representative['semantic_score']['status'] != 'semantic_fail':
            continue
        # Keep every output variant for these tasks; never assume same-seed repetitions match.
        for output_hash, records in grouped.items():
            record = next(r for r in ours if r['source'] == records[0]['source'])
            raw_path = root/record['source']; raw_bytes = raw_path.read_bytes()
            raw = json.loads(raw_bytes)
            trace = raw.get('generation', {}).get('trace', [])
            issue_rows = []
            for issue in record['semantic_score'].get('issues', []):
                evidence = []
                for index, entry in enumerate(trace):
                    decision = entry.get('packet', {}).get('runtime_decision', {})
                    target = decision.get('path', '')
                    if not related(issue['path'], target):
                        continue
                    mask = entry.get('mask_metrics', {})
                    evidence.append(dict(trace_index=index, path=target, kind=decision.get('kind'),
                        role=decision.get('role'),
                        options=decision.get('options'), wire=entry.get('wire'),
                        response_codec=decision.get('response_codec'),
                        prompt_pointer=f'/generation/trace/{index}/prompt',
                        decision_pointer=f'/generation/trace/{index}/packet/runtime_decision',
                        call_pointer=f'/generation/trace/{index}/call',
                        mask_pointer=f'/generation/trace/{index}/mask_metrics',
                        mask_summary={k:v for k,v in mask.items() if k != 'per_step'},
                        full_input_sha256=digest_bytes(entry.get('call', {}).get('input_text', '').encode())))
                observations = []
                if any(e['kind'] == 'PRESENCE' and e['wire'] == '0' and
                       e['options'] == ['omit', 'include'] for e in evidence):
                    observations.append('model_selected_omit_on_related_path')
                if any(e['kind'] == 'COUNT' for e in evidence):
                    observations.append('explicit_count_decision_on_related_path')
                if any(e['mask_summary'].get('argmax_blocked_steps', 0) for e in evidence):
                    observations.append('mask_blocked_argmax_on_related_path')
                issue_rows.append(dict(issue=issue, observations=observations, evidence=evidence))
            rows.append(dict(task=task['id'], output_sha256=output_hash, raw_file=record['source'],
                raw_file_sha256=digest_bytes(raw_bytes), matching_output_records=records,
                input_pointer='/original_input', schema_pointer='/schema',
                schema_sha256=digest_bytes(json.dumps(task['schema'],sort_keys=True).encode()),
                output=record['output'], effective_score=record['semantic_score'],
                automated_score=record['automated_semantic_score'], issues=issue_rows))
    return dict(version='semantic-failure-evidence-v1', root=str(root),
        scope='All output variants for tasks failing in rep2/resident; all60 repetition variants counted. Observations are not causal attribution.',
        representative_counts=dict(outcome_counts),
        representative_failed_tasks=sum(1 for groups in variants.values() if any(
            r['repetition']==2 and r['condition']=='resident' and r['semantic_status']=='semantic_fail'
            for g in groups for r in g)),
        task_output_variant_counts={k:len(v) for k,v in variants.items()},
        rows=rows)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,
        default=Path('experiments/results/20261129_targeted60_l40s'))
    parser.add_argument('--output',type=Path,default=Path('docs/optimization/semantic_failure_evidence.json'))
    args=parser.parse_args();result=build(args.root)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(representative_counts=result['representative_counts'],
        failed_tasks=result['representative_failed_tasks'],distinct_failure_task_outputs=len(result['rows']),
        tasks_with_different_outputs=sum(n>1 for n in result['task_output_variant_counts'].values()),
        output_bytes=args.output.stat().st_size)))


if __name__=='__main__':main()
