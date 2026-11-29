"""Verify and score retrieved continuation artifacts on the Mac."""
import argparse
import collections
import csv
import json
from pathlib import Path

from .continue_incomplete import continuation_seed, originals, write
from .structured_generation_manual import score_manual


def analyze(root, source, expected):
    original = {r['attempt_id']:(r, seal) for r, seal in originals(source)}
    assessment = source/'analysis/completion_dive/termination_assessment.csv'
    prior = {r['attempt_id']:r['classification'] for r in csv.DictReader(assessment.open())} if assessment.exists() else {}
    rows = [json.loads(p.read_text()) for p in sorted(root.glob('worker-*/raw/*/final.json'))]
    if len(rows)!=expected or len({r['attempt_id'] for r in rows})!=expected:
        raise ValueError('Missing/duplicate continuation records')
    scored = []
    for row in rows:
        parent, seal = original[row['attempt_id']]
        assert row['source_sha256']==seal
        assert row['token_limit'] is None and row['timeout_seconds']==300
        assert row['effective_generation_config']==parent['effective_generation_config']
        assert row['model']==parent['model'] and row['revision']==parent['revision']
        assert row['calls'], 'No generation call was recorded'
        assert row['calls'][0]['input_ids']==parent['calls'][-1]['input_ids']+parent['calls'][-1]['output_ids']
        assert row['elapsed_seconds']<=row['timeout_seconds']+30, 'Wall timeout overrun'
        for call in row['calls']:
            assert call['continuation_seed']==continuation_seed(row['attempt_id'], call['phase'])
        assert sum(len(c['output_ids']) for c in row['calls'] if c['phase']=='reasoning')==row['additional_reasoning_tokens']
        assert sum(len(c['output_ids']) for c in row['calls'] if c['phase']=='final')==row['additional_final_tokens']
        final_call = next((c for c in row['calls'] if c['phase']=='final'), None)
        if final_call:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(row['model'], revision=row['revision'], local_files_only=True)
            ids = (parent['calls'][-1]['output_ids'] if parent['status']=='incomplete' else [])+final_call['output_ids']
            eos = row['effective_generation_config']['eos_token_id']
            eos = eos if isinstance(eos,list) else [eos]
            if ids and ids[-1] in eos:
                ids = ids[:-1]
            assert tokenizer.decode(ids, skip_special_tokens=False)==row['output']
            if parent['status']=='reasoning_incomplete':
                from .continue_incomplete import final_prompt
                reason = parent['calls'][-1]['output_ids']+row['calls'][0]['output_ids']
                assert final_call['input_ids']==final_prompt(tokenizer, parent, reason)
        score = score_manual(row['output'], parent['schema']) if row['final_started'] else None
        if row['stop_reason']=='runtime_failure':
            outcome = 'runtime_failure'
        elif row['stop_reason']=='eos':
            outcome = 'valid_completion' if score and score['schema_ok'] else 'completed_invalid'
        elif row.get('stop_status')=='context_limit':
            outcome = 'context_limit'
        elif score and score['schema_ok']:
            outcome = 'valid_document_without_eos'
        elif not row['final_started']:
            outcome = 'reasoning_wall_timeout'
        else:
            outcome = 'final_wall_timeout'
        scored.append(dict(attempt_id=row['attempt_id'], model=row['model'], task_id=row['task_id'],
                           system=row['system'], original_status=row['original_status'], outcome=outcome,
                           prior_assessment=prior.get(row['attempt_id'],'unclassified'),
                           stop_reason=row['stop_reason'], additional_reasoning_tokens=row['additional_reasoning_tokens'],
                           additional_final_tokens=row['additional_final_tokens'],
                           additional_tokens=row['additional_reasoning_tokens']+row['additional_final_tokens'],
                           elapsed_seconds=row['elapsed_seconds'], schema_ok=score['schema_ok'] if score else None,
                           errors=score['errors'] if score else []))
    dest = root/'analysis'
    summary = dict(attempts=len(rows), outcomes=dict(collections.Counter(r['outcome'] for r in scored)),
                   validation_passed=True, timeout_seconds=300, token_limit=None,
                   valid_completions_within_64_added_tokens=sum(r['outcome']=='valid_completion' and r['additional_tokens']<=64 for r in scored),
                   valid_completions_within_256_added_tokens=sum(r['outcome']=='valid_completion' and r['additional_tokens']<=256 for r in scored),
                   by_system={system:dict(collections.Counter(r['outcome'] for r in scored if r['system']==system))
                              for system in ['unconstrained','xgrammar','llguidance']},
                   outcomes_by_prior_assessment={label:dict(collections.Counter(r['outcome'] for r in scored if r['prior_assessment']==label))
                                                 for label in sorted({r['prior_assessment'] for r in scored})},
                   interpretation='Timeouts are right-censored at five minutes; new seeds and changed hardware do not reproduce original unsaved RNG state.')
    write(dest/'summary.json', summary)
    write(dest/'cases.json', scored)
    with (dest/'cases.csv').open('w',newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[k for k in scored[0] if k!='errors'], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(scored)
    print(json.dumps(summary, indent=2))
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--expected-count', type=int, required=True)
    args = parser.parse_args()
    analyze(args.run_dir, args.source, args.expected_count)
