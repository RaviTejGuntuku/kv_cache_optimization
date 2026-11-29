"""Read-only audit of saved targeted60 inputs and sequential KV-prefix mechanics.

Run from the repository root. Outputs JSON to stdout; never rewrites raw records.
CPU cache equivalence uses a tiny randomly initialized Qwen3, not the benchmark's
8B weights. It tests the real Session.prefix/forward code, not GPU numerical parity.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def audit(root, tasks_path, tokenizer):
    tasks = {t['id']: t for t in json.loads(tasks_path.read_text())['tasks']}
    counts, statuses, failures = Counter(), Counter(), []
    records = []
    for path in sorted(root.glob('shard-*/rep-*/evaluations/*__ours__*.json')):
        row = json.loads(path.read_text())
        counts['records'] += 1
        statuses[row['status']] += 1
        calls = row.get('calls', [])
        if not calls:
            counts['records_without_calls'] += 1
            continue
        task = tasks[row['id']]
        source = task['input']['prompt_or_description']
        first_ids = calls[0]['input_ids']
        issues = []
        trace = row['generation']['trace']
        previous = None
        expected_prefill = 0
        schema_marker_count = calls[0]['input_text'].count('Reference JSON Schema:')
        if schema_marker_count == 1 and ('Schema:' in source or 'Schema:\\n' in source):
            counts['records_with_upstream_schema_plus_wrapper_schema'] += 1
        for i, call in enumerate(calls):
            counts['calls'] += 1
            ids, text = call['input_ids'], call['input_text']
            stats = call['hole']['prompt_stats']
            checks = {
                'saved_input_matches_frozen_task': row['original_input'] == task['input'],
                'entire_source_task_present': source in text,
                'decoded_input_ids_equal_logged_text': tokenizer.decode(ids, skip_special_tokens=False) == text,
                'initial_input_tokens_retained': ids[:len(first_ids)] == first_ids,
                'no_reasoning_call': call['phase'] == 'final' and row['reasoning'] is False,
                'input_length_matches_stats': len(ids) == stats['input_tokens'],
                'source_task_not_repeated': text.count(source) == 1,
                'initial_message_unchanged': call['conversation_messages'][0] == calls[0]['conversation_messages'][0],
                'strict_prefix_preserves_previous_answer': previous is None or ids[:len(previous)] == previous,
                'cached_prefix_count_matches': stats['cached_prefix_tokens'] == (len(previous) if previous else 0),
            }
            counts['input_tokens_sum'] += len(ids)
            counts['max_input_tokens'] = max(counts['max_input_tokens'], len(ids))
            counts['min_context_available'] = min(counts.get('min_context_available', 10**20), stats['available_context_tokens'])
            for name, passed in checks.items():
                counts[name+'_pass' if passed else name+'_fail'] += 1
                if not passed:issues.append(dict(call=i, check=name, path=call['hole']['target']))
            suffix = len(ids) - (len(previous) if previous else 0)
            expected_prefill += suffix
            if trace[i].get('work', {}).get('prefill_input_tokens') != suffix:
                issues.append(dict(call=i, check='per_hole_prefill_counter', expected=suffix,
                                   observed=trace[i].get('work', {}).get('prefill_input_tokens')))
            if call['finish_reason'] != 'eos':
                issues.append(dict(call=i, check='non_eos_call', observed=call['finish_reason']))
            previous = ids + call['output_ids'][:-1]
        if expected_prefill != row['work']['prefill_input_tokens']:
            issues.append(dict(check='total_prefill_counter', expected=expected_prefill,
                               observed=row['work']['prefill_input_tokens']))
        counts['expected_prefill_tokens'] += expected_prefill
        counts['records_with_calls'] += 1
        counts['append_transitions'] += len(calls)-1
        record = dict(task=row['id'], repetition=row['repetition'], condition=row['condition'],
                      path=str(path), record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      original_input_sha256=sha(row['original_input']), schema_sha256=sha(row['schema']),
                      output_sha256=sha(row.get('output')), calls=len(calls),
                      first_input_tokens=len(first_ids), last_input_tokens=len(calls[-1]['input_ids']),
                      expected_prefill_tokens=expected_prefill, issues=issues)
        records.append(record)
        if issues:failures.append(record)
    return dict(counts=dict(counts), statuses=dict(statuses), failures=failures, records=records)


def cpu_cache_check():
    import time
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from benchmarking.grammar_headroom.structured_generation_session import Session
    torch.manual_seed(42)
    config=Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=128, eos_token_id=127)
    model=Qwen3ForCausalLM(config).eval()
    model.generation_config.eos_token_id=127
    reused=Session(model,None,'Qwen/Qwen3-8B',time.monotonic()+60,progress=lambda *_args,**_kw:None)
    initial=[11,12,13,14,15]
    answer=[21,22,23]
    inserted=[31,32,33]
    reused.prefix(initial)
    for token in answer:reused.forward([token])
    complete=initial+answer+inserted
    before=reused.counters['prefill_input_tokens']
    reused.prefix(complete)
    delta=reused.counters['prefill_input_tokens']-before
    with torch.inference_mode():fresh=model(input_ids=torch.tensor([complete]),use_cache=False).logits[0,-1].float()
    maximum=float((fresh-reused.logits).abs().max())
    assert delta==len(inserted)
    assert reused.ids==complete
    assert torch.allclose(fresh,reused.logits,atol=1e-6,rtol=1e-5),maximum
    return dict(model='tiny random Qwen3, 2 layers, hidden32, seed42, CPU FP32',
                initial_tokens=len(initial), sampled_tokens=len(answer), inserted_tokens=len(inserted),
                appended_prefill_tokens=delta, max_absolute_logit_difference=maximum,
                full_prefix_ids_equal=True, equivalent=True,
                limitation='Mechanism check, not 8B GPU KV-tensor provenance or numerical equivalence')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('experiments/results/20261129_targeted60_l40s'))
    p.add_argument('--tasks',type=Path,default=Path('experiments/specs/targeted_semantic60/tasks.json'))
    p.add_argument('--tokenizer',default='Qwen/Qwen3-8B')
    p.add_argument('--revision',default='b968826d9c46dd6066d109eabc6255188de91218')
    args=p.parse_args()
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,revision=args.revision,local_files_only=True)
    result=audit(args.root,args.tasks,tokenizer)
    result['cpu_cache_check']=cpu_cache_check()
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
