"""CPU termination-refusing selectors for whole-document baseline masks.

No model weights or retries. Scope is whole-document completion, while the native
engine exposes individual holes. Budgets can come from the native certificate's
maximum document bytes + one EOS; they are generous token allowances with byte
fallback vocabularies, not equal model-work budgets across different interfaces.
"""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import time

from implementation.live_comparison import BaselineMask
from implementation.run_semantic_tasks import parse_json, exact_json
from implementation.schema_validation import validator_for
from implementation.tokenizer_bytes import byte_vocabulary


def terminating_transition(wire, token, token_bytes, eos):
    if token == eos:
        return True
    candidate = wire + token_bytes
    # Numeric/literal answers require EOS. A closed root JSON string/container
    # also marks a terminating transition; escaped or nested closes do not.
    stripped = candidate.strip()
    if not stripped or stripped[:1] not in (b'"', b'[', b'{'):
        return False
    if stripped[-1:] not in (b'"', b']', b'}'):
        return False
    try:
        json.loads(candidate)
        return True
    except (ValueError, UnicodeDecodeError):
        return False


def attempt(mask, schema, vocabulary, eos, budget, seed):
    import torch
    rng = random.Random(seed)
    tokens, trace, wire = [], [], b''
    start = time.perf_counter()
    row = dict(seed=seed, token_budget=budget, trace=trace)
    scores = torch.zeros((1, len(vocabulary)))
    try:
        for _ in range(budget):
            values = mask(scores, tokens)
            allowed = torch.isfinite(values[0]).nonzero().flatten().tolist()
            if not allowed:
                row['status'] = 'dead_end'
                break
            nonterminating = [t for t in allowed if not terminating_transition(wire,t,vocabulary[t],eos)]
            forced = not nonterminating
            token = (eos if eos in allowed else min(allowed)) if forced else rng.choice(nonterminating)
            trace.append(dict(token=token,actor='runtime' if forced else 'selector',
                              allowed_count=len(allowed), nonterminating_count=len(nonterminating)))
            tokens.append(token)
            if token == eos:
                # Consume the final EOS in the real matcher as well.
                if mask.engine.startswith('xgrammar'):
                    accepted = mask.matcher.accept_token(token)
                    if not accepted: raise RuntimeError('EOS_ACCEPT_FAILED')
                else:
                    mask.matcher.consume_token(token)
                    if mask.matcher.is_error(): raise RuntimeError(mask.matcher.get_error())
                row['status'] = 'completed'
                break
            wire += vocabulary[token]
        else:
            row['status'] = 'budget_exhaustion'
    except (RuntimeError, ValueError) as error:
        row.update(status='runtime_failure',detail=str(error))
    row.update(seconds=time.perf_counter()-start,generated_tokens=len(tokens),
               forced_tokens=sum(s['actor']=='runtime' for s in trace),wire_bytes=list(wire))
    try:
        row['wire'] = wire.decode('utf-8')
        value = parse_json(row['wire'])
        errors = [e.message for e in validator_for(schema).iter_errors(value)]
        row.update(parse_valid=True,schema_valid=not errors,validation_errors=errors)
        if row['status']=='completed':row['status']='invalid_output' if errors else 'valid_completion'
    except (ValueError, UnicodeDecodeError):
        row.update(parse_valid=False,schema_valid=False)
        if row['status']=='completed':row['status']='invalid_output'
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',type=Path,required=True)
    p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--certificates',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ids',nargs='*')
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--systems',nargs='+',default=['xgrammar','llguidance'])
    a=p.parse_args()
    import torch
    torch.set_num_threads(1)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    vocabulary,eos=byte_vocabulary(json.loads((a.tokenizer/'tokenizer.json').read_text()),
                                  json.loads((a.tokenizer/'tokenizer_config.json').read_text()))
    tasks=json.loads(a.tasks.read_text());tasks=tasks if isinstance(tasks,list) else tasks['tasks']
    if a.ids:tasks=[t for t in tasks if t['id'] in a.ids]
    certificates={r['id']:r['certificate'] for r in json.loads(a.certificates.read_text())['records'] if 'certificate' in r}
    result=dict(policy='termination-refusing-random-v1',model_inference=False,
                interface='whole-document',budget_policy='native-max-document-bytes-plus-EOS',
                tokenizer_path=str(a.tokenizer),tokenizer_sha256=hashlib.sha256((a.tokenizer/'tokenizer.json').read_bytes()).hexdigest(),
                tasks_sha256=hashlib.sha256(a.tasks.read_bytes()).hexdigest(),
                versions={p:importlib.metadata.version(p) for p in ['xgrammar','llguidance','transformers']},records=[])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for i,case in enumerate(tasks):
        if case['id'] not in certificates:raise ValueError('Missing certificate for '+case['id'])
        budget=certificates[case['id']]['max_document_bytes']+1
        for system in a.systems:
            print(f"[{i+1}/{len(tasks)}] {case['id']} {system} budget={budget}",flush=True)
            start=time.perf_counter()
            try:
                mask=BaselineMask(system,case['schema'],tokenizer,len(vocabulary))
                compile_seconds=time.perf_counter()-start
            except Exception as error:
                result['records'].append(dict(id=case['id'],system=system,status='compiler_rejection',detail=str(error),compile_seconds=time.perf_counter()-start))
                a.output.write_text(exact_json(result)+'\n')
                continue
            for seed in range(a.seeds):
                mask.reset()
                row=attempt(mask,case['schema'],vocabulary,eos,budget,seed)
                row.update(id=case['id'],system=system,compile_seconds=compile_seconds,warnings=mask.warnings)
                result['records'].append(row)
                a.output.write_text(exact_json(result)+'\n')
                print(' ',seed,row['status'],row['generated_tokens'],flush=True)
    print(dict(Counter((r['system'],r['status']) for r in result['records'])),flush=True)

if __name__=='__main__':main()
