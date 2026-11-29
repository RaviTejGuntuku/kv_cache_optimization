"""Resume saved incomplete requests without a token budget; retain wall/context stops."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import time
import traceback


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2)+'\n')
    os.replace(temporary, path)


def continuation_seed(attempt, phase):
    return int(hashlib.sha256((attempt+':continuation-v1:'+phase).encode()).hexdigest()[:15], 16)


def originals(source):
    seals = dict(line.split('  ', 1)[::-1] for line in (source/'SHA256SUMS').read_text().splitlines())
    rows = []
    for path in sorted((source/'raw').glob('*/final.json')):
        row = json.loads(path.read_text())
        if row['status'] not in ('incomplete', 'reasoning_incomplete'):
            continue
        if sha(path) != seals[str(path.relative_to(source))]:
            raise ValueError('Source checksum mismatch: '+str(path))
        rows.append((row, sha(path)))
    return rows


def final_prompt(tokenizer, original, reason_ids):
    call = original['calls'][0]
    if original['model'].startswith('Qwen/'):
        return call['input_ids']+reason_ids
    reasoning = tokenizer.decode(reason_ids[:-1], skip_special_tokens=False)
    prompt = ('This turn is planning only. Analyze the task and its schema. Do not produce the final JSON yet.\n'
              +original['prompt']+'\nReturn only your reasoning now; the final answer will be requested next.')
    messages = [dict(role='user', content=prompt), dict(role='assistant', content=reasoning),
                dict(role='user', content='Prior reasoning (reuse, do not repeat):\n'+reasoning+
                     '\nNow return only the complete JSON instance for the original schema. No Markdown or explanation.')]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          enable_thinking=False, date_string='09 Nov 2026')


def generate(session, prefix, output, phase, seed, result, checkpoint, engine=None, boundary=None):
    from .structured_generation_session import sample, seed_phase
    seed_phase(seed)
    call = dict(phase=phase, input_ids=prefix, output_ids=output, finish_reason=None,
                continuation_seed=seed, started_at=time.time())
    result['calls'].append(call)
    write(checkpoint, result)
    session.prefix(prefix)
    last_progress = time.monotonic()
    while True:
        session.check(len(session.ids)+1)
        logits = session.logits.clone()
        if engine is not None:
            engine.mask(logits)
        token = sample(logits, session.config)
        output.append(token)
        if engine is not None:
            engine.accept(token)
        if token == boundary:
            call['finish_reason'] = 'reasoning_boundary'
            break
        if token in session.eos:
            call['finish_reason'] = 'eos'
            break
        if time.monotonic()-last_progress >= 10:
            call['elapsed_seconds'] = time.time()-call['started_at']
            write(checkpoint, result)
            print(json.dumps(dict(event='progress', attempt=result['attempt_id'], phase=phase,
                                  added_tokens=len(output), seconds=round(call['elapsed_seconds'], 1))), flush=True)
            last_progress = time.monotonic()
        session.forward([token])
    call['elapsed_seconds'] = time.time()-call['started_at']
    return call


def resume(model, tokenizer, original, source_sha, timeout, destination, *, pod_id=None):
    import torch
    from .structured_generation_session import Session, XGrammarEngine, LLGuidanceEngine, StopRequest
    checkpoint = destination/'checkpoint.json'
    start = time.monotonic()
    result = dict(attempt_id=original['attempt_id'], model=original['model'], revision=original['revision'],
                  task_id=original['task_id'], system=original['system'], original_status=original['status'],
                  source_sha256=source_sha, timeout_seconds=timeout, token_limit=None, started_at=time.time(),
                  calls=[], output='', stop_reason=None, pod_id=pod_id, job_id=os.environ.get('SLURM_JOB_ID'),
                  gpu=torch.cuda.get_device_name(),
                  effective_generation_config=original['effective_generation_config'],
                  rng_contract='New recorded phase seeds; original RNG state was not saved; GPU platform differs.',
                  original_prefix_tokens=len(original['calls'][-1]['input_ids'])+len(original['calls'][-1]['output_ids']))
    session = Session(model, tokenizer, original['model'], start+timeout)
    session.config = original['effective_generation_config'].copy()
    eos = session.config['eos_token_id']
    session.eos = set(eos if isinstance(eos, list) else [eos])
    generated = dict(reasoning=[], final=[])
    final_started = original['status']=='incomplete'
    original_final = original['calls'][-1]['output_ids'] if final_started else []
    engine = None

    def alarm(*_):
        raise StopRequest('incomplete', 'continuation_wall_timeout')

    old_handler = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        if original['system']=='xgrammar':
            engine = XGrammarEngine(original['normalized_schema'], tokenizer, model.config.vocab_size, session.eos)
        elif original['system']=='llguidance':
            engine = LLGuidanceEngine(original['normalized_schema'], tokenizer, model.config.vocab_size,
                                     session.eos, relaxed=False)
        if not final_started:
            previous = original['calls'][-1]
            boundary = 151668 if original['model'].startswith('Qwen/') else None
            call = generate(session, previous['input_ids']+previous['output_ids'], generated['reasoning'],
                            'reasoning', continuation_seed(original['attempt_id'], 'reasoning'), result, checkpoint,
                            boundary=boundary)
            wanted = 'reasoning_boundary' if boundary is not None else 'eos'
            if call['finish_reason'] != wanted:
                raise StopRequest('reasoning_incomplete', 'unexpected_reasoning_stop')
            prefix = final_prompt(tokenizer, original, previous['output_ids']+generated['reasoning'])
            final_started = True
        else:
            previous = original['calls'][-1]
            prefix = previous['input_ids']+previous['output_ids']
            if engine is not None:
                for token in previous['output_ids']:
                    engine.accept(token)
        call = generate(session, prefix, generated['final'], 'final',
                        continuation_seed(original['attempt_id'], 'final'), result, checkpoint, engine=engine)
        result['stop_reason'] = call['finish_reason']
    except StopRequest as exc:
        result['stop_reason'] = ('continuation_wall_timeout' if time.monotonic() >= start+timeout-.1 else str(exc))
        result['stop_status'] = exc.status
        if exc.status in ('runtime_failure','unsupported_schema'):
            result.update(stop_reason='runtime_failure', error=str(exc))
    except Exception as exc:
        result.update(stop_reason='runtime_failure', error=str(exc), traceback=traceback.format_exc())
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        combined = original_final+generated['final']
        if combined and combined[-1] in session.eos:
            combined = combined[:-1]
        result.update(output=tokenizer.decode(combined, skip_special_tokens=False), final_started=final_started,
                      additional_reasoning_tokens=len(generated['reasoning']), additional_final_tokens=len(generated['final']),
                      elapsed_seconds=time.monotonic()-start, finished_at=time.time(),
                      model_context_limit=model.config.max_position_embeddings)
        if result['calls'] and result['calls'][-1]['finish_reason'] is None:
            result['calls'][-1]['finish_reason'] = result['stop_reason']
        write(destination/'final.json', result)
        write(checkpoint, result)
        session.cache = None
        del session, engine
        gc.collect()
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--platform', choices=['vista','runpod'], default='vista')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--worker-index', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--attempt-id', action='append')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    rows = originals(args.source)
    selected = [(r, seal) for i, (r, seal) in enumerate(rows) if i % args.workers==args.worker_index
                and (not args.attempt_id or r['attempt_id'] in args.attempt_id)]
    if args.dry_run:
        print(json.dumps(dict(selected=len(selected), total=len(rows), timeout=args.timeout, token_limit=None,
                              attempts=[r['attempt_id'] for r, _ in selected]), indent=2))
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable')
    if args.platform=='vista':
        if not os.environ.get('SLURM_JOB_ID') or 'GH200' not in torch.cuda.get_device_name():
            raise RuntimeError('Requires an authorized Vista GH200 allocation')
    elif not os.environ.get('RUNPOD_POD_ID'):
        raise RuntimeError('Requires the approved guarded RunPod session')
    for package, version in [('transformers','4.57.1'),('xgrammar','0.2.8'),('llguidance','1.9.1'),('jsonschema','4.25.1')]:
        if importlib.metadata.version(package)!=version:
            raise RuntimeError('Pinned dependency mismatch: '+package)
    torch.set_num_threads(8)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(source=args.source.name, timeout_seconds=args.timeout, token_limit=None,
                    worker_index=args.worker_index, workers=args.workers, started_at=time.time(),
                    pod_id=os.environ.get('RUNPOD_POD_ID'), job_id=os.environ.get('SLURM_JOB_ID'),
                    platform=args.platform, gpu=torch.cuda.get_device_name(),
                    packages={p:importlib.metadata.version(p) for p in ['torch','transformers','xgrammar','llguidance','jsonschema']},
                    planned_attempts=[r['attempt_id'] for r, _ in selected], code_sha256=sha(__file__),
                    original_rng_state_available=False)
    write(args.output/'manifest.json', manifest)
    for model_id in dict.fromkeys(r['model'] for r, _ in selected):
        own = [(r, seal) for r, seal in selected if r['model']==model_id
               and not (args.output/'raw'/r['attempt_id']/'final.json').exists()]
        if not own:
            continue
        revision = own[0][0]['revision']
        print('STAGE load', model_id, revision, flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16,
                    attn_implementation='sdpa', low_cpu_mem_usage=True, device_map={'':'cuda:0'}).eval()
        with torch.inference_mode():
            for original, seal in own:
                print('CASE_START', original['attempt_id'], original['task_id'], original['system'], flush=True)
                row = resume(model, tokenizer, original, seal, args.timeout,
                             args.output/'raw'/original['attempt_id'], pod_id=os.environ.get('RUNPOD_POD_ID'))
                print('CASE_DONE', row['attempt_id'], row['stop_reason'], row['additional_reasoning_tokens'],
                      row['additional_final_tokens'], flush=True)
                if row['stop_reason']=='runtime_failure':
                    raise RuntimeError('Continuation runtime failure; artifact preserved')
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    manifest['finished_at'] = time.time()
    write(args.output/'manifest.json', manifest)


if __name__=='__main__':
    main()
