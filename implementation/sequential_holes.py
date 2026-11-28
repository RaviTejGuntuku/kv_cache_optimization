"""Sequential model conversation over native runtime decisions.

The serving Session owns token-prefix KV reuse. This adapter preserves message
history, never copies prior reasoning into a question, and never retries answers.
"""
from copy import deepcopy
from pathlib import Path
import tempfile

from implementation.run_semantic_tasks import exact_json, parse_json, prompt_packet
from implementation.runtime_session import RuntimeSession
from implementation.schema_validation import validator_for
from implementation.sequential_prompt import initial_context, render_hole
from implementation.mask_modes import make_engine

PROTOCOL = 'sequential-holes-v1'
CHAT_TEMPLATE_OPTIONS = dict(add_generation_prompt=True, enable_thinking=False,
                             date_string='09 Nov 2026')


def append_prompt_ids(tokenizer, messages, previous_ids=None):
    """Append framing/new question without retokenizing the accepted prefix.

    Some templates remove an empty thinking preamble when an earlier assistant
    answer becomes history. Re-rendering all history then would crop valid KV.
    A marker on a private message copy locates only the suffix after that answer;
    the actual prior input and sampled answer tokens remain byte-for-byte intact.
    """
    if previous_ids is None:
        return tokenizer.apply_chat_template(deepcopy(messages), tokenize=True,
                                              **CHAT_TEMPLATE_OPTIONS)
    if len(messages) < 3 or messages[-2]['role'] != 'assistant' or messages[-1]['role'] != 'user':
        raise ValueError('INVALID_SEQUENTIAL_MESSAGE_ORDER')
    index = 0
    while True:
        marker = f'__SEQUENTIAL_HOLE_BOUNDARY_{index}__'
        if all(marker not in message['content'] for message in messages):
            break
        index += 1
    marked = deepcopy(messages)
    marked[-2]['content'] += marker
    rendered = tokenizer.apply_chat_template(marked, tokenize=False, **CHAT_TEMPLATE_OPTIONS)
    if not isinstance(rendered, str) or rendered.count(marker) != 1:
        raise ValueError('CHAT_TEMPLATE_BOUNDARY_NOT_PRESERVED')
    suffix = rendered.split(marker, 1)[1]
    if not suffix:
        raise ValueError('CHAT_TEMPLATE_MISSING_NEXT_TURN')
    return list(previous_ids) + tokenizer.encode(suffix, add_special_tokens=False)


def common_prefix_length(left, right):
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def aggregate_mask_metrics(trace):
    """Summarize actual sampled-step diagnostics, not prefill or failed setup."""
    rows = [entry['mask_metrics'] for entry in trace if 'mask_metrics' in entry]
    steps = sum(row.get('steps', 0) for row in rows)
    total = sum(row.get('removed_mass_sum', 0.0) for row in rows)
    result = dict(steps=steps, removed_mass_sum=total,
                  removed_mass_mean=total / steps if steps else 0.0,
                  removed_mass_max=max((row.get('removed_mass_max', 0.0) for row in rows), default=0.0),
                  argmax_blocked_steps=sum(row.get('argmax_blocked_steps', 0) for row in rows))
    for key in ('syntax_removed_mass_sum', 'additional_constraint_mass_sum'):
        if any(key in row for row in rows):
            result[key] = sum(row.get(key, 0.0) for row in rows)
    return result


def generate_sequential(session, prepared, holes, final_budget=4096, *,
                        mask_mode=2, measure_mass=True):
    """Consume one compiled document plan in one persistent conversation.

    A finite budget is shared across all hole answers, including EOS. None removes
    the artificial aggregate cap but not model context or declared schema limits.
    The caller must supply an unlimited-capable Session when passing None.
    """
    if type(mask_mode) is not int or mask_mode not in (0, 1, 2):
        raise ValueError('mask_mode must be 0, 1, or 2')
    if final_budget is not None and (type(final_budget) is not int or final_budget < 1):
        raise ValueError('final_budget must be a positive integer or None')
    case, compiled = prepared['case'], prepared['compiled']
    contract = compiled.get('sequential_prompt_contract')
    if 'sequential_prompt_contract' in compiled and (not isinstance(contract, dict) or contract.get('version') != PROTOCOL):
        raise ValueError('UNSUPPORTED_SEQUENTIAL_PROMPT_CONTRACT')
    messages, trace = [], []
    generated_tokens = 0
    result = compiled
    remaining = final_budget
    previous_ids = None
    if compiled['status'] == 'compiled':
        context = initial_context(case)
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / 'artifact.json'
            artifact.write_text(exact_json(compiled['artifact']))
            with RuntimeSession(artifact) as runtime:
                while True:
                    decision = runtime.receive()
                    if decision['status'] != 'need_input':
                        result = decision
                        break
                    if remaining == 0:
                        result = dict(status='error', code='DOCUMENT_TOKEN_LIMIT_EXCEEDED')
                        break
                    packet = prompt_packet(case, decision, len(trace))
                    packet['runtime_decision'] = decision
                    question = render_hole(packet)
                    content = context + '\n\n' + question if not messages else question
                    messages.append(dict(role='user', content=content))
                    ids = append_prompt_ids(session.tokenizer, messages, previous_ids)
                    capacity = session.context - len(ids)
                    stats = dict(version=PROTOCOL, input_tokens=len(ids),
                                 available_context_tokens=max(0, capacity),
                                 cached_prefix_tokens=common_prefix_length(ids, getattr(session, 'ids', [])),
                                 message_count=len(messages), reasoning_policy='no_initial_reasoning')
                    entry = dict(packet=packet, prompt=content, prompt_stats=stats,
                                 mask_mode=mask_mode, model_call_started=False)
                    trace.append(entry)
                    if capacity <= 0:
                        result = dict(status='error', code='CONTEXT_LIMIT_EXCEEDED',
                                      message=f'{len(ids)} input tokens leave no generation capacity')
                        break
                    mask_budget = capacity if remaining is None else min(capacity, remaining)
                    config = getattr(session, 'config', {})
                    temperature = config.get('temperature', 1.0) if config.get('do_sample', True) else 0.0
                    try:
                        engine = make_engine(holes, decision, mask_budget, mask_mode,
                                             temperature=temperature, measure=measure_mass)
                    except ValueError as error:
                        if str(error) != 'FULL_HOLE_MASK_UNAVAILABLE':
                            raise
                        result = dict(status='error', code='FULL_HOLE_MASK_UNAVAILABLE',
                                      message='Exact full-domain masking is unavailable for this hole.')
                        entry['mask_setup_error'] = result['code']
                        break
                    entry['mask_kind'] = engine.kind
                    before = len(session.calls)
                    work_before = dict(getattr(session, 'counters', {}))
                    try:
                        entry['model_call_started'] = True
                        call = session.generate(ids, remaining, phase='final', engine=engine)
                    except BaseException:
                        entry['partial'] = True
                        raise
                    finally:
                        entry['mask_metrics'] = deepcopy(engine.metrics)
                        entry['work'] = {key: value - work_before.get(key, 0)
                                         for key, value in getattr(session, 'counters', {}).items()}
                        if len(session.calls) > before:
                            last = session.calls[-1]
                            last['hole'] = dict(target=packet['target'], kind=packet['breakpoint'],
                                                index=len(trace)-1, prompt_stats=stats,
                                                protocol=PROTOCOL, mask_mode=mask_mode)
                            last['mask_metrics'] = entry['mask_metrics']
                            last['conversation_messages'] = deepcopy(messages)
                            entry['call'] = last
                        engine.close()
                    used = len(call['output_ids'])
                    generated_tokens += used
                    if remaining is not None:
                        remaining -= used
                    complete = call['finish_reason'] == 'eos'
                    wire = session.tokenizer.decode(call['output_ids'][:-1] if complete
                                                    else call['output_ids'], skip_special_tokens=False)
                    entry['wire'] = wire
                    if not complete:
                        code = ('CONTEXT_LIMIT_EXCEEDED' if call['finish_reason'] == 'context_limit'
                                else 'DOCUMENT_TOKEN_LIMIT_EXCEEDED' if remaining == 0
                                else 'MODEL_OUTPUT_INCOMPLETE')
                        result = dict(status='error', code=code, message=call['finish_reason'])
                        break
                    try:
                        answer = parse_json(wire)
                    except (ValueError, TypeError) as error:
                        result = dict(status='error', code='MODEL_OUTPUT_INVALID', message=str(error))
                        break
                    messages.append(dict(role='assistant', content=wire))
                    previous_ids = list(ids) + list(call['output_ids'][:-1])
                    if decision.get('response_codec') in ('json_number_text', 'json_object_text', 'json_value_text'):
                        answer = wire
                    # Native runtime checks domain membership before advancing.
                    # A weak-mask answer is never coerced, repaired or retried.
                    runtime.send(answer)
    valid = validator_for(case['schema']).is_valid(result['value']) if result['status'] == 'success' else None
    if valid is False:
        raise AssertionError('SCHEMA_VIOLATING_SUCCESS')
    return dict(result=result, trace=trace, messages=messages, protocol=PROTOCOL,
                mask_mode=mask_mode, measure_mask_mass=measure_mass,
                mask_metrics=aggregate_mask_metrics(trace),
                compile_seconds=prepared['compile_seconds'], generated_tokens=generated_tokens,
                schema_valid=valid, output=exact_json(result['value']) if result['status'] == 'success' else '',
                final_token_budget=final_budget, per_hole_token_cap=None,
                reasoning_shared=False, retries=0)
