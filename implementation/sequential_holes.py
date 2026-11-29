"""Sequential model conversation over native runtime decisions.

The serving Session owns token-prefix KV reuse. This adapter preserves message
history, never copies prior reasoning into a question, and never retries answers.
"""
from copy import deepcopy
from contextlib import contextmanager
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


def append_prompt_ids(tokenizer, messages, previous_ids=None, *, reasoning=False):
    """Append framing/new question without retokenizing the accepted prefix.

    Some templates remove an empty thinking preamble when an earlier assistant
    answer becomes history. Re-rendering all history then would crop valid KV.
    A marker on a private message copy locates only the suffix after that answer;
    the actual prior input and sampled answer tokens remain byte-for-byte intact.
    """
    options = dict(CHAT_TEMPLATE_OPTIONS, enable_thinking=reasoning)
    if previous_ids is None:
        return tokenizer.apply_chat_template(deepcopy(messages), tokenize=True,
                                              **options)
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
    rendered = tokenizer.apply_chat_template(marked, tokenize=False, **options)
    if not isinstance(rendered, str) or rendered.count(marker) != 1:
        raise ValueError('CHAT_TEMPLATE_BOUNDARY_NOT_PRESERVED')
    suffix = rendered.split(marker, 1)[1]
    if not suffix:
        raise ValueError('CHAT_TEMPLATE_MISSING_NEXT_TURN')
    return list(previous_ids) + tokenizer.encode(suffix, add_special_tokens=False)


def native_reasoning_boundary(tokenizer):
    """Reject unsupported tokenizers instead of pretending scratchpad text is native."""
    if not callable(getattr(tokenizer, 'convert_tokens_to_ids', None)):
        raise ValueError('NATIVE_REASONING_BOUNDARY_UNAVAILABLE')
    boundary = tokenizer.convert_tokens_to_ids('</think>')
    if (type(boundary) is not int or boundary < 0 or
            tokenizer.encode('</think>', add_special_tokens=False) != [boundary] or
            tokenizer.decode([boundary], skip_special_tokens=False) != '</think>'):
        raise ValueError('NATIVE_REASONING_BOUNDARY_UNAVAILABLE')
    return boundary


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


def prepare_strict(*args, **kwargs):
    # Keep frozen/legacy runs independent of strict preparation dependencies.
    from implementation.aot_masks import prepare_strict as prepare
    return prepare(*args, **kwargs)


@contextmanager
def runtime_plan(artifact, existing=None):
    if existing is not None:
        yield existing
    else:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'artifact.json'
            path.write_text(exact_json(artifact))
            yield path


def generate_sequential(session, prepared, holes, final_budget=4096, *,
                        mask_mode=2, measure_mass=True, strict=False, completion_policy=None,
                        reasoning=False, reasoning_budget=None, prepared_masks=None,
                        runtime_artifact=None, observer=None):
    """Consume one compiled document plan in one persistent conversation.

    Legacy mode retains its aggregate budget. Strict mode prepares every mask
    before generation and uses independent, certified hole allowances. Context
    exhaustion remains an operational error, not a reason to shrink those domains.
    Native reasoning is per hole, unmasked, and separate from the answer allowance.
    A None reasoning budget requires an unlimited-capable Session and remains
    bounded by its context and request deadline. No reasoning is copied into prompts.
    """
    if type(reasoning) is not bool:
        raise ValueError('reasoning must be a boolean')
    if reasoning_budget is not None and (type(reasoning_budget) is not int or reasoning_budget < 1):
        raise ValueError('reasoning_budget must be a positive integer or None')
    if not reasoning and reasoning_budget is not None:
        raise ValueError('reasoning_budget requires reasoning=True')
    boundary = native_reasoning_boundary(session.tokenizer) if reasoning else None
    if type(mask_mode) is not int or mask_mode not in (0, 1, 2):
        raise ValueError('mask_mode must be 0, 1, or 2')
    if final_budget is not None and (type(final_budget) is not int or final_budget < 1):
        raise ValueError('final_budget must be a positive integer or None')
    if strict and final_budget is not None:
        raise ValueError('Strict completion uses independent hole allowances; final_budget must be None')
    case, compiled = deepcopy(prepared['case']), prepared['compiled']
    contract = compiled.get('sequential_prompt_contract')
    if 'sequential_prompt_contract' in compiled and (not isinstance(contract, dict) or contract.get('version') != PROTOCOL):
        raise ValueError('UNSUPPORTED_SEQUENTIAL_PROMPT_CONTRACT')
    messages, trace = [], []
    generated_tokens = 0
    reasoning_tokens, answer_tokens = 0, 0
    reasoning_seconds, final_answer_seconds = 0.0, 0.0
    result = compiled
    remaining = final_budget
    previous_ids = None
    linked = prepared_masks
    if linked is not None:
        if not strict or not linked.sealed:
            raise ValueError('Prepared masks require sealed strict preparation')
        if (linked.manifest['mask_mode'] != mask_mode or
                linked.manifest['measure_mass'] != measure_mass):
            raise ValueError('Prepared mask configuration mismatch')
        import hashlib
        if linked.manifest['source_artifact_sha256'] != hashlib.sha256(exact_json(compiled['artifact']).encode()).hexdigest():
            raise ValueError('Prepared mask artifact mismatch')
        case['max_output_bytes'] = linked.artifact['max_output_bytes']
    if strict and compiled['status'] == 'compiled' and linked is None:
        try:
            linked = prepare_strict(compiled, holes, policy=completion_policy,
                                    mask_mode=mask_mode, measure_mass=measure_mass)
            case['max_output_bytes'] = linked.artifact['max_output_bytes']
        except ValueError as error:
            result = dict(status='error', code=getattr(error, 'code', 'COMPLETION_UNCERTIFIED'),
                          message=str(error), phase='strict_preparation')
            if hasattr(error, 'path'):
                result['path'] = error.path
    if compiled['status'] == 'compiled' and result['status'] == 'compiled':
        with runtime_plan(linked.artifact if linked is not None else compiled['artifact'],
                          runtime_artifact) as artifact:
            options = {} if observer is None else {'on_ready':lambda:observer('generator_ready')}
            with RuntimeSession(artifact, **options) as runtime:
                context = initial_context(case)
                while True:
                    decision = runtime.receive()
                    if decision['status'] != 'need_input':
                        result = decision
                        if strict and mask_mode == 2 and decision.get('code') in (
                                'MODEL_OUTPUT_INVALID', 'INVARIANT_VIOLATION', 'INTERNAL_ERROR'):
                            result = dict(decision, code='COMPLETION_INVARIANT_VIOLATION',
                                          original_code=decision['code'])
                        break
                    if remaining == 0:
                        result = dict(status='error', code='DOCUMENT_TOKEN_LIMIT_EXCEEDED')
                        break
                    packet = prompt_packet(case, decision, len(trace))
                    packet['runtime_decision'] = decision
                    question = render_hole(packet)
                    content = context + '\n\n' + question if not messages else question
                    messages.append(dict(role='user', content=content))
                    ids = append_prompt_ids(session.tokenizer, messages, previous_ids, reasoning=reasoning)
                    capacity = session.context - len(ids)
                    stats = dict(version=PROTOCOL, input_tokens=len(ids),
                                 available_context_tokens=max(0, capacity),
                                 cached_prefix_tokens=common_prefix_length(ids, getattr(session, 'ids', [])),
                                 message_count=len(messages), reasoning_policy='native_per_hole' if reasoning else 'no_initial_reasoning')
                    entry = dict(packet=packet, prompt=content, prompt_stats=stats,
                                 mask_mode=mask_mode, model_call_started=False)
                    trace.append(entry)
                    if capacity <= 0:
                        result = dict(status='error', code='CONTEXT_LIMIT_EXCEEDED',
                                      message=f'{len(ids)} input tokens leave no generation capacity')
                        break
                    hole_budget = linked.token_allowance(decision) if linked is not None else remaining
                    if linked is not None and (type(hole_budget) is not int or hole_budget <= 0):
                        raise RuntimeError('COMPLETION_INVARIANT_VIOLATION: invalid certified hole allowance')
                    mask_budget = hole_budget if linked is not None else (
                        capacity if remaining is None else min(capacity, remaining))
                    entry['hole_token_allowance'] = hole_budget
                    if reasoning:
                        entry['reasoning_token_allowance'] = reasoning_budget
                        entry['reasoning_call_started'] = True
                        reasoning_call = session.generate(ids, reasoning_budget, phase='reasoning',
                                                          engine=None, boundary=boundary)
                        entry['reasoning_call'] = reasoning_call
                        reason_ids = list(reasoning_call['output_ids'])
                        reasoning_tokens += len(reason_ids)
                        generated_tokens += len(reason_ids)
                        reasoning_seconds += reasoning_call.get('seconds', 0.0)
                        if (reasoning_call['finish_reason'] != 'reasoning_boundary' or
                                not reason_ids or reason_ids[-1] != boundary):
                            result = dict(status='error', code='REASONING_INCOMPLETE',
                                          message=reasoning_call['finish_reason'])
                            break
                        # Preserve sampled reasoning tokens and native boundary verbatim.
                        # No scratchpad text is copied into the final question/history.
                        ids = list(ids) + reason_ids
                        capacity = session.context - len(ids)
                        stats['final_input_tokens'] = len(ids)
                        stats['available_context_tokens_after_reasoning'] = max(0, capacity)
                        if capacity <= 0:
                            result = dict(status='error', code='CONTEXT_LIMIT_EXCEEDED',
                                          message='Reasoning left no final-answer context capacity')
                            break
                        if linked is None:
                            mask_budget = capacity if remaining is None else min(capacity, remaining)
                    config = getattr(session, 'config', {})
                    temperature = config.get('temperature', 1.0) if config.get('do_sample', True) else 0.0
                    try:
                        engine = (linked.make_engine(decision, mask_mode, temperature=temperature,
                                                     measure=measure_mass) if linked is not None else
                                  make_engine(holes, decision, mask_budget, mask_mode,
                                              temperature=temperature, measure=measure_mass))
                    except ValueError as error:
                        if strict or str(error) != 'FULL_HOLE_MASK_UNAVAILABLE':
                            raise
                        result = dict(status='error', code='FULL_HOLE_MASK_UNAVAILABLE',
                                      message='Exact full-domain masking is unavailable for this hole.')
                        entry['mask_setup_error'] = result['code']
                        break
                    if strict and mask_mode == 2:
                        from implementation.completion_control import CompletionControl
                        engine.completion_control = CompletionControl(
                            holes.vocabulary_bytes, holes.eos_id, decision)
                    entry['mask_kind'] = engine.kind
                    before = len(session.calls)
                    work_before = dict(getattr(session, 'counters', {}))
                    try:
                        entry['model_call_started'] = True
                        call = session.generate(ids, hole_budget, phase='final', engine=engine)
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
                    answer_tokens += used
                    final_answer_seconds += call.get('seconds', 0.0)
                    if remaining is not None and not strict:
                        remaining -= used
                    complete = call['finish_reason'] == 'eos'
                    wire = session.tokenizer.decode(call['output_ids'][:-1] if complete
                                                    else call['output_ids'], skip_special_tokens=False)
                    entry['wire'] = wire
                    if not complete:
                        code = ('CONTEXT_LIMIT_EXCEEDED' if call['finish_reason'] == 'context_limit'
                                else 'COMPLETION_INVARIANT_VIOLATION' if strict and mask_mode == 2
                                else 'HOLE_TOKEN_LIMIT_EXCEEDED' if strict
                                else 'DOCUMENT_TOKEN_LIMIT_EXCEEDED' if remaining == 0
                                else 'MODEL_OUTPUT_INCOMPLETE')
                        result = dict(status='error', code=code, message=call['finish_reason'])
                        break
                    try:
                        answer = parse_json(wire)
                    except (ValueError, TypeError) as error:
                        result = dict(status='error',
                                      code='COMPLETION_INVARIANT_VIOLATION' if strict and mask_mode == 2
                                      else 'MODEL_OUTPUT_INVALID', message=str(error))
                        break
                    messages.append(dict(role='assistant', content=wire))
                    previous_ids = list(ids) + list(call['output_ids'][:-1])
                    if decision.get('response_codec') in ('json_number_text', 'json_object_text', 'json_value_text'):
                        answer = wire
                    # Native runtime checks domain membership before advancing.
                    # A weak-mask answer is never coerced, repaired or retried.
                    runtime.send(answer)
    if observer is not None:
        observer('generation_done')
        observer('validation_start')
    valid = validator_for(case['schema']).is_valid(result['value']) if result['status'] == 'success' else None
    if observer is not None:
        observer('validation_done')
    if valid is False:
        raise AssertionError('SCHEMA_VIOLATING_SUCCESS')
    return dict(result=result, trace=trace, messages=messages, protocol=PROTOCOL,
                mask_mode=mask_mode, measure_mask_mass=measure_mass,
                mask_metrics=aggregate_mask_metrics(trace),
                compile_seconds=prepared['compile_seconds'], generated_tokens=generated_tokens,
                schema_valid=valid, output=exact_json(result['value']) if result['status'] == 'success' else '',
                final_token_budget=final_budget, per_hole_token_cap='certified-per-hole' if strict else None,
                strict_preparation=strict, completion_manifest=linked.manifest if linked is not None else None,
                completion_guarantee='schema-level-bounded-v1' if linked is not None and mask_mode == 2 else None,
                reasoning_shared=False, reasoning_enabled=reasoning,
                reasoning_token_budget=reasoning_budget, reasoning_tokens=reasoning_tokens,
                answer_tokens=answer_tokens, reasoning_seconds=reasoning_seconds,
                final_answer_seconds=final_answer_seconds, retries=0)
