"""Our native engine under the frozen headroom Session reasoning protocol.

Compilation precedes the runner's single Session.reason call. The runner owns
phase seeding, deadlines, model state, and mask-client lifetime. This adapter
never reasons, retries, truncates context, or imposes a separate hole token cap.
"""
from pathlib import Path
import tempfile
import time

from benchmarking.grammar_headroom.hole_prompt_templates import CODECS
from implementation.run_semantic_tasks import compile_schema, exact_json, parse_final, prompt_packet
from implementation.runtime_session import RuntimeSession
from implementation.schema_validation import validator_for

NUMERIC_PROFILE = dict(significant_digits=16, min_order=-12, max_order=12)
MAX_OUTPUT_BYTES = 32768


def prepare_ours(schema, instruction, task_id='headroom-replay'):
    """Compile once without schema-cache reuse; reject before model reasoning."""
    case = dict(id=task_id, schema=schema, task=instruction, source='',
                max_output_bytes=MAX_OUTPUT_BYTES, numeric_profile=dict(NUMERIC_PROFILE),
                generation_limits=dict(max_recursive_calls=128))
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'schema.json'
        path.write_text(exact_json(schema))
        compiled = compile_schema(path, MAX_OUTPUT_BYTES, case['numeric_profile'],
                                  case['generation_limits'], use_cache=False)
    return dict(case=case, compiled=compiled, compile_seconds=time.perf_counter()-started)


def hole_prompt(packet, reasoning):
    """Neutral deterministic hole prompt: no added brevity or minimum choices."""
    question = {
        'CHOICE': 'Choose one listed option for this position. Return its option index.',
        'PRESENCE': 'Choose whether this optional field should be included. Return its option index.',
        'COUNT': 'Choose the number of items at this position within the allowed range.',
        'VALUE': 'Supply the value at this position, not the surrounding document.',
    }[packet['breakpoint']]
    lines = ['Fill one hole in the JSON document. The deterministic engine supplies its structure.',
             'Follow the original request and reuse the prior reasoning. Return only the hole answer; do not repeat reasoning.',
             'Original request:\n' + packet['task'],
             'Prior reasoning:\n' + reasoning['text'],
             'Decision: ' + packet['target'],
             'Already decided: ' + exact_json(packet['committed']),
             'Local schema: ' + exact_json(packet['schema_constraints']['local']),
             'Generation limits: ' + exact_json(packet['generation_limits']),
             'Domain restrictions: ' + exact_json(packet.get('domain_restrictions', [])),
             'Question: ' + question]
    if packet.get('description'):
        lines.append('Description: ' + packet['description'])
    if 'options' in packet:
        lines.extend(str(i) + ': ' + exact_json(option['value'])
                     for i, option in enumerate(packet['options']))
    lines += ['Answer format: ' + CODECS[packet['response_codec']], 'Answer:']
    return '\n'.join(lines)


class SessionHoleEngine:
    """Adapt the existing 2-D callable mask to Session's in-place 1-D API."""
    def __init__(self, mask):
        self.inner = mask
        self.tokens = []

    def mask(self, logits):
        logits.copy_(self.inner(logits.unsqueeze(0), self.tokens)[0])

    def accept(self, token):
        # HoleMasks consumes accepted tokens on the next mask invocation, as
        # in live_comparison.Decoder. EOS ends the call; cancel frees its state.
        self.tokens.append(token)

    def close(self):
        if hasattr(self.inner, 'cancel'):
            self.inner.cancel()


def generate_ours(session, prepared, holes, reasoning, final_budget=4096, *, prompt_interface='full'):
    """Fill holes after one shared reasoning phase supplied by the runner.

    With an integer budget, every sampled final token, including each hole's
    EOS, consumes the shared budget. With final_budget=None there is no aggregate
    or artificial per-hole token cap; each mask uses the actual remaining model
    context capacity, and Session.generate receives None. Deterministic JSON bytes are measured separately, not model tokens.
    There is no hole-count limit: every successful hole consumes at least its
    EOS token. The compiler's 128 recursive-call limit is separate and unchanged.
    No Session.reason call occurs here. Session uses its unchanged sampling
    configuration and per-request context/deadline checks.
    """
    if final_budget is not None and final_budget < 1:
        raise ValueError('final_budget must be positive')
    if prompt_interface not in ('full', 'concise-v1'):
        raise ValueError('Unknown hole prompt interface')
    case, compiled = prepared['case'], prepared['compiled']
    if compiled['status'] != 'compiled':
        return dict(result=compiled, trace=[], compile_seconds=prepared['compile_seconds'],
                    generated_tokens=0, schema_valid=None, output='')
    remaining = final_budget
    generated_tokens = 0
    trace = []
    result = None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'artifact.json'
        path.write_text(exact_json(compiled['artifact']))
        with RuntimeSession(path) as runtime:
            while True:
                decision = runtime.receive()
                if decision['status'] != 'need_input':
                    result = decision
                    break
                if remaining == 0:
                    result = dict(status='error', code='DOCUMENT_TOKEN_LIMIT_EXCEEDED')
                    break
                hole_index = len(trace)
                packet = prompt_packet(case, decision, hole_index)
                if prompt_interface == 'full':
                    prompt = hole_prompt(packet, reasoning)
                    prompt_stats = dict(version='frozen-full-v1', prompt_characters=len(prompt),
                                        reasoning_policy='full', truncated=False)
                else:
                    from implementation.concise_hole_prompt import render_with_stats
                    prompt, prompt_stats = render_with_stats(packet, reasoning,
                        reasoning_policy='full', task_schema_policy='project_exact_witness',
                        allow_failure_frames=False, contract=compiled.get('prompt_contract'))
                ids = session.tokenizer.apply_chat_template(
                    [dict(role='user', content=prompt)], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False,
                    date_string='09 Nov 2026')
                prompt_stats['chat_template_input_tokens'] = len(ids)
                mask_budget = remaining
                if final_budget is None:
                    mask_budget = session.context - len(ids)
                    prompt_stats['available_context_tokens'] = max(0, mask_budget)
                    prompt_stats['mask_capacity_basis'] = 'actual_remaining_model_context'
                    if mask_budget <= 0:
                        result = dict(status='error', code='CONTEXT_LIMIT_EXCEEDED',
                                      message=f'{len(ids)} input tokens leave no generation slots in context {session.context}')
                        trace.append(dict(packet=packet, prompt=prompt, prompt_stats=prompt_stats,
                                          context_limit=True, model_call_started=False))
                        break
                mask, mask_kind = holes.make(decision, mask_budget, allow_semantic_failure=False)
                engine = SessionHoleEngine(mask)
                before = len(session.calls)
                try:
                    call = session.generate(ids, remaining, phase='final', engine=engine)
                except Exception:
                    # Session records partial output before raising deadlines,
                    # context or empty-mask errors. Preserve that charge and
                    # let the runner retain the original StopRequest status.
                    if len(session.calls) > before:
                        partial = session.calls[-1]
                        trace.append(dict(packet=packet, prompt=prompt, call=partial,
                                          mask_kind=mask_kind, partial=True))
                    raise
                finally:
                    if len(session.calls) > before:
                        session.calls[-1]['hole'] = dict(target=packet['target'],
                            kind=packet['breakpoint'], index=hole_index, prompt_stats=prompt_stats)
                    engine.close()
                used = len(call['output_ids'])
                generated_tokens += used
                if remaining is not None:
                    remaining -= used
                wire = session.tokenizer.decode(
                    call['output_ids'][:-1] if call['finish_reason'] == 'eos'
                    else call['output_ids'], skip_special_tokens=False)
                trace.append(dict(packet=packet, prompt=prompt, prompt_stats=prompt_stats, wire=wire,
                                  mask_kind=mask_kind, call=call))
                if call['finish_reason'] != 'eos':
                    code = ('DOCUMENT_TOKEN_LIMIT_EXCEEDED' if final_budget is not None
                            else 'CONTEXT_LIMIT_EXCEEDED' if call['finish_reason'] == 'context_limit'
                            else 'MODEL_OUTPUT_INCOMPLETE')
                    result = dict(status='error', code=code, message=call['finish_reason'])
                    break
                try:
                    answer = parse_final(wire)
                except (ValueError, TypeError) as error:
                    result = dict(status='error', code='MODEL_OUTPUT_INVALID', message=str(error))
                    break
                if decision.get('response_codec') in ('json_number_text', 'json_object_text', 'json_value_text'):
                    answer = wire
                runtime.send(answer)
    valid = validator_for(case['schema']).is_valid(result['value']) if result['status'] == 'success' else None
    if valid is False:
        raise AssertionError('SCHEMA_VIOLATING_SUCCESS')
    return dict(result=result, trace=trace, compile_seconds=prepared['compile_seconds'],
                generated_tokens=generated_tokens, schema_valid=valid,
                output=exact_json(result['value']) if result['status'] == 'success' else '',
                final_token_budget=final_budget, per_hole_token_cap=None,
                reasoning_shared=True, retries=0)
