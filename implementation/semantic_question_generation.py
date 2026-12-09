"""One-shot semantic questions over the native deterministic document executor.

Atomic optional values and scalar lists use a LOCAL constructor frontier. Other
holes keep the existing prepared scalar masks. Neither path regenerates a document
or retries an answer. This is an explicitly versioned experimental interface.
"""
from copy import deepcopy
import hashlib
import time

from implementation.mask_modes import MaskEngine
from implementation.runtime_session import RuntimeSession
from implementation.run_semantic_tasks import exact_json, parse_json
from implementation.schema_validation import validator_for
from implementation.sequential_holes import append_prompt_ids, common_prefix_length, aggregate_mask_metrics
from implementation.semantic_question_prompt import build_context, render_question, acknowledge_choice, Kind
from implementation.semantic_question_lowering import OptionRegistry, lower_decision

PROTOCOL = 'semantic-questions-v1'


class LocalAnswerEngine:
    """Native mask protocol for one answer; EOS commits and returns the next event."""
    kind = 'native_local_constructor'

    def __init__(self, runtime, vocabulary, eos_ids, *, temperature, measure, max_tokens=None):
        self.runtime, self.vocabulary, self.eos = runtime, vocabulary, set(eos_ids)
        self.temperature, self.measure = temperature, measure
        self.steps, self.wire = [], bytearray()
        self.next_event = None
        self.closed = False
        self.remaining_tokens=max_tokens

    def mask(self, logits):
        import torch
        self.runtime.send({'op': 'mask', 'mask_encoding': 'bitset_hex_lsb'})
        response = self.runtime.receive()
        if response.get('status') != 'stream_mask':
            raise RuntimeError('LOCAL_MASK_FAILED: ' + exact_json(response))
        if self.remaining_tokens is not None and response.get('remaining_tokens') != self.remaining_tokens:
            raise RuntimeError(f"LOCAL_TOKEN_BUDGET_MISMATCH: native={response.get('remaining_tokens')} python={self.remaining_tokens}")
        # The native mask already lives on the host. Compute its diagnostics
        # there before uploading, rather than downloading it again for hashing.
        if 'allowed_bitset_hex' in response:
            import numpy as np
            size = response['vocabulary_size']
            packed = bytes.fromhex(response['allowed_bitset_hex'])
            if size != logits.numel() or len(packed) != (size + 7) // 8:
                raise RuntimeError('LOCAL_MASK_INVALID_VOCABULARY_OR_EMPTY')
            bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder='little', count=size)
            host_allowed = torch.from_numpy(bits.view(np.bool_))
        else:
            # Older frozen runtimes ignore the requested encoding.
            host_allowed = torch.tensor(response['allowed'], dtype=torch.bool, device='cpu')
        for token in self.eos:
            host_allowed[token] = response['can_finish']
        allowed_tokens = int(host_allowed.sum())
        if host_allowed.numel() != logits.numel() or not allowed_tokens:
            raise RuntimeError('LOCAL_MASK_INVALID_VOCABULARY_OR_EMPTY')
        argmax_token = int(logits.argmax())
        row = dict(argmax_token=argmax_token,
                   argmax_blocked=not bool(host_allowed[argmax_token]),
                   allowed_tokens=allowed_tokens, prefix_bytes=len(self.wire),
                   eos_allowed=any(bool(host_allowed[t]) for t in self.eos),
                   mask_sha256=hashlib.sha256(host_allowed.numpy().tobytes()).hexdigest())
        allowed = host_allowed.to(device=logits.device)
        if self.measure:
            probabilities = torch.softmax(logits.float() / (self.temperature or 1.), dim=-1)
            if not bool(torch.isfinite(probabilities).all()):
                raise RuntimeError('NONFINITE_PREMASK_DISTRIBUTION')
            row['removed_mass'] = float(probabilities[~allowed].sum())
        self.steps.append(row)
        logits.masked_fill_(~allowed, -float('inf'))

    def accept(self, token):
        self.steps[-1]['token'] = token
        if self.remaining_tokens is not None:
            if self.remaining_tokens<1:raise RuntimeError('LOCAL_TOKEN_BUDGET_EXHAUSTED')
            self.remaining_tokens-=1
        if token in self.eos:
            self.runtime.send({'op': 'finish'})
            self.next_event = self.runtime.receive()
        else:
            piece = self.vocabulary[token]
            self.runtime.send({'op': 'accept', 'bytes': list(piece), 'token_id':int(token)})
            response = self.runtime.receive()
            if response.get('status') != 'need_local_input':
                raise RuntimeError('LOCAL_ACCEPT_FAILED: ' + exact_json(response))
            self.wire.extend(piece)
            if bytes(response['prefix_bytes']) != self.wire:
                raise RuntimeError('LOCAL_ANSWER_PREFIX_MISMATCH')

    @property
    def metrics(self):
        masses = [s['removed_mass'] for s in self.steps if 'removed_mass' in s]
        return dict(mask_mode=2, mask_kind=self.kind, enabled=self.measure,
                    distribution='temperature_before_mask_and_top_k_top_p' if self.temperature else 'raw_logit_softmax_for_greedy',
                    steps=len(self.steps), removed_mass_sum=sum(masses),
                    removed_mass_mean=sum(masses)/len(masses) if masses else 0.,
                    removed_mass_max=max(masses, default=0.),
                    argmax_blocked_steps=sum(s['argmax_blocked'] for s in self.steps),
                    per_step=deepcopy(self.steps))

    def close(self):
        self.closed = True


def generate_semantic_questions(session, prepared, holes, linked, artifact_path, *,
                                measure_mass=True, observer=None, schema_context='include', template_bundle=None,
                                context_mode=None, _preserved_envelope=None, _local_vocabulary=None):
    """Reasoning off, fresh document context, exact answer tokens retained in KV."""
    if session.ids or session.calls or getattr(session, 'cache', None) is not None:
        raise ValueError('FRESH_MODEL_SESSION_REQUIRED')
    case = prepared['case']
    token_policy=getattr(linked,'token_policy',None)
    if token_policy and context_mode!='preserve':
        raise ValueError('TOKEN_POLICY_REQUIRES_PRESERVED_CONTEXT_ADMISSION')
    context_metadata = {}
    from implementation.prompt_model_catalog import adapt_context, chat_policy
    model_id = getattr(session, 'model_id', '')
    context_metadata['chat_policy'] = chat_policy(model_id)
    context_metadata['local_constraint_rendering'] = 'english' if schema_context == 'omit' else 'schema_json'
    observe = observer or (lambda _: None)
    admission = None
    if context_mode == 'preserve':
        from implementation.preserved_context_admission import PreservedPromptAdmission
        observe('context_admission_start')
        admission = PreservedPromptAdmission(linked.artifact, linked.manifest['semantic_index_capacity'],
            case, session.tokenizer, session.context, model_id=model_id,
            schema_context=schema_context, template_bundle=template_bundle, _envelope=_preserved_envelope)
        observe('context_admission_done')
        context_metadata.update(context_mode=context_mode, prompt_backend=template_bundle.renderer,
            context_admission={key:admission.certificate[key] for key in
                ('identity','status','required_context_tokens','context_limit')})
    elif context_mode is not None:
        if template_bundle is not None:
            raise ValueError('STATIC_CONTEXT_TEMPLATE_BUNDLE_UNSUPPORTED')
        from implementation.context_admission import ContextAdmission, short_question, short_ack
        observe('context_admission_start')
        admission = ContextAdmission(linked.artifact, linked.manifest['semantic_index_capacity'],
            case, session.tokenizer, session.context, mode=context_mode, model_id=model_id,
            schema_context=schema_context)
        observe('context_admission_done')
        context_metadata.update(context_mode=context_mode, prompt_backend=admission.certificate['version'],
            local_constraint_rendering='shallow_json', context_admission={key:admission.certificate[key] for key in
                ('identity', 'status', 'required_context_tokens', 'context_limit')})
    short_backend = admission is not None and context_mode != 'preserve'
    trace, registry = [], OptionRegistry()
    previous_ids = None
    acknowledgement = None
    pending = None
    registered = False
    generated_tokens = 0
    mask_prepare_seconds = 0.
    registration = None
    if _local_vocabulary is not None:
        vocabulary, registration = _local_vocabulary.registration(session.eos)
    else:
        vocabulary = [bytes(v) for v in holes.vocabulary_bytes]
        for token in set(getattr(session.tokenizer, 'all_special_ids', [])) | set(session.eos):
            if 0 <= token < len(vocabulary):
                vocabulary[token] = b''
    temperature = session.config.get('temperature', 1.) if session.config.get('do_sample', True) else 0.
    result = None
    with RuntimeSession(artifact_path, semantic=True,
                        on_ready=lambda: observe('generator_ready')) as runtime:
        messages = build_context(case['task'], case.get('source', ''), case['schema'],
                                 schema_context=schema_context, context_metadata=context_metadata, template_bundle=template_bundle)
        messages = adapt_context(messages, model_id)
        while True:
            decision = pending if pending is not None else runtime.receive()
            pending = None
            if decision['status'] != 'need_input':
                result = decision
                break
            lowered = lower_decision(case, decision, registry)
            literal_wires = linked.manifest.get('semantic_literal_wires', [])
            if template_bundle is not None and template_bundle.renderer in {'deterministic-local-v3', 'deterministic-local-v4'}:
                from implementation.literal_choice_prompt import literal_question
                lowered = literal_question(lowered, linked.semantic_literal_inventory)
            literal = lowered.question.choice_encoding == 'literal'

            question = (short_question(case, decision, lowered) if short_backend else
                        render_question(lowered.question, schema_context=schema_context, template_bundle=template_bundle)['content'])
            if acknowledgement is not None:
                question = (acknowledgement + question if short_backend else
                            'Previous accepted choice:\n' + acknowledgement + '\n\n' + question)
            if short_backend and context_mode == 'independent':
                messages = deepcopy(admission.messages)
                messages[-1]['content'] += '\n\n' + question
            elif previous_ids is None:
                messages[-1]['content'] += '\n\n' + question
            else:
                messages.append(dict(role='user', content=question))
            ids = (admission.prompt_ids(question, previous_ids) if short_backend else
                   append_prompt_ids(session.tokenizer, messages, previous_ids, reasoning=False))
            entry = dict(protocol=PROTOCOL, schema_context=schema_context, context_metadata=deepcopy(context_metadata), decision=deepcopy(decision), question=question,
                         lowering=lowered.metadata, model_call_started=False,
                         input_tokens=len(ids), cached_prefix_tokens=common_prefix_length(ids, session.ids),
                         context_budget=dict(model_context_tokens=session.context,
                             input_tokens=len(ids),remaining_answer_tokens=max(0,session.context-len(ids)),
                             certified_hole_allowance=None,full_hole_reservation=admission is not None,source_truncated=False))
            trace.append(entry)
            if len(ids) >= session.context:
                result = dict(status='error', code='CONTEXT_LIMIT_EXCEEDED')
                break
            setup_start = time.perf_counter()
            local = bool(decision.get('local_frontier'))
            if local:
                if not registered:
                    if registration is None:
                        runtime.send(dict(op='register_vocabulary', vocabulary=[list(v) for v in vocabulary],
                                          eos_ids=sorted(session.eos)))
                    else:
                        runtime._send_serialized(registration)
                    response = runtime.receive()
                    if response.get('status') != 'stream_vocabulary':
                        raise RuntimeError('LOCAL_VOCABULARY_REGISTRATION_FAILED: ' + exact_json(response))
                    if response.get('single_byte_coverage') != 256:
                        raise RuntimeError('LOCAL_COMPLETION_REQUIRES_BYTE_COMPLETE_VOCABULARY')
                    registered = True
                budget = linked.token_allowance(decision)
                engine = LocalAnswerEngine(runtime, vocabulary, session.eos,
                                           temperature=temperature, measure=measure_mass,
                                           max_tokens=budget if token_policy else None)
            elif literal:
                values = [exact_json(o.value) for o in lowered.question.options]
                budget = max(len(v.encode('utf-8')) for v in values) + 1
                wire_limit=budget-1
                if token_policy:
                    from implementation.token_completion import hole_token_limit
                    budget=min(budget,hole_token_limit(token_policy,decision['path']))
                allowed_values = set(values)
                active = linked.make_native(linked.semantic_literal_domain, budget,
                    dict(max_value_bytes=wire_limit, excluded_wires=[v for v in literal_wires if v not in allowed_values]))
                engine = MaskEngine(active, 'semantic_literal_choices', mode=2,
                                    temperature=temperature, measure=measure_mass)
            elif lowered.stable_to_runtime:
                # Finite answer IDs are representation-only; map once after the
                # answer. Never renumber a previously exposed semantic option.
                values = {str(i) for i in lowered.stable_to_runtime}
                upper = linked.manifest['semantic_index_capacity']
                budget = len(str(upper - 1)) + 1
                if token_policy:
                    from implementation.token_completion import hole_token_limit
                    budget=min(budget,hole_token_limit(token_policy,decision['path']))
                if max(lowered.stable_to_runtime) >= upper:
                    raise RuntimeError('SEMANTIC_INDEX_INVENTORY_MISMATCH')
                full = linked.semantic_index_wires
                active = linked.make_native(linked.semantic_index_domain, budget,
                    dict(excluded_wires=[v for v in full if v not in values]))
                engine = MaskEngine(active, 'stable_semantic_indices', mode=2,
                                    temperature=temperature, measure=measure_mass)
            else:
                budget = linked.token_allowance(decision)
                # This study measures mass removed by the ACTUAL full local mask.
                # The optional legacy syntax shadow uses integer lexical forms
                # narrower than JSON Schema integer values (e.g. 3.0), and must
                # not abort a valid answer or be treated as a sound superset.
                engine = linked.make_engine(decision, 2, temperature=temperature, measure=False)
                engine.measure = measure_mass
            if isinstance(engine, MaskEngine):
                engine.eos_ids = frozenset(session.eos)
            setup_seconds = time.perf_counter() - setup_start
            mask_prepare_seconds += setup_seconds
            entry.update(hole_token_allowance=budget, mask_prepare_seconds=setup_seconds)
            entry['context_budget'].update(certified_hole_allowance=budget,
                maximum_allowance_exceeds_remaining_context=budget>max(0,session.context-len(ids)))
            if admission:
                try:
                    admission.check_call(ids, budget)
                except BaseException:
                    engine.close()
                    raise
            before = len(session.calls)
            try:
                entry['model_call_started'] = True
                call = session.generate(ids, budget, phase='final', engine=engine)
            finally:
                entry['mask_metrics'] = deepcopy(engine.metrics)
                if len(session.calls) > before:
                    last = session.calls[-1]
                    last.update(protocol=PROTOCOL, schema_context=schema_context, context_budget=deepcopy(entry['context_budget']), conversation_messages=deepcopy(messages),
                                hole=dict(target=decision['path'], kind=decision['kind'], index=len(trace)-1),
                                mask_metrics=entry['mask_metrics'], lowering=lowered.metadata)
                    entry['call'] = last
                engine.close()
            generated_tokens += len(call['output_ids'])
            if call['finish_reason'] != 'eos':
                result = dict(status='error', code='CONTEXT_LIMIT_EXCEEDED' if call['finish_reason'] == 'context_limit'
                              else 'MODEL_OUTPUT_INCOMPLETE', message=call['finish_reason'])
                break
            answer_ids = call['output_ids'][:-1]
            wire = session.tokenizer.decode(answer_ids, skip_special_tokens=False)
            entry['wire'] = wire
            try:
                answer = parse_json(wire)
            except (ValueError, TypeError) as error:
                result = dict(status='error', code='MODEL_OUTPUT_INVALID', message=str(error))
                break
            messages.append(dict(role='assistant', content=wire))
            previous_ids = list(ids) + list(answer_ids)
            acknowledgement = None
            if local:
                if engine.next_event is None:
                    raise RuntimeError('LOCAL_ANSWER_NOT_COMMITTED')
                pending = engine.next_event
            else:
                if lowered.stable_to_runtime:
                    if literal:
                        matches = [o.index for o in lowered.question.options if exact_json(o.value) == exact_json(answer)]
                        stable = matches[0] if len(matches) == 1 else None
                    else:
                        stable = answer if type(answer) is int else None
                    if stable not in lowered.stable_to_runtime:
                        result = dict(status='error', code='MODEL_OUTPUT_INVALID', message='Not a supplied option index')
                        break
                    acknowledgement = (short_ack(decision, lowered, answer) if short_backend and context_mode == 'sequential'
                        else None if short_backend else acknowledge_choice(lowered.question, answer, schema_context=schema_context)['content'])
                    answer = lowered.stable_to_runtime[stable]
                elif decision.get('response_codec') in ('json_number_text', 'json_object_text', 'json_value_text'):
                    answer = wire
                runtime.send(answer)
    serialization_started = time.monotonic()
    output = result.get('json_text')
    if output is None:
        output = exact_json(result['value']) if result['status'] == 'success' else ''
    serialization_seconds = time.monotonic() - serialization_started
    observe('generation_done')
    observe('validation_start')
    # The public postcondition concerns the serialized document, not just the
    # runtime's separately reported value. Parse strictly (including duplicate
    # keys) and validate the actual bytes returned to the caller.
    valid = None
    if result['status'] == 'success':
        try:
            document = parse_json(output)
        except (ValueError, TypeError) as error:
            raise AssertionError('INVALID_SERIALIZED_SEMANTIC_SUCCESS') from error
        validator = validator_for(case['schema'])
        valid = validator.is_valid(document) and validator.is_valid(result['value'])
    if valid is False:
        raise AssertionError('SCHEMA_VIOLATING_SEMANTIC_SUCCESS')
    observe('validation_done')
    return dict(result=result, trace=trace, messages=messages, protocol=PROTOCOL, schema_valid=valid,
                schema_context=schema_context, context_metadata=context_metadata,
                output=output, serialization_seconds=serialization_seconds,
                mask_metrics=aggregate_mask_metrics(trace), generated_tokens=generated_tokens,
                sampled_tokens=generated_tokens, inserted_tokens=0,
                semantic_mask_setup_seconds=mask_prepare_seconds, reasoning_enabled=False, retries=0,
                context_certificate=admission.certificate if admission else None,
                completion_guarantee=('local-constructor-and-context-bounds; wall-clock and infrastructure failures remain possible'
                    if admission else 'local-constructor-byte-bounds; operational failure remains possible'))
