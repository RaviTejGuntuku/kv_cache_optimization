"""Actual baseline forced-token execution with preserved per-document KV.

Compilation is outside this function. A caller supplies a fresh Session and a
fresh engine instantiated from its cached or newly compiled artifact. XGrammar
ordering is determined by that artifact (the experiment uses any_order=False).
"""
from copy import deepcopy
import time

from benchmarking.grammar_headroom.structured_generation_session import sample
from implementation.forced_tokens import xgrammar_span, llguidance_span, encode_forced_text


def generate_forced_baseline(session, ids, *, engine, system, token_bytes, budget=None):
    """Run one final response, batching forced spans into actual model prefill.

    `engine` may be MeasuredMask; only sampled positions call its mask method.
    `token_bytes` is the exact decoded vocabulary, never per-token HF decode.
    A budget, when supplied, counts ALL output tokens including forced ones/EOS.
    Existing context/deadline checks remain active. There are no retries.
    """
    if system not in {'xgrammar_ordered', 'xgrammar_any_order', 'llguidance'}:
        raise ValueError('UNKNOWN_FORCED_BASELINE: ' + str(system))
    if budget is not None and (type(budget) is not int or budget < 1):
        raise ValueError('budget must be a positive integer or None')
    if session.ids or session.calls or getattr(session, 'cache', None) is not None:
        raise ValueError('FORCED_BASELINE_REQUIRES_FRESH_SESSION')
    raw_engine = getattr(engine, 'engine', engine)
    vocabulary = [piece if isinstance(piece, bytes) else bytes(piece) for piece in token_bytes]
    session.active_phase = 'final'
    started = time.monotonic()
    if hasattr(session, 'generation_started') and session.generation_started is None:
        session.generation_started = started
        session.deadline = started + session.generation_limit
    call = dict(phase='final', protocol='forced-baseline-v1', system=system,
                input_ids=list(ids), input_text=session.tokenizer.decode(ids, skip_special_tokens=False),
                output_ids=[], sampled_ids=[], forced_spans=[], finish_reason=None,
                mask_mass_scope='sampled_positions_only',
                forced_proposal_host_seconds=0., forced_prefill_wall_seconds=0.)
    session.calls.append(call)
    decode_start = None
    error = None

    def checkpoint(kind):
        callback = getattr(session, 'checkpoint', None)
        if callback is not None:
            callback(deepcopy(dict(call, checkpoint_kind=kind)))

    try:
        session.prefix(list(ids))
        if session.instrument:
            session.sync()
            call['prefill_wall_seconds'] = time.monotonic() - started
        decode_start = time.monotonic()
        while budget is None or len(call['output_ids']) < budget:
            session.check(len(session.ids) + 1)
            before = time.monotonic()
            if system.startswith('xgrammar'):
                span = xgrammar_span(raw_engine.matcher,
                    lambda text: encode_forced_text(session.tokenizer, text, vocabulary),
                    vocabulary, session.eos)
            else:
                span = llguidance_span(raw_engine.matcher, raw_engine.info, session.eos)
            call['forced_proposal_host_seconds'] += time.monotonic() - before
            if span.token_ids:
                if b''.join(vocabulary[t] for t in span.token_ids) != span.data:
                    raise ValueError('FORCED_SPAN_VOCABULARY_MISMATCH')
                extra = list(span.token_ids)
                if budget is not None:
                    extra = extra[:budget - len(call['output_ids'])]
                # Check whole span capacity before mutating matcher/output.
                session.check(len(session.ids) + len(extra))
                before = time.monotonic()
                for token in extra:
                    # A sampled-step wrapper may require an existing mask log
                    # entry. Forced tokens have no such entry or token mass.
                    raw_engine.accept(token)
                session.component_times['accept_host_seconds'] += time.monotonic() - before
                call['forced_spans'].append(dict(output_offset=len(call['output_ids']),
                    token_ids=extra, bytes_hex=b''.join(vocabulary[t] for t in extra).hex(),
                    after_sampled_tokens=len(call['sampled_ids'])))
                for token in extra:
                    call['output_ids'].append(token)
                    if hasattr(session, 'trace_token'):
                        session.trace_token(call, token, origin='forced')
                call.setdefault('time_to_first_token_seconds', time.monotonic() - started)
                before = time.monotonic()
                # These are real model input tokens, not zero-cost output edits.
                session.forward(extra, kind='prefill')
                if session.instrument:
                    session.sync()
                call['forced_prefill_wall_seconds'] += time.monotonic() - before
                continue
            logits = session.logits.clone()
            before = time.monotonic()
            engine.mask(logits)
            session.component_times['mask_host_seconds'] += time.monotonic() - before
            token = sample(logits, session.config)
            call['sampled_ids'].append(token)
            call['output_ids'].append(token)
            call.setdefault('time_to_first_token_seconds', time.monotonic() - started)
            before = time.monotonic()
            engine.accept(token)
            session.component_times['accept_host_seconds'] += time.monotonic() - before
            if hasattr(session, 'trace_token'):
                session.trace_token(call, token, engine=engine)
            if token in session.eos:
                call['finish_reason'] = 'eos'
                break
            if len(call['sampled_ids']) % 128 == 0:
                checkpoint('periodic')
                session.progress('Baseline sampled tokens: ' + str(len(call['sampled_ids'])), flush=True)
            session.forward([token], kind='decode')
        else:
            call['finish_reason'] = 'token_limit'
        return call
    except BaseException as caught:
        error = caught
        call.update(finish_reason=getattr(caught, 'status', 'runtime_failure'),
                    error_type=type(caught).__name__, error=str(caught))
        raise
    finally:
        session.sync()
        call['seconds'] = time.monotonic() - started
        if decode_start is not None:
            call['decode_wall_seconds'] = time.monotonic() - decode_start
        call['sampled_tokens'] = len(call['sampled_ids'])
        call['inserted_tokens'] = sum(len(span['token_ids']) for span in call['forced_spans'])
        call['text'] = session.tokenizer.decode(call['output_ids'], skip_special_tokens=False)
        try:
            checkpoint('end')
        except Exception as checkpoint_error:
            call['checkpoint_error'] = str(checkpoint_error)
            if error is None:
                raise
