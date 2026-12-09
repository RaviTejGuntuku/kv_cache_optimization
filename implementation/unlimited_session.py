"""Opt-in unlimited-token adapter for a caller-supplied frozen Session module.

Only model EOS/reasoning boundaries, real context capacity and the caller's
allocation deadline stop an unlimited call. Bounded calls remain unchanged.
"""
import itertools
import json
import time


def unlimited_session_class(frozen_module):
    """Return a Session subclass without modifying the sealed source module.

    ``checkpoint(snapshot)`` receives detached token lists every 128 sampled
    tokens and at call end, including failures. It should persist atomically.
    Checkpoint failure aborts generation; it never retries a model call.
    """
    class UnlimitedSession(frozen_module.Session):
        def __init__(self, *args, checkpoint=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.checkpoint = checkpoint

        def _checkpoint(self, call, kind):
            if self.checkpoint is not None:
                snapshot = dict(call, input_ids=list(call['input_ids']),
                                output_ids=list(call['output_ids']), checkpoint_kind=kind)
                self.checkpoint(snapshot)

        def generate(self, ids, budget, *, phase, engine=None, boundary=None):
            if budget is not None:
                return super().generate(ids, budget, phase=phase, engine=engine, boundary=boundary)
            self.active_phase = phase
            call = dict(phase=phase, input_ids=list(ids),
                        input_text=self.tokenizer.decode(ids, skip_special_tokens=False),
                        output_ids=[], finish_reason=None)
            self.calls.append(call)
            start = time.monotonic()
            decode_start = None
            error = None
            try:
                self.prefix(ids)
                if self.instrument:
                    self.sync()
                    call['prefill_wall_seconds'] = time.monotonic() - start
                decode_start = time.monotonic()
                for step in itertools.count():
                    self.check(len(self.ids) + 1)
                    logits = self.logits.clone()
                    if engine is not None:
                        mask_start = time.monotonic()
                        engine.mask(logits)
                        if self.instrument:
                            self.component_times['mask_host_seconds'] += time.monotonic() - mask_start
                    token = frozen_module.sample(logits, self.config)
                    call['output_ids'].append(token)
                    if self.instrument and len(call['output_ids']) == 1:
                        call['time_to_first_token_seconds'] = time.monotonic() - start
                    if engine is not None:
                        accept_start = time.monotonic()
                        engine.accept(token)
                        if self.instrument:
                            self.component_times['accept_host_seconds'] += time.monotonic() - accept_start
                    if hasattr(self, 'trace_token'):
                        self.trace_token(call, token, engine=engine,
                                         argmax=int(logits.argmax().item()) if engine is None else None)
                    if token == boundary:
                        call['finish_reason'] = 'reasoning_boundary'
                        break
                    if token in self.eos:
                        call['finish_reason'] = 'eos'
                        break
                    if step % 128 == 0:
                        self.progress(json.dumps(dict(phase=phase, tokens=step + 1,
                                                      seconds=round(time.monotonic() - start, 2))), flush=True)
                    if len(call['output_ids']) % 128 == 0:
                        call['seconds'] = time.monotonic() - start
                        call['text'] = self.tokenizer.decode(call['output_ids'], skip_special_tokens=False)
                        self._checkpoint(call, 'periodic')
                    self.forward([token])
                self.sync()
                return call
            except BaseException as caught:
                error = caught
                call['finish_reason'] = getattr(caught, 'status', 'runtime_failure')
                call['error_type'] = type(caught).__name__
                call['error'] = str(caught)
                raise
            finally:
                if self.instrument and decode_start is not None:
                    call['decode_wall_seconds'] = time.monotonic() - decode_start
                call['seconds'] = time.monotonic() - start
                call['text'] = self.tokenizer.decode(call['output_ids'], skip_special_tokens=False)
                try:
                    self._checkpoint(call, 'end')
                except Exception as checkpoint_error:
                    # Preserve the original model/context/deadline failure if
                    # final checkpoint storage also fails; never continue.
                    call['checkpoint_error'] = str(checkpoint_error)
                    if error is None:
                        raise

    return UnlimitedSession
