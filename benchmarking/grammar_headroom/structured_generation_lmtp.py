"""Resident HF weights through upstream LMQL's registered LMTP backend interface.

No grammar or follow-set logic lives here. Compatibility plumbing retains the
publisher stop set, reuses the pinned tokenizer, and counts actual model work.
"""
import time
import uuid

import torch

from .structured_generation_session import StopRequest, SchemaRejected


def run_native(adapter, session, reasoning, budget):
    import lmql
    from lmql.models.lmtp.backends.lmtp_model import LMTPModel
    from lmql.models.lmtp.backends.transformers_model import TransformersLLM
    from lmql.models.lmtp.lmtp_scheduler import Scheduler
    from lmql.models.lmtp.lmtp_dcmodel import LMTPDcModel
    from lmql.runtime.output_writer import BaseOutputWriter

    state = dict(generated=0, failure=None)
    forced = []
    native_singleton = LMTPDcModel.singleton_result
    async def count_singleton(model, token, score):
        forced.append(int(token))
        async for item in native_singleton(model,token,score):
            yield item
    canonical_eos = session.tokenizer.eos_token_id
    prefix_ids = reasoning['final_ids']
    prefix = session.tokenizer.decode(prefix_ids, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
    if session.tokenizer.encode(prefix, add_special_tokens=False) != prefix_ids:
        raise StopRequest('runtime_failure', 'LMQL final prefix does not round-trip exactly')
    identifier = 'structuredstudy:'+uuid.uuid4().hex
    class Capture(BaseOutputWriter):
        async def add_interpreter_head_state(self, variable, head, prompt, where, trace,
                                              is_valid, is_final, mask, num_tokens, program_variables):
            session.lmql_partial_output = (prompt[len(prefix):] if hasattr(adapter, 'query_inputs') and prompt.startswith(prefix)
                                           else program_variables.variable_values.get('OUTPUT', ''))
            session.check(num_tokens)

    def canonical_ids(ids):
        result = ids.clone()
        for token in session.eos:
            result[result == token] = canonical_eos
        return result

    class ModelProxy:
        def __getattr__(self, name):
            return getattr(session.model, name)

        def __call__(self, *args, **kwargs):
            return session.model(*args, **kwargs)

        def generate(self, **kwargs):
            remaining = budget-state['generated']
            if remaining <= 0:
                state['failure'] = StopRequest('incomplete', 'final_token_budget')
                raise state['failure']
            kwargs['max_new_tokens'] = min(kwargs['max_new_tokens'], remaining)
            kwargs.update(eos_token_id=sorted(session.eos), pad_token_id=canonical_eos,
                          top_p=session.config.get('top_p',1.), top_k=session.config.get('top_k',50))
            ids = kwargs['input_ids'][0].tolist()
            session.check(len(ids)+kwargs['max_new_tokens'])
            call = dict(phase='final', input_ids=ids, output_ids=[], finish_reason=None,
                        input_text=session.tokenizer.decode(ids, skip_special_tokens=False))
            session.calls.append(call)
            started = time.monotonic()
            def record_generated(sequence,scores,**kw):
                actual=sequence[0,len(ids):].tolist()
                state['generated']+=len(actual)-len(call['output_ids'])
                call['output_ids']=actual
                return False
            kwargs['stopping_criteria']=[record_generated,*kwargs['stopping_criteria']]
            try:
                result = session.model.generate(**kwargs)
                record_generated(result.sequences,None)
            finally:
                actual=call['output_ids']
                call.update(seconds=time.monotonic()-started,
                            text=session.tokenizer.decode(actual,skip_special_tokens=False),
                            finish_reason='eos' if actual and actual[-1] in session.eos else 'chunk')
            # LMTP assumes one canonical EOS. Preserve real IDs above and map
            # stop aliases only in the returned protocol messages.
            result.sequences = canonical_ids(result.sequences)
            return result

    class ResidentBackend(TransformersLLM):
        def __init__(self, model_identifier, **kwargs):
            self.model_identifier, self.loader = model_identifier, 'transformers'
            self.model_args, self.max_batch_size = {}, 1
            self.silent, self.torch_compile = True, False
            self.model, self.device = ModelProxy(), session.model.device

        @property
        def eos_token_id(self):
            return canonical_eos

        def generate(self, input_ids, attention_mask, temperature, max_new_tokens, bias_tensor, streamer, **kwargs):
            # Copy only canonical EOS permission to equivalent publisher stops;
            # exclude padded IDs without tokenizer meanings.
            biases = [dict(b) for b in bias_tensor]
            valid_ids = set(session.tokenizer.get_vocab().values())
            for bias in biases:
                for token in session.eos:
                    bias[token] = bias.get(canonical_eos, 0.)
                for token in range(session.model.config.vocab_size):
                    if token not in valid_ids:
                        bias[token] = -float('inf')
            # Modern Transformers invokes stopping criteria on the last token,
            # which LMTP streams again after generate() returns. Preserve the
            # upstream chunking; stream intermediate tokens here and let LMTP
            # stream the final token exactly once (including early EOS).
            prefix_length=len(input_ids[0])
            effective_chunk=min(max_new_tokens,budget-state['generated'])
            def stream(ids, scores, **kw):
                if ids.shape[-1] < prefix_length+effective_chunk and int(ids[0,-1]) not in session.eos:
                    return streamer(canonical_ids(ids),scores,**kw)
                return False
            try:
                return super().generate(input_ids, attention_mask, temperature, max_new_tokens,
                                        biases, stream, **kwargs)
            except StopRequest as error:
                state['failure'] = error
                raise

        def model_info(self):
            return dict(model=session.model_id, backend='upstream TransformersLLM with resident weights')

    def count_forward(module, args, kwargs):
        ids = kwargs.get('input_ids')
        if ids is None:
            raise StopRequest('runtime_failure', 'Unaccounted LMQL model input')
        session.check(ids.shape[-1])
        kind = 'prefill' if ids.shape[-1]>1 else 'decode'
        session.counters[kind+'_input_tokens'] += ids.numel()
        session.counters['model_forward_calls'] += 1

    LMTPModel.registry['structuredstudy'] = ResidentBackend
    model = lmql.model('local:'+identifier, async_transport=True, silent=True, chunksize=16)
    # Upstream wrapper around the exact loaded tokenizer; no unpinned download.
    model.adapter._tokenizer = adapter.native_tokenizer
    hook = session.model.register_forward_pre_hook(count_forward, with_kwargs=True)
    LMTPDcModel.singleton_result = count_singleton
    try:
        with torch.inference_mode():
            inputs = adapter.query_inputs if hasattr(adapter, 'query_inputs') else dict(PATTERN=adapter.pattern)
            output = adapter.query(PREFIX=prefix, **inputs, model=model,
                                   max_len=session.context, output_writer=Capture())
    except Exception as error:
        if state['failure'] is not None:
            raise state['failure']
        # LMTP serializes backend exceptions, including an alarm raised before
        # its generate() guard. Preserve the elapsed deadline's terminal status.
        if time.monotonic()>=session.deadline:
            raise StopRequest('incomplete','request_deadline') from error
        if isinstance(error, NotImplementedError):
            trace=error.__traceback__
            while trace is not None:
                if trace.tb_frame.f_code.co_filename.endswith('lmql/ops/regex.py'):
                    raise SchemaRejected('Native LMQL regex operator unsupported at runtime: '+str(error)) from error
                trace=trace.tb_next
        raise
    finally:
        hook.remove()
        LMTPDcModel.singleton_result = native_singleton
        session.lmql_work = dict(lmql_model_generated=state['generated'],
                                lmql_forced_token_ids=forced, lmql_forced_tokens=len(forced),
                                direct_logit_decisions=0)
        for key in list(Scheduler._instances):
            if key[0] == identifier:
                scheduler = Scheduler._instances.pop(key)
                scheduler.kill_event.set()
        LMTPModel.registry.pop('structuredstudy', None)
    if not isinstance(output, str):
        raise StopRequest('runtime_failure', 'LMQL query returned an unexpected type')
    return output, dict(**session.lmql_work,
                        compatibility='pinned HF tokenizer; resident upstream backend; publisher EOS aliases; padded vocabulary excluded; each chunk token streamed once; native chunk size 16',
                        lmql_query=adapter.query_source, lmql_pattern=getattr(adapter, 'pattern', None),
                        lmql_program_sha256=getattr(adapter, 'program_sha256', None),
                        lmql_patterns=getattr(adapter, 'patterns', None),
                        lmql_patterns_sha256=getattr(adapter, 'patterns_sha256', None))
