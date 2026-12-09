"""Resident-model generation with explicit reasoning boundaries and work accounting."""
import hashlib
import json
import os
import random
import tempfile
import time

import numpy as np
import torch


class StopRequest(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class SchemaRejected(StopRequest):
    def __init__(self, message):
        super().__init__('unsupported_schema', message)


class ManualConstraintDeadEnd(StopRequest):
    """A handwritten LMQL value check failed; the first attempt ends here."""
    def __init__(self, validator, path, message):
        self.validator, self.path = validator, list(path)
        super().__init__('constraint_failure', validator+' at '+str(self.path)+': '+message)


def seed_phase(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sampling_config(model_id, publisher):
    config = publisher.to_dict()
    if model_id.startswith('Qwen/'):
        config.update(do_sample=True, temperature=.6, top_p=.95, top_k=20, min_p=None)
    elif 'Small-24B' in model_id:
        config.update(do_sample=True, temperature=.15, top_p=1., top_k=50)
    else:
        config.update(do_sample=False)
    return config


def sample(logits, config):
    if not config['do_sample']:
        return int(logits.argmax().item())
    scores = logits / config['temperature']
    k = config.get('top_k', 50)
    if k:
        scores = scores.masked_fill(scores < torch.topk(scores, min(k, scores.numel())).values[-1], -torch.inf)
    p = config.get('top_p', 1.)
    if p < 1:
        sorted_scores, order = torch.sort(scores, descending=False)
        remove = torch.softmax(sorted_scores, dim=-1).cumsum(-1) <= 1-p
        remove[-1] = False
        scores = scores.clone()
        scores[order[remove]] = -torch.inf
    if not bool(torch.isfinite(scores).any().item()):
        raise StopRequest('runtime_failure', 'No finite model probability after filtering')
    return int(torch.multinomial(torch.softmax(scores, dim=-1), 1).item())


class Session:
    def __init__(self, model, tokenizer, model_id, deadline, progress=print, *, instrument=False):
        self.model, self.tokenizer, self.model_id = model, tokenizer, model_id
        self.deadline, self.progress = deadline, progress
        self.config = sampling_config(model_id, model.generation_config)
        eos = self.config['eos_token_id']
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.cache, self.ids, self.logits = None, [], None
        self.calls = []
        self.counters = dict(prefill_input_tokens=0, decode_input_tokens=0, model_forward_calls=0)
        self.context = model.config.max_position_embeddings
        self.instrument = instrument
        self.gpu_events = []
        self.active_phase = None
        self.component_times = dict(mask_host_seconds=0., accept_host_seconds=0.)

    def measured_components(self):
        self.sync()
        result = dict(self.component_times)
        for key, start, end in self.gpu_events:
            result[key] = result.get(key, 0.) + start.elapsed_time(end)/1000
        result['gpu_event_pairs'] = len(self.gpu_events)
        return result

    def sync(self):
        if self.model.device.type == 'cuda':
            torch.cuda.synchronize(self.model.device)

    def check(self, length):
        if time.monotonic() >= self.deadline:
            raise StopRequest('incomplete', 'request_deadline')
        if length > self.context:
            raise StopRequest('context_limit', f'{length} tokens exceed context {self.context}')

    @torch.inference_mode()
    def forward(self, ids, kind='decode'):
        self.check(len(self.ids)+len(ids))
        self.counters[kind+'_input_tokens'] += len(ids)
        self.counters['model_forward_calls'] += 1
        inputs = torch.tensor([ids], device=self.model.device)
        events = None
        if self.instrument and self.model.device.type == 'cuda':
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            events[0].record()
        out = self.model(input_ids=inputs,
                         past_key_values=self.cache, use_cache=True,
                         logits_to_keep=1, output_attentions=False)
        if events:
            events[1].record()
            self.gpu_events.append((f'{self.active_phase}_{kind}_gpu_seconds', *events))
        self.cache = out.past_key_values
        self.logits = out.logits[0, -1].float()
        self.ids.extend(ids)

    def prefix(self, ids):
        common = 0
        for a, b in zip(ids, self.ids):
            if a != b:
                break
            common += 1
        if common < len(self.ids):
            if common:
                self.cache.crop(common)
            else:
                self.cache = None
            self.ids = self.ids[:common]
            self.logits = None
        if common == len(ids) and self.logits is None:
            common -= 1
            self.cache.crop(common)
            self.ids = self.ids[:common]
        self.check(len(ids))
        if common < len(ids):
            self.forward(ids[common:], kind='prefill')

    def generate(self, ids, budget, *, phase, engine=None, boundary=None):
        self.active_phase = phase
        call = dict(phase=phase, input_ids=ids, input_text=self.tokenizer.decode(ids, skip_special_tokens=False),
                    output_ids=[], finish_reason=None)
        self.calls.append(call)
        start = time.monotonic()
        self.prefix(ids)
        if self.instrument:
            self.sync()
            call['prefill_wall_seconds'] = time.monotonic()-start
        decode_start = time.monotonic()
        for step in range(budget):
            self.check(len(self.ids)+1)
            logits = self.logits.clone()
            if engine is not None:
                mask_start = time.monotonic()
                engine.mask(logits)
                if self.instrument:
                    self.component_times['mask_host_seconds'] += time.monotonic()-mask_start
            token = sample(logits, self.config)
            call['output_ids'].append(token)
            if self.instrument and len(call['output_ids']) == 1:
                call['time_to_first_token_seconds'] = time.monotonic()-start
            if engine is not None:
                accept_start = time.monotonic()
                engine.accept(token)
                if self.instrument:
                    self.component_times['accept_host_seconds'] += time.monotonic()-accept_start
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
                self.progress(json.dumps(dict(phase=phase, tokens=step+1,
                                              seconds=round(time.monotonic()-start, 2))), flush=True)
            self.forward([token])
        else:
            call['finish_reason'] = 'token_limit'
        self.sync()
        if self.instrument:
            call['decode_wall_seconds'] = time.monotonic()-decode_start
        call['seconds'] = time.monotonic()-start
        call['text'] = self.tokenizer.decode(call['output_ids'], skip_special_tokens=False)
        return call

    def reason(self, instruction, budget):
        native = self.model_id.startswith('Qwen/')
        prompt = instruction if native else (
            'This turn is planning only. Analyze the task and its schema. Do not produce the final JSON yet.\n'
            +instruction+'\nReturn only your reasoning now; the final answer will be requested next.')
        messages = [dict(role='user', content=prompt)]
        # Freeze dates when a publisher template accepts this argument.
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=True, date_string='09 Nov 2026')
        boundary = 151668 if native else None
        if native and self.tokenizer.convert_tokens_to_ids('</think>') != boundary:
            raise StopRequest('runtime_failure', 'Unexpected native thinking token')
        call = self.generate(ids, budget, phase='reasoning', boundary=boundary)
        wanted = 'reasoning_boundary' if native else 'eos'
        if call['finish_reason'] != wanted:
            raise StopRequest('reasoning_incomplete', call['finish_reason'])
        reasoning = self.tokenizer.decode(call['output_ids'][:-1], skip_special_tokens=False)
        if native:
            final_ids = ids+call['output_ids']
        else:
            messages += [dict(role='assistant', content=reasoning), dict(role='user', content=(
                'Prior reasoning (reuse, do not repeat):\n'+reasoning+
                '\nNow return only the complete JSON instance for the original schema. No Markdown or explanation.'))]
            final_ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                            enable_thinking=False, date_string='09 Nov 2026')
        return dict(text=reasoning, output_ids=call['output_ids'], boundary_offset=len(ids)+len(call['output_ids'])-1,
                    mode='native' if native else 'prompted_scratchpad', final_ids=final_ids,
                    sha256=hashlib.sha256(json.dumps(call['output_ids']).encode()).hexdigest())


class XGrammarEngine:
    def __init__(self, schema, tokenizer, vocab_size, eos, compiler=None):
        import xgrammar as xgr
        start = time.monotonic()
        if compiler is None:
            info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size,
                                                    stop_token_ids=sorted(eos))
            compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
        self.timings = dict(backend_tokenizer_initialization=time.monotonic()-start)
        start = time.monotonic()
        self.warnings = []
        saved_stderr = os.dup(2)
        try:
            with tempfile.TemporaryFile(mode='w+b') as diagnostics:
                os.dup2(diagnostics.fileno(), 2)
                try:
                    self.compiled = compiler.compile_json_schema(schema, strict_mode=False, any_order=False)
                finally:
                    os.dup2(saved_stderr, 2)
                    diagnostics.seek(0)
                    self.warnings = diagnostics.read().decode('utf-8', errors='replace').splitlines()
        except (ValueError, RuntimeError) as error:
            raise SchemaRejected(str(error)) from error
        finally:
            os.close(saved_stderr)
        self.timings['compiler'] = time.monotonic()-start
        start = time.monotonic()
        self.matcher = xgr.GrammarMatcher(self.compiled)
        self.bits = xgr.allocate_token_bitmask(1, vocab_size)
        self.timings['matcher_initialization'] = time.monotonic()-start

    def mask(self, logits):
        import xgrammar as xgr
        self.matcher.fill_next_token_bitmask(self.bits)
        xgr.apply_token_bitmask_inplace(logits.unsqueeze(0), self.bits.to(logits.device))

    def accept(self, token):
        if not self.matcher.accept_token(token):
            raise StopRequest('runtime_failure', 'XGrammar mask/accept disagreement')


class LLGuidanceEngine:
    def __init__(self, schema, tokenizer, vocab_size, eos, *, relaxed=True, info=None):
        import llguidance
        import llguidance.hf
        start = time.monotonic()
        self.info = info if info is not None else llguidance.hf.from_tokenizer(tokenizer, n_vocab=vocab_size)
        self.timings = dict(backend_tokenizer_initialization=time.monotonic()-start)
        start = time.monotonic()
        try:
            self.grammar = llguidance.LLMatcher.grammar_from_json_schema(json.dumps(schema),
                defaults=json.dumps(dict(lenient=relaxed, coerce_one_of=relaxed)))
        except (ValueError, RuntimeError) as error:
            raise SchemaRejected(str(error)) from error
        self.timings['compiler'] = time.monotonic()-start
        start = time.monotonic()
        self.matcher = llguidance.LLMatcher(self.info, self.grammar)
        self.warnings = self.matcher.get_grammar_warnings()
        if self.matcher.is_error():
            raise SchemaRejected(self.matcher.get_error())
        self.eos = set(eos)
        self.primary_eos = self.info.eos_token
        self.timings['matcher_initialization'] = time.monotonic()-start

    def mask(self, logits):
        bias = torch.frombuffer(bytearray(self.matcher.compute_logit_bias()), dtype=torch.uint8).to(logits.device)
        if self.matcher.is_error():
            raise StopRequest('runtime_failure', self.matcher.get_error())
        allowed = bias == 200
        # Mirror the engine's canonical EOS permission onto publisher EOS aliases.
        for token in self.eos:
            allowed[token] = allowed[self.primary_eos]
        logits.masked_fill_(~allowed, -torch.inf)

    def accept(self, token):
        self.matcher.consume_token(self.primary_eos if token in self.eos else token)
        if self.matcher.is_error():
            raise StopRequest('runtime_failure', self.matcher.get_error())
