"""Batch-one HF SDPA generation with reusable prefix KV and strict llguidance masks."""
import json
import time

from .schema_stress_protocol import StudyFailure, compiler_schema


class HFSession:
    def __init__(self, model, tokenizer, deadline, progress=None):
        import llguidance.hf
        self.model, self.tokenizer, self.deadline = model, tokenizer, deadline
        self.progress = progress or (lambda event: None)
        self.lltokenizer = llguidance.hf.from_tokenizer(tokenizer, n_vocab=model.config.vocab_size)
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.eos.add(tokenizer.eos_token_id)
        self.cache, self.consumed, self.logits = None, [], None
        self.calls = []

    def matcher(self, schema):
        import llguidance
        # Formats are annotations under the independent evaluator. Remove only
        # this annotation in the compiler representation, retaining the raw schema.
        grammar = llguidance.LLMatcher.grammar_from_json_schema(
            json.dumps(compiler_schema(schema)), defaults='{"lenient":false,"coerce_one_of":false}')
        result = llguidance.LLMatcher(self.lltokenizer, grammar)
        if result.is_error() or result.get_grammar_warnings():
            raise StudyFailure('unsupported_schema', result.get_error() or str(result.get_grammar_warnings()))
        return result

    def prefix(self, ids):
        common = 0
        for a, b in zip(ids, self.consumed):
            if a != b:
                break
            common += 1
        if common < len(self.consumed):
            if common:
                self.cache.crop(common)
            else:
                self.cache = None
            self.consumed = self.consumed[:common]
            self.logits = None
        if common == len(ids) and self.logits is None:
            # Recompute the last token if a crop discarded its cached logits.
            common -= 1
            self.cache.crop(common)
            self.consumed = self.consumed[:common]
        if common < len(ids):
            self.forward(ids[common:])

    def forward(self, ids):
        import torch
        if time.time() >= self.deadline:
            raise StudyFailure('runtime_failure', 'Allocation safety deadline')
        if len(self.consumed)+len(ids) > self.model.config.max_position_embeddings:
            raise StudyFailure('incomplete', 'Model context limit')
        result = self.model(input_ids=torch.tensor([ids], device=self.model.device),
                            past_key_values=self.cache, use_cache=True, logits_to_keep=1,
                            output_attentions=False)
        self.cache = result.past_key_values
        self.consumed.extend(ids)
        self.logits = result.logits[0, -1].float()

    def generate(self, ids, limit, *, matcher=None, stop_text=None, phase='final'):
        import torch
        self.prefix(ids)
        output, started = [], time.time()
        call = dict(phase=phase, input_tokens=len(ids), input_ids=list(ids),
                    input_text=self.tokenizer.decode(ids, skip_special_tokens=False),
                    output_ids=output, finish_reason=None)
        self.calls.append(call)
        for step in range(limit):
            logits = self.logits.clone()
            if matcher:
                mask = torch.frombuffer(bytearray(matcher.compute_logit_bias()), dtype=torch.uint8).to(logits.device)
                if matcher.is_error():
                    raise StudyFailure('compiler_failure', matcher.get_error())
                logits.masked_fill_(mask != 200, float('-inf'))
            if not bool(torch.isfinite(logits).any().item()):
                raise StudyFailure('compiler_failure' if matcher else 'runtime_failure', 'No finite next token')
            token = int(logits.argmax().item())
            output.append(token)
            if matcher:
                matcher.consume_token(token)
                if matcher.is_error():
                    raise StudyFailure('compiler_failure', matcher.get_error())
            text = self.tokenizer.decode(output, skip_special_tokens=False)
            if stop_text and stop_text in text:
                call['finish_reason'] = 'reasoning_boundary'
                break
            if token in self.eos:
                call['finish_reason'] = 'eos'
                break
            if step % 64 == 0:
                self.progress(dict(phase=phase, tokens=len(output), seconds=round(time.time()-started, 2)))
            self.forward([token])
        else:
            call['finish_reason'] = 'token_limit'
        call.update(seconds=time.time()-started,
                    text=self.tokenizer.decode(output, skip_special_tokens=False))
        if output and output[-1] in self.eos:
            text = self.tokenizer.decode(output[:-1], skip_special_tokens=False)
        else:
            text = call['text']
        return text, output, call['finish_reason']

    def start_reasoning(self, prompt, limit):
        native = self.model.config.model_type == 'qwen3'
        instruction = (prompt+'\nReason about constructing a valid instance before the final answer.' if native else
                       'This turn is planning only. Do not answer the task or produce its final JSON instance yet. '
                       'Analyze the required nesting, types, value constraints, alternatives and conditional requirements '
                       'for the task below. The final JSON will be requested in the next turn.\nTask to analyze:\n'+prompt+
                       '\nReturn only your analysis now; stop after the analysis.')
        messages = [dict(role='user', content=instruction)]
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=True)
        marker = '</think>' if native else None
        text, output, finish = self.generate(ids, limit, stop_text=marker, phase='reasoning')
        if finish != ('reasoning_boundary' if native else 'eos'):
            raise StudyFailure('incomplete', 'Reasoning did not reach its final-output boundary: '+finish)
        reasoning = text.split(marker)[0] if native else text
        return dict(prompt_ids=ids, continuation_ids=ids+output, reasoning=reasoning,
                    messages=messages, marker=marker, native=native)

    def decision_ids(self, state, question):
        # One initial reasoning segment; subsequent final decisions do not restart
        # thinking. Inputs/outputs of every decision are saved by the runner.
        analysis = '<think>'+state['reasoning']+state['marker'] if state['native'] else state['reasoning']
        # Some chat templates strip analysis from earlier assistant turns. Keep
        # the exact generated reasoning explicitly available in the new request.
        question = 'Prior unconstrained reasoning (reuse; do not repeat):\n'+state['reasoning']+'\n'+question
        messages = state['messages'] + [dict(role='assistant', content=analysis),
                                        dict(role='user', content=question)]
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False)
