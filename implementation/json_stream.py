"""Append-only assistant JSON tokens shared by model and deterministic runtime.

This buffer owns representation, not schema decisions. Call synchronize before
sampling and after final deterministic output so injected bytes enter actual KV.
No chat turn or end-of-answer token belongs between holes.
"""
import json
from implementation.run_semantic_tasks import exact_json


class JsonStream:
    def __init__(self, tokenizer, case):
        self.tokenizer = tokenizer
        content = case['task'] if isinstance(case['task'], str) else exact_json(case['task'])
        if case.get('source'):
            source = case['source']
            content += '\nSource:\n' + (source if isinstance(source, str) else exact_json(source))
        schema_text=exact_json(case['schema'])
        # Keep upstream source text intact. Avoid adding a second identical
        # schema when the extraction task already embeds it in a common format.
        schema_value=json.loads(schema_text)
        spellings=(schema_text,json.dumps(schema_value,ensure_ascii=False,indent=2),
                   json.dumps(schema_value),json.dumps(schema_value,ensure_ascii=False))
        self.schema_appended=not (isinstance(case['schema'],dict) and
                                  any(text in content for text in spellings))
        if self.schema_appended:
            content += '\nJSON Schema:\n' + schema_text
        self.messages = [dict(role='user', content=content)]
        self.ids = list(tokenizer.apply_chat_template(self.messages, tokenize=True,
            add_generation_prompt=True, enable_thinking=False, date_string='09 Nov 2026'))
        self.text = ''
        self.inserted_tokens = 0
        self.sampled_tokens = 0

    def _decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)

    def _append(self, tokens, text):
        tokens = list(tokens)
        # Whole-sequence decoding catches context-dependent token decoding and
        # special-token normalization without rewriting previously sampled IDs.
        if self._decode(self.ids + tokens) != self._decode(self.ids) + text:
            raise ValueError('JSON_STREAM_TOKENIZER_BOUNDARY_MISMATCH')
        self.ids.extend(tokens)
        self.text += text

    def advance(self, runtime_prefix):
        """Append only new deterministic bytes after accepted model content."""
        if not runtime_prefix.startswith(self.text):
            raise ValueError('JSON_STREAM_PREFIX_REWRITE')
        suffix = runtime_prefix[len(self.text):]
        if suffix:
            tokens = self.tokenizer.encode(suffix, add_special_tokens=False)
            self._append(tokens, suffix)
            self.inserted_tokens += len(tokens)

    def accept(self, tokens, wire):
        """Keep sampled JSON token IDs verbatim; caller removes stop signals."""
        self._append(tokens, wire)
        self.sampled_tokens += len(tokens)

    def synchronize(self, session):
        """Prefill deterministic additions using the session's prefix KV cache."""
        session.prefix(list(self.ids))
