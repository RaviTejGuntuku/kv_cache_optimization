"""Append-only assistant JSON tokens shared by model and deterministic runtime.

This buffer owns representation, not schema decisions. Call synchronize before
sampling and after final deterministic output so injected bytes enter actual KV.
No chat turn or end-of-answer token belongs between holes.
"""
import json
from implementation.run_semantic_tasks import exact_json


PROMPT_STYLES = ('upstream', 'extraction_complete')
EXTRACTION_COMPLETE = (
    'Follow the requested inclusion policy. Unless the request says otherwise, include '
    'source-supported optional fields. Preserve identifiers exactly. Include every requested '
    'list item. Do not substitute null or empty values when the source supplies a value. '
    'Do not invent unsupported facts. Output JSON only.'
)


def validate_prompt_style(prompt_style, interface='json_stream'):
    if prompt_style not in PROMPT_STYLES:
        raise ValueError('UNKNOWN_PROMPT_STYLE: ' + str(prompt_style))
    if interface != 'json_stream' and prompt_style != 'upstream':
        raise ValueError('PROMPT_STYLE_REQUIRES_JSON_STREAM')


class JsonStream:
    def __init__(self, tokenizer, case, *, prompt_style="upstream", schema_context="include"):
        validate_prompt_style(prompt_style)
        if schema_context not in {'include', 'omit'}:
            raise ValueError('INVALID_SCHEMA_CONTEXT: ' + str(schema_context))
        self.schema_context = schema_context
        self.context_metadata = dict(schema_context=schema_context, removed_schema_spans=[],
                                     offsets='Unicode character offsets in original field')
        self.prompt_style = prompt_style
        self.tokenizer = tokenizer
        content = case['task'] if isinstance(case['task'], str) else exact_json(case['task'])
        source = case.get('source', '')
        if schema_context == 'omit':
            from implementation.semantic_question_prompt import _remove_schema_objects
            content, task_spans = _remove_schema_objects(content, case['schema'], 'task')
            source, source_spans = _remove_schema_objects(source, case['schema'], 'source')
            self.context_metadata['removed_schema_spans'] = task_spans + source_spans
        if source:
            content += '\nSource:\n' + (source if isinstance(source, str) else exact_json(source))
        schema_text=exact_json(case['schema'])
        # Keep upstream source text intact. Avoid adding a second identical
        # schema when the extraction task already embeds it in a common format.
        schema_value=json.loads(schema_text)
        spellings=(schema_text,json.dumps(schema_value,ensure_ascii=False,indent=2),
                   json.dumps(schema_value),json.dumps(schema_value,ensure_ascii=False))
        self.schema_appended=schema_context == 'include' and not (isinstance(case['schema'],dict) and
                                  any(text in content for text in spellings))
        if self.schema_appended:
            content += '\nJSON Schema:\n' + schema_text
        if prompt_style == 'extraction_complete':
            content += '\n\nExtraction completeness:\n' + EXTRACTION_COMPLETE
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
