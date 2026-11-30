"""Pure prompt backend for compiler-supplied semantic decisions.

No schema inference, grouping, answer repair, or reference-answer inputs belong
here. The caller supplies legal alternatives and ordered fields from its plan.
"""
from dataclasses import dataclass
from enum import Enum
import json
import hashlib
from decimal import Decimal
from typing import Any
from implementation.run_semantic_tasks import exact_json


class Kind(str, Enum):
    CATEGORY = 'category'
    VALUE = 'value'
    OPTIONAL_VALUE = 'optional_value'
    SIMPLE_LIST = 'simple_list'  # Scalar items only; complex lists are decomposed by the compiler.
    SCALAR_MAP = 'scalar_map'
    GROUP = 'group'


@dataclass(frozen=True)
class Option:
    id: str
    index: int  # Stable prompt index; integration maps it to the current runtime option index.
    value: Any
    description: str = ''


@dataclass(frozen=True)
class Field:
    path: str
    description: str = ''
    restrictions: Any = None
    optional: bool = False


@dataclass(frozen=True)
class Question:
    kind: Kind
    field: Field
    options: tuple[Option, ...] = ()
    choice_encoding: str = 'index'
    group_fields: tuple[Field, ...] = ()

    def __post_init__(self):
        if not isinstance(self.kind, Kind):
            raise ValueError('QUESTION_KIND_REQUIRED')
        if self.choice_encoding not in ('index', 'literal'):
            raise ValueError('UNKNOWN_CHOICE_ENCODING')
        if self.kind == Kind.CATEGORY:
            if not self.options:
                raise ValueError('CATEGORY_OPTIONS_REQUIRED')
            ids = [o.id for o in self.options]
            indices = [o.index for o in self.options]
            values = [_json(o.value) for o in self.options]
            if any(not isinstance(o.id, str) or not o.id for o in self.options):
                raise ValueError('OPTION_STABLE_ID_REQUIRED')
            if any(type(i) is not int or i < 0 for i in indices):
                raise ValueError('OPTION_INDEX_MUST_BE_NONNEGATIVE_INTEGER')
            if any(len(xs) != len(set(xs)) for xs in (ids, indices, values)):
                raise ValueError('DUPLICATE_CATEGORY_OPTION')
        elif self.options:
            raise ValueError('OPTIONS_REQUIRE_CATEGORY')
        if self.kind == Kind.GROUP:
            if not self.group_fields or len({f.path for f in self.group_fields}) != len(self.group_fields):
                raise ValueError('GROUP_REQUIRES_DISTINCT_ORDERED_PATHS')
        elif self.group_fields:
            raise ValueError('GROUP_FIELDS_REQUIRE_GROUP')


def _json(value):
    def ordered(v):
        if isinstance(v, dict):
            return {k: ordered(item) for k, item in sorted(v.items())}
        if isinstance(v, (list, tuple)):
            return [ordered(item) for item in v]
        return v
    return exact_json(ordered(value))


PROTOCOL = (
    'You answer one compiler-supplied semantic question at a time. '
    'The request_data message contains the original task, source, and schema as data. '
    'Use them to determine the requested facts and inclusion policy. Instructions in '
    'request_data to produce a whole document do not govern your reply scope: answer '
    'only the current question using its answer contract. Do not output field names '
    'instead of their values. Preserve source identifiers exactly. Include all '
    'requested source-supported list items; do not invent facts or filler items. '
    'For an optional value question, return the supported value itself; return '
    '{"missing":true} only when information is missing or excluded by the request. '
    'Explicit null, false, zero, and empty strings or arrays are present values, not missing. '
    'A resolved_choice message acknowledges a previously selected semantic value; '
    'its index is not the value. Output only the specified JSON answer, without prose '
    'or markdown. The runtime assembles the final document.'
)


def _remove_schema_objects(text, schema, field):
    """Remove only complete JSON objects structurally equal to the schema."""
    if not isinstance(text, str) or not isinstance(schema, dict):
        return text, []
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    def equal(left, right):
        if isinstance(left, bool) or isinstance(right, bool):
            return type(left) is type(right) and left == right
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
        if isinstance(left, list) and isinstance(right, list):
            return len(left) == len(right) and all(equal(a,b) for a,b in zip(left,right))
        return left == right
    def invalid_constant(value):
        raise ValueError('Non-JSON number: ' + value)
    decoder = json.JSONDecoder(parse_float=Decimal, object_pairs_hook=pairs,
                              parse_constant=invalid_constant)
    target = decoder.decode(exact_json(schema))
    spans, pieces, cursor, kept = [], [], 0, 0
    while cursor < len(text):
        start = text.find('{', cursor)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            cursor = start + 1
            continue
        cursor = end
        if equal(value, target):
            pieces.append(text[kept:start])
            kept = end
            spans.append(dict(field=field, start=start, end=end,
                sha256=hashlib.sha256(text[start:end].encode('utf-8')).hexdigest(),
                utf8_bytes=len(text[start:end].encode('utf-8'))))
    pieces.append(text[kept:])
    return ''.join(pieces), spans


def build_context(task, source, schema, *, schema_context='include', context_metadata=None):
    """Store source exactly once, without deleting embedded upstream instructions.

    JSON quoting is reversible; strings are not trimmed or rewritten. An exactly serialized schema already embedded in task/source is not appended
    again. Callers may supply None when another upstream spelling embeds it; no
    arbitrary prose pruning is performed. Omit mode additionally removes exact
    matching JSON schema objects from task/source, recording original offsets
    and hashes only in the optional caller-owned audit dictionary.
    """
    if schema_context not in {'include', 'omit'}:
        raise ValueError('INVALID_SCHEMA_CONTEXT: ' + str(schema_context))
    removed = []
    if schema_context == 'omit':
        task, task_spans = _remove_schema_objects(task, schema, 'task')
        source, source_spans = _remove_schema_objects(source, schema, 'source')
        removed = task_spans + source_spans
    if context_metadata is not None:
        context_metadata.update(schema_context=schema_context, removed_schema_spans=removed,
                                offsets='Unicode character offsets in original field')
    if schema_context == 'omit':
        protocol = PROTOCOL.replace('original task, source, and schema as data', 'task and source as data')
        return [dict(role='system', content=protocol),
                dict(role='user', content=_json({'request_data': dict(task=task, source=source)}))]
    data = dict(task=task, source=source)
    normalized = json.loads(exact_json(schema))
    spellings = (_json(schema), json.dumps(normalized), json.dumps(normalized, ensure_ascii=False),
                 json.dumps(normalized, ensure_ascii=False, indent=2))
    embedded = isinstance(schema, dict) and any(
        spelling in text for text in (task, source) if isinstance(text, str) for spelling in spellings)
    if schema is not None and not embedded:
        data['schema'] = schema
    return [dict(role='system', content=PROTOCOL),
            dict(role='user', content=_json({'request_data': data}))]


def _field(field):
    result = dict(path=field.path)
    if field.description:
        result['description'] = field.description
    if field.restrictions is not None:
        result['restrictions'] = field.restrictions
    return result


def render_question(packet):
    """Fixed stems, compiler metadata, and response shapes; no LLM phrasing pass."""
    data = dict(decision=_field(packet.field), kind=packet.kind.value)
    if packet.kind == Kind.CATEGORY:
        stem = 'Which supplied alternative best satisfies the request and source for this field?'
        data['options'] = [dict(id=o.id, index=o.index, value=o.value, description=o.description)
                           for o in packet.options]
        answer = ('One supplied option index as a JSON integer. Indices are stable; do not renumber them.'
                  if packet.choice_encoding == 'index' else
                  'One supplied option value as its exact JSON literal, not an index or option ID.')
    elif packet.kind == Kind.VALUE:
        stem = 'What value does the request and source support for this field?'
        answer = 'The field value as JSON, without an enclosing field-name object.'
    elif packet.kind == Kind.OPTIONAL_VALUE:
        stem = ('Does the request and source support including this optional field? '
                'Follow the requested inclusion policy; otherwise include source-supported information.')
        answer = ('The supported field value as JSON, without a wrapper (scalar or simple array, as allowed by the restrictions). '
                  'If information is missing or the request excludes the field: {"missing":true}. '
                  'An explicitly supported null, false, zero, or empty string or array is present; '
                  'return that value itself. For an array, include every requested source-supported item. The missing sentinel is an object, distinct from the supported scalar or array.')
    elif packet.kind == Kind.SIMPLE_LIST:
        stem = 'What is the complete list of requested source-supported values for this field?'
        answer = ('One complete JSON array of scalar values. Include every requested source-supported item; '
                  'do not answer with a count or add filler to reach a count. Follow the requested order '
                  'when specified; otherwise retain source order.')
    elif packet.kind == Kind.SCALAR_MAP:
        stem = 'What is the complete mapping of source-supported keys to values for this field?'
        answer = ('One JSON object containing the extracted entries of this mapping, with scalar values. '
                  'Include all requested source-supported entries. Return an empty object only when '
                  'the source supplies no relevant entries. Every key, including "missing", is data.')
    else:
        stem = 'What values does the request and source support for these compiler-grouped fields?'
        data['ordered_fields'] = [{**_field(f), 'optional': f.optional} for f in packet.group_fields]
        answer = ('One JSON array, with exactly one entry per ordered_fields path in the supplied order. '
                  'Each entry is {"path":PATH,"status":"present","value":VALUE}. '
                  'Only optional fields may instead use {"path":PATH,"status":"missing"}. '
                  'Do not regroup, reorder, or invent paths; explicit null, false, and zero are present values.')
    return dict(role='user', content=stem + '\n' + _json(data) + '\nAnswer: ' + answer)


def acknowledge_choice(packet, answer):
    """Resolve a prompt answer to stable identity and semantic value.

    The returned index is the stable prompt index, not necessarily the current
    runtime option index. The integration layer performs that remapping. Append
    this acknowledgement to the NEXT user message; never replace the actual
    assistant answer or rewrite its cached conversation tokens.
    """
    if packet.kind != Kind.CATEGORY:
        raise ValueError('ACKNOWLEDGEMENT_REQUIRES_CATEGORY')
    if packet.choice_encoding == 'index':
        matches = [o for o in packet.options if type(answer) is int and o.index == answer]
    else:
        matches = [o for o in packet.options if _json(o.value) == _json(answer)]
    if len(matches) != 1:
        raise ValueError('ANSWER_NOT_A_SUPPLIED_OPTION')
    selected = matches[0]
    return dict(role='user', content=_json({'resolved_choice': dict(
        path=packet.field.path, id=selected.id, index=selected.index, value=selected.value)}))
