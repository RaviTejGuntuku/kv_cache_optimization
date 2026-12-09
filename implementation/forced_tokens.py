"""Nonmutating forced-span proposals for optimized baseline decoding.

The caller commits the returned tokens to its matcher, records them separately
from sampled tokens, then prefills them into the SAME model KV. No stop token is
forced, and no logits/probability mass are invented for skipped decoding steps.
"""
from dataclasses import dataclass
from typing import Callable, Collection, Sequence


@dataclass(frozen=True)
class ForcedTokens:
    token_ids: tuple[int, ...]
    data: bytes
    backend: str


def _span(ids, token_bytes, stop_tokens, backend):
    ids = tuple(ids)
    if any(t in stop_tokens for t in ids):
        raise ValueError('FORCED_SPAN_CONTAINS_STOP_TOKEN')
    if any(type(t) is not int or t < 0 or t >= len(token_bytes) for t in ids):
        raise ValueError('FORCED_SPAN_TOKEN_OUT_OF_RANGE')
    pieces = [token_bytes[t] for t in ids]
    if any(not isinstance(piece, bytes) or not piece for piece in pieces):
        raise ValueError('FORCED_SPAN_NONCONTENT_TOKEN')
    return ForcedTokens(ids, b''.join(pieces), backend)


def encode_forced_text(tokenizer, text, token_bytes):
    """Remove only tokenizer-added prefix bytes at an exact token boundary.

    SentencePiece tokenizers may prepend a space even with special tokens off.
    A sentinel puts the requested text inside the string; only an exact suffix
    of whole tokens is eligible. The caller still verifies bytes and matcher
    acceptance, so no partial token or normalized text is silently substituted.
    """
    target = text.encode('utf-8')
    original = tokenizer.encode(text, add_special_tokens=False)
    for prefix in ('', '\n', '\x00'):
        ids = original if not prefix else tokenizer.encode(prefix + text, add_special_tokens=False)
        pieces = [token_bytes[token] for token in ids]
        data = b''.join(pieces)
        if not data.endswith(target):
            continue
        boundary = len(data) - len(target)
        offset = 0
        for index, piece in enumerate(pieces):
            if offset == boundary:
                return ids[index:]
            offset += len(piece)
    return original  # Existing byte check rejects any unrepresentable seam.


def xgrammar_span(matcher, encode: Callable[[str], Sequence[int]],
                  token_bytes: Sequence[bytes], stop_tokens: Collection[int]):
    """Tokenize XGrammar's forced text, checking exact bytes and acceptance.

    `encode` must disable special tokens. Tokens are appended without rewriting
    the already committed prefix; this may differ from whole-document BPE.
    A fork checks tokenizer seams without modifying the live matcher. If the
    string API cannot represent a partial UTF-8 seam, ordinary decoding resumes.
    """
    empty = ForcedTokens((), b'', 'xgrammar')
    if matcher.is_terminated():
        return empty
    try:
        text = matcher.find_jump_forward_string()
    except UnicodeDecodeError:
        # XGrammar exposes a str API even when the next forced bytes begin in
        # the middle of a UTF-8 code point. Decode that seam normally instead.
        return empty
    if not text:
        return empty
    proposal = _span(encode(text), token_bytes, stop_tokens, 'xgrammar')
    if proposal.data != text.encode('utf-8'):
        return empty
    trial = matcher.fork()
    if not all(trial.accept_token(token) for token in proposal.token_ids):
        return empty
    return proposal


def llguidance_span(matcher, tokenizer, stop_tokens: Collection[int]):
    """Use llguidance's native forced-token API (no text retokenization).

    compute_ff_tokens does not consume the returned tokens. A deep-copy
    acceptance check also protects callers against backend version mismatches.
    """
    empty = ForcedTokens((), b'', 'llguidance')
    if matcher.is_error():
        raise ValueError('LLGUIDANCE_MATCHER_ERROR: ' + matcher.get_error())
    if matcher.is_stopped():
        return empty
    ids = tuple(matcher.compute_ff_tokens())
    if any(t in stop_tokens for t in ids):
        raise ValueError('FORCED_SPAN_CONTAINS_STOP_TOKEN')
    if not ids:
        return empty
    trial = matcher.deep_copy()
    if not trial.consume_tokens(list(ids)) or trial.is_error():
        raise ValueError('LLGUIDANCE_FORCED_SPAN_REJECTED')
    data = tokenizer.decode_bytes(list(ids))
    if not data:
        raise ValueError('FORCED_SPAN_NONCONTENT_TOKEN')
    return ForcedTokens(ids, data, 'llguidance')
