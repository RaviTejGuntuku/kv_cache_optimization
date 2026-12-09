"""Prepared wire data for local-frontier vocabulary registration.

The native executor still receives and validates a fresh registration per document.
Only immutable Python conversion/serialization work is reused.
"""
from implementation.run_semantic_tasks import exact_json


class PreparedLocalVocabulary:
    def __init__(self, vocabulary, tokenizer):
        pieces = [bytes(v) for v in vocabulary]
        for token in set(getattr(tokenizer, 'all_special_ids', [])):
            if 0 <= token < len(pieces):
                pieces[token] = b''
        self.pieces = tuple(pieces)
        self.prefix = '{"op":"register_vocabulary","vocabulary":' + exact_json([list(v) for v in pieces])

    def registration(self, eos_ids):
        eos = sorted(eos_ids)
        if any(0 <= token < len(self.pieces) and self.pieces[token] for token in eos):
            # A session may designate an ordinary, nonempty token as EOS.
            # Preserve its original blanking behavior without altering the cache.
            pieces = list(self.pieces)
            for token in eos:
                if 0 <= token < len(pieces):
                    pieces[token] = b''
            return tuple(pieces), exact_json(dict(op='register_vocabulary',
                vocabulary=[list(v) for v in pieces], eos_ids=eos))
        return self.pieces, self.prefix + ',"eos_ids":' + exact_json(eos) + '}'
