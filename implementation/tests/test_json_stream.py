"""Exact token continuity and real Session.prefix insertion accounting."""
from types import SimpleNamespace
import unittest
from implementation.json_stream import JsonStream
from implementation.tests.test_sequential_holes import Tokenizer
from benchmarking.grammar_headroom.structured_generation_session import Session


class CacheSession:
    prefix = Session.prefix

    def __init__(self):
        self.ids, self.logits, self.cache = [], None, None
        self.prefills = []

    def check(self, length):
        pass

    def forward(self, ids, kind):
        self.prefills.append(list(ids))
        self.ids.extend(ids)
        self.logits = True
        self.cache = SimpleNamespace(crop=lambda n: (_ for _ in ()).throw(
            AssertionError('Append-only stream must never crop KV')))


class JsonStreamTests(unittest.TestCase):
    def stream(self, tokenizer=None):
        return JsonStream(tokenizer or Tokenizer(), dict(task='Extract shipping',
            source='Boston by air', schema={'type':'object'}))

    def test_single_assistant_stream_preserves_tokens_and_prefills_only_suffix(self):
        stream = self.stream(); session = CacheSession()
        stream.advance('{"method":'); stream.synchronize(session)
        initial = list(stream.ids)
        stream.accept(list(b'"air"'), '"air"')
        # Model decoding would already have populated these tokens in KV.
        session.ids.extend(list(b'"air"'))
        stream.advance('{"method":"air","destination":')
        stream.synchronize(session)
        self.assertEqual(session.prefills[-1], list(b',"destination":'))
        self.assertEqual(stream.ids[:len(initial)], initial)
        stream.accept(list(b'"Boston"'), '"Boston"')
        session.ids.extend(list(b'"Boston"'))
        stream.advance('{"method":"air","destination":"Boston"}')
        stream.synchronize(session)
        self.assertEqual(session.prefills[-1], [ord('}')])
        self.assertEqual(len(stream.tokenizer.templates), 1)
        self.assertEqual(len(stream.messages), 1)
        self.assertEqual(stream.sampled_tokens, len(b'"air""Boston"'))

    def test_embedded_schema_is_not_duplicated_or_source_rewritten(self):
        import json
        schema={'type':'object','properties':{'x':{'type':'string'}}}
        original='Extract x from SOURCE. Schema:\n'+json.dumps(schema,indent=2)
        stream=JsonStream(Tokenizer(),dict(task=original,schema=schema))
        self.assertFalse(stream.schema_appended)
        self.assertEqual(stream.messages[0]['content'],original)
        fresh=JsonStream(Tokenizer(),dict(task='Extract x',schema=schema))
        self.assertTrue(fresh.schema_appended)
        self.assertIn('JSON Schema:',fresh.messages[0]['content'])
        boolean=JsonStream(Tokenizer(),dict(task='Extract whether true or false',schema=True))
        self.assertTrue(boolean.schema_appended)

    def test_sampled_tokenization_is_not_reencoded(self):
        class Shards(Tokenizer):
            def decode(self, ids, **kwargs):
                return ''.join('air' if i == 300 else chr(i) for i in ids)
        stream = self.stream(Shards())
        stream.advance('"'); stream.accept([300], 'air'); stream.advance('"air"')
        self.assertEqual(stream.ids[-3:], [34, 300, 34])

    def test_rewrites_and_mismatched_sampled_bytes_fail_atomically(self):
        stream = self.stream(); stream.advance('{"x":')
        original = list(stream.ids)
        with self.assertRaisesRegex(ValueError, 'PREFIX_REWRITE'):
            stream.advance('{"y":')
        with self.assertRaisesRegex(ValueError, 'TOKENIZER_BOUNDARY'):
            stream.accept([49], '2')
        self.assertEqual(stream.ids, original)
        self.assertEqual(stream.text, '{"x":')

    def test_context_sensitive_tokenizer_cannot_silently_change_prefix(self):
        class Broken(Tokenizer):
            def encode(self, text, **kwargs):
                return list((' '+text).encode())
        stream = self.stream(Broken())
        with self.assertRaisesRegex(ValueError, 'TOKENIZER_BOUNDARY'):
            stream.advance('{')
        self.assertEqual(stream.text, '')


if __name__ == '__main__': unittest.main()
