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

    def test_schema_hidden_prefix_preserves_source_and_audits_exact_spans(self):
        import json
        import hashlib
        schema = {'type':'object','properties':{'x':{'type':'string'}}}
        wire = json.dumps(schema, indent=4)
        task = 'Extract x. Schema: '+wire+' Keep this instruction.'
        source = 'Source x=Boston '+wire+' unrelated {"type":"number"}'
        case = dict(task=task, source=source, schema=schema)
        hidden = JsonStream(Tokenizer(), case, schema_context='omit')
        self.assertFalse(hidden.schema_appended)
        self.assertEqual(hidden.messages[0]['content'],
            'Extract x. Schema:  Keep this instruction.\nSource:\nSource x=Boston  unrelated {"type":"number"}')
        spans = hidden.context_metadata['removed_schema_spans']
        self.assertEqual(len(spans), 2)
        for span in spans:
            original = case[span['field']][span['start']:span['end']]
            self.assertEqual(original, wire)
            self.assertEqual(span['sha256'], hashlib.sha256(wire.encode()).hexdigest())
        self.assertEqual(JsonStream(Tokenizer(),case).messages,
                         JsonStream(Tokenizer(),case,schema_context='include').messages)
        with self.assertRaisesRegex(ValueError, 'INVALID_SCHEMA_CONTEXT'):
            JsonStream(Tokenizer(),case,schema_context='bad')

    def test_prompt_ablation_preserves_original_prefix_and_context_once(self):
        from implementation.json_stream import EXTRACTION_COMPLETE
        case = dict(task='Extract SOURCE_SENTINEL', source='CONTEXT_SENTINEL', schema={'type':'object'})
        default = JsonStream(Tokenizer(), case)
        explicit = JsonStream(Tokenizer(), case, prompt_style='upstream')
        changed = JsonStream(Tokenizer(), case, prompt_style='extraction_complete')
        self.assertEqual(default.ids, explicit.ids)
        self.assertEqual(default.messages, explicit.messages)
        content = changed.messages[0]['content']
        self.assertEqual(content, default.messages[0]['content'] + '\n\nExtraction completeness:\n' + EXTRACTION_COMPLETE)
        self.assertEqual(content.count('SOURCE_SENTINEL'), 1)
        self.assertEqual(content.count('CONTEXT_SENTINEL'), 1)
        self.assertEqual(len(changed.messages), 1)
        self.assertNotIn('reference', content.lower())
        with self.assertRaisesRegex(ValueError, 'UNKNOWN_PROMPT_STYLE'):
            JsonStream(Tokenizer(), case, prompt_style='typo')

    def test_prepared_artifact_threads_style_into_real_stream_call(self):
        from implementation.prepared_schema import PreparedSchema
        from implementation.tests.test_stream_generation import ScriptedSession
        vocabulary = [bytes([b]) for b in range(256)] + [b'']
        session = ScriptedSession(vocabulary, '"air"')
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            vocab = Path(tmp) / 'vocab.json'
            vocab.write_text(json.dumps({'vocabulary':[[b] for b in range(256)]+['EOS'],'eos_id':256}))
            with PreparedSchema.prepare({'enum':['air','ground']}, vocab,
                    session.tokenizer, len(vocabulary), mask_mode=2) as artifact:
                result = artifact.generate_stream(session, 'SOURCE_SENTINEL asks for air',
                    prompt_style='extraction_complete', schema_context='omit')
                self.assertEqual(result['schema_context'], 'omit')
                self.assertEqual(session.calls[0]['schema_context'], 'omit')
                self.assertFalse(session.calls[0]['schema_appended_to_prompt'])
                self.assertEqual(result['output'], '"air"')
                self.assertTrue(result['schema_valid'])
                self.assertEqual(session.calls[0]['prompt_style'], 'extraction_complete')
                content = result['messages'][0]['content']
                self.assertEqual(content.count('SOURCE_SENTINEL'), 1)
                self.assertIn('Include every requested list item.', content)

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
