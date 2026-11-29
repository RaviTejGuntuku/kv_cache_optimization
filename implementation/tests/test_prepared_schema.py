"""Prepared executable reuse through real OCaml, C++ and CPU hole generation."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from implementation.prepared_schema import PreparedSchema, digest, artifact_json
from implementation.tests.test_sequential_holes import Tokenizer
from implementation.tests.test_strict_integration import Adversary


class PreparedSchemaTests(unittest.TestCase):
    def test_fast_artifact_encoding_preserves_exact_decimal_metadata(self):
        from decimal import Decimal
        from implementation.run_semantic_tasks import parse_json
        value = {'schema':{'multipleOf':Decimal('0.0000000000000000000001')},
                 'native':{'edges':[[1,2,3]], 'huge':2**64-1}, 'clé':'value'}
        self.assertEqual(parse_json(artifact_json(value)), value)

    def test_bulk_io_restores_cycle_collector_after_failure(self):
        import gc
        from implementation.prepared_schema import bulk_artifact_io
        prior = gc.isenabled()
        @bulk_artifact_io
        def fail():
            self.assertFalse(gc.isenabled())
            raise ValueError('broken artifact')
        with self.assertRaisesRegex(ValueError, 'broken artifact'):fail()
        self.assertEqual(gc.isenabled(), prior)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.vocab = self.root/'vocabulary.json'
        self.vocab.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+['EOS'], eos_id=256)))
        self.tokenizer = Tokenizer()
        self.schema = dict(type='array', minItems=2, maxItems=2, uniqueItems=True,
                           items=dict(type='string', pattern='^[ab]{1,2}$', maxLength=2))
        self.policy = dict(max_value_bytes=16, max_items=3, max_properties=3, max_key_bytes=8)
        self.handles = []

    def tearDown(self):
        for h in self.handles:h.close()
        self.tmp.cleanup()

    def prepare(self, **kw):
        h = PreparedSchema.prepare(kw.pop('schema', self.schema), self.vocab, self.tokenizer, 257,
                                   completion_policy=self.policy, measure_mass=False, **kw)
        self.handles.append(h)
        return h

    def load(self, path, **kw):
        h = PreparedSchema.load(path, self.vocab, self.tokenizer, 257, **kw)
        self.handles.append(h)
        return h

    def run_document(self, h, source):
        session = Adversary(h._holes)
        session.tokenizer = self.tokenizer
        result = h.generate(session, 'Extract the values', source)
        self.assertEqual(result['result']['status'], 'success', result)
        self.assertTrue(result['schema_valid'])
        return result, session

    def test_resident_and_disk_reuse_without_preparation_or_state_leak(self):
        h = self.prepare()
        expected, _ = self.run_document(h, 'FIRST SOURCE')
        path = self.root/'program.schemaexe'
        h.save(path)
        # Both constructors are forbidden during load and all subsequent execution.
        with patch('implementation.prepared_schema.prepare_strict_source', side_effect=AssertionError('compiler invoked')), \
             patch('implementation.prepared_schema.prepare_strict', side_effect=AssertionError('table preparation invoked')), \
             patch('implementation.sequential_holes.prepare_strict', side_effect=AssertionError('generation re-prepared')):
            loaded = self.load(path, schema=self.schema, completion_policy=self.policy)
            for handle in (h, loaded, loaded):
                result, session = self.run_document(handle, 'SECOND SOURCE')
                self.assertEqual(result['result']['value'], expected['result']['value'])
                self.assertNotIn('FIRST SOURCE', str(self.tokenizer.templates[-len(session.calls):]))
                stats = handle._holes.client.command(op='cache_stats', id='stats')
                if handle is loaded:self.assertEqual(stats['misses'], 0)
        self.assertEqual(loaded.timings['compile_seconds'], 0)

    def test_checksum_schema_policy_and_vocabulary_mismatch(self):
        h=self.prepare();path=self.root/'bundle';h.save(path)
        for args, message in [({'schema':{'type':'integer'}},'SCHEMA_MISMATCH'),
                              ({'completion_policy':dict(self.policy,max_items=4)},'POLICY_MISMATCH'),
                              ({'mask_mode':0},'MASK_MODE_MISMATCH')]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError,message):self.load(path,**args)
        blob=json.loads(path.read_text());blob['payload']['artifact']['max_output_bytes']=999999
        bad=self.root/'bad';bad.write_text(json.dumps(blob))
        with self.assertRaisesRegex(ValueError,'CHECKSUM'):self.load(bad)
        original=self.vocab.read_text();v=json.loads(original);v['vocabulary'][0]=[1];self.vocab.write_text(json.dumps(v))
        with self.assertRaisesRegex(ValueError,'COMPATIBILITY'):self.load(path)
        self.vocab.write_text(original)
        blob=json.loads(path.read_text());blob['payload']['version']='future';blob['sha256']=digest(blob['payload']);bad.write_text(json.dumps(blob))
        with self.assertRaisesRegex(ValueError,'VERSION'):self.load(bad)

    def test_plan_materialized_once_per_handle_and_cleaned_on_close(self):
        h = self.prepare()
        bundle = self.root/'bundle.json'
        h.save(bundle)
        loaded = self.load(bundle)
        for handle in (h, loaded):
            path = handle._runtime_artifact
            before = path.stat().st_mtime_ns
            with patch.object(Path, 'write_text', side_effect=AssertionError('plan rewritten')):
                self.run_document(handle, 'ONE')
                self.run_document(handle, 'TWO')
            self.assertEqual(path.stat().st_mtime_ns, before)
            handle.close()
            self.assertFalse(path.exists())
        self.assertTrue(bundle.exists())

    def test_observer_brackets_generation_and_validation(self):
        handle = self.prepare()
        session = Adversary(handle._holes)
        session.tokenizer = self.tokenizer
        events = []
        original = session.generate
        def generate(*args, **kwargs):
            self.assertEqual(events, ['generator_ready'])
            return original(*args, **kwargs)
        session.generate = generate
        result = handle.generate(session, 'Choose values', observer=events.append)
        self.assertTrue(result['schema_valid'])
        self.assertEqual(events, ['generator_ready', 'generation_done',
                                  'validation_start', 'validation_done'])

    def test_serialized_syntax_shadow_is_loaded_without_compiler(self):
        # Exercise optional diagnostic grammars independently of schema lowering.
        from implementation.live_comparison import BaselineMask
        from transformers import AutoTokenizer
        import torch
        import xgrammar
        vocab=Path('experiments/results/20261128_experiment1_runpod/vocabulary.json')
        if not vocab.exists():self.skipTest('Pinned Qwen vocabulary not available')
        try:
            tokenizer=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',
                revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True)
        except OSError:self.skipTest('Pinned tokenizer not cached')
        h=PreparedSchema.prepare({'type':'boolean'},vocab,tokenizer,151936,
            completion_policy={'max_value_bytes':8},measure_mass=True)
        self.handles.append(h)
        h._masks.syntax['test-boolean']=BaselineMask('xgrammar_any_order',{'type':'boolean'},tokenizer,151936)
        path=self.root/'shadow';h.save(path)
        with patch.object(xgrammar.GrammarCompiler,'compile_json_schema',side_effect=AssertionError('recompile')):
            loaded=PreparedSchema.load(path,vocab,tokenizer,151936)
        self.handles.append(loaded)
        for tokens in [[], tokenizer.encode('true',add_special_tokens=False)]:
            a=h._masks.syntax['test-boolean'];b=loaded._masks.syntax['test-boolean']
            a.reset();b.reset()
            scores=torch.zeros(1,151936)
            self.assertTrue(torch.equal(a(scores,tokens),b(scores,tokens)))

    def test_no_clobber_fresh_session_closed_and_busy(self):
        h=self.prepare();path=self.root/'bundle';h.save(path)
        with self.assertRaises(FileExistsError):h.save(path)
        _,session=self.run_document(h,'SOURCE')
        with self.assertRaisesRegex(ValueError,'FRESH_MODEL_SESSION'):h.generate(session,'task')
        h._lock.acquire()
        try:
            with self.assertRaisesRegex(ValueError,'BUSY'):h.save(self.root/'other')
        finally:h._lock.release()
        h.close()
        with self.assertRaisesRegex(ValueError,'CLOSED'):h.save(self.root/'other')


if __name__=='__main__':unittest.main()
