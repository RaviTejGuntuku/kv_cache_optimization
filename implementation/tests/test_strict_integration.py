"""Real compiler/runtime/masks with an uncooperative, CPU-only token sampler."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from implementation.completion_certificate import bound_schema, BACKEND_MAX_BYTES, policy_values
from implementation.live_comparison import HoleMasks
from implementation.run_semantic_tasks import compile_schema
from implementation.sequential_holes import generate_sequential
from implementation.tests.test_sequential_holes import Tokenizer


class Adversary:
    def __init__(self, holes, seed=None):
        self.tokenizer = Tokenizer()
        self.ids, self.calls, self.counters = [], [], {}
        self.context = 1000000
        self.config = {'temperature': 1.0}
        self.holes = holes
        self.rng = None if seed is None else torch.Generator().manual_seed(seed)

    def generate(self, ids, budget, *, phase, engine):
        # Every model call checks that further mask compilation is forbidden.
        response = self.holes.client.command(op='compile', id='forbidden',
                                             spec={'kind':'finite','values':['0']})
        assert 'AOT_MASK_REGISTRY_SEALED' in str(response), response
        output = []
        for _ in range(budget):
            scores = torch.arange(257, dtype=torch.float32) / 1000
            scores[256] = -100  # Always avoid EOS if any continuation survives.
            scores[ord('a')], scores[ord('1')] = 10, 9
            if self.rng is not None:
                scores = torch.rand(257, generator=self.rng)
            engine.mask(scores)
            token = int(scores.argmax())
            output.append(token)
            engine.accept(token)
            if token == 256:
                break
        call = dict(input_ids=list(ids), output_ids=output, phase=phase,
                    finish_reason='eos' if output[-1] == 256 else 'token_limit')
        self.calls.append(call)
        self.ids = list(ids) + output[:-1]
        return call


class StrictIntegration(unittest.TestCase):
    def run_schema(self, schema, policy=None, measure=True, seed=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'schema.json'
            source.write_text(json.dumps(bound_schema(schema, policy)))
            limits = policy_values(policy)
            compiled = compile_schema(source, BACKEND_MAX_BYTES,
                generation_limits={key:limits[key] for key in ('max_items','max_value_bytes','max_recursive_calls')},
                use_cache=False)
            self.assertEqual(compiled['status'], 'compiled', compiled)
            vocab = root/'vocabulary.json'
            vocab.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+['EOS'], eos_id=256)))
            holes = HoleMasks(vocab, Tokenizer(), 257, max_value_bytes=32)
            try:
                session = Adversary(holes, seed)
                prepared = dict(case=dict(schema=schema, task='Extract requested values', source='', id='strict'),
                                compiled=compiled, compile_seconds=0)
                result = generate_sequential(session, prepared, holes, final_budget=None,
                    strict=True, mask_mode=2, measure_mass=measure, completion_policy=policy)
                return result, session
            finally:
                holes.close()

    def test_two_regex_holes_force_completion_without_shared_budget(self):
        string = dict(type='string', pattern='^a*b$', maxLength=4)
        result, session = self.run_schema(dict(type='object', properties={'x':string, 'y':string},
            required=['x','y'], additionalProperties=False))
        self.assertEqual(result['result']['status'], 'success', result)
        self.assertTrue(result['schema_valid'])
        self.assertEqual(len(session.calls), 2)
        self.assertIsNone(result['final_token_budget'])
        self.assertEqual(result['result']['value'], {'x':'aaab', 'y':'aaab'})

    def test_unique_strings_and_matching_counts(self):
        schemas = [
            dict(type='array', minItems=2, maxItems=3, uniqueItems=True,
                 items=dict(type='string', pattern='^[ab]{1,2}$', maxLength=2)),
            dict(type='array', minItems=2, maxItems=3, items={'enum':['a','b','c']},
                 contains={'const':'a'}, minContains=1, maxContains=1),
            dict(type='object', propertyNames={'enum':['a','bb','ccc']},
                 additionalProperties={'const':0}, minProperties=2, maxProperties=3),
        ]
        for schema in schemas:
            with self.subTest(schema=schema):
                result, _ = self.run_schema(schema)
                self.assertEqual(result['result']['status'], 'success', result)
                self.assertTrue(result['schema_valid'])

    def test_unconstrained_json_has_certified_completion(self):
        result, session = self.run_schema(True)
        self.assertEqual(result['result']['status'], 'success', result)
        self.assertTrue(result['schema_valid'])
        self.assertTrue(session.calls)

    def test_key_fallback_limits_unbounded_language_not_explicit_enum(self):
        for schema in [dict(type='object', additionalProperties={'const':0}),
                       dict(type='object', propertyNames={'enum':['','a']}, additionalProperties={'const':0})]:
            result, _ = self.run_schema(schema, {'max_key_bytes':2, 'max_properties':3})
            self.assertEqual(result['result']['status'], 'success', result)
            expected = {'':0, 'a':0} if 'propertyNames' in schema else {'':0}
            self.assertEqual(result['result']['value'], expected)

    def test_conditional_predicates_not_changed_by_default_limits(self):
        schema = dict(type='object', properties={'x':{'const':'a'*300}, 'y':{'const':1}},
                      required=['x'], additionalProperties=False,
                      **{'if':{'properties':{'x':{'type':'string'}},'required':['x']},
                         'then':{'required':['y']}})
        result, _ = self.run_schema(schema)
        self.assertEqual(result['result']['status'], 'success', result)
        self.assertEqual(result['result']['value']['y'], 1)

    def test_structured_unique_holes_and_syntax_shadow(self):
        import xgrammar as xg
        info = xg.TokenizerInfo([bytes([i]) for i in range(256)]+[b'EOS'], stop_token_ids=[256])
        schema = dict(type='array', minItems=2, maxItems=2, uniqueItems=True,
                      items=dict(type='object', properties={'x':{'enum':['a','b']}},
                                 required=['x'], additionalProperties=False))
        Tokenizer.eos_token_id = 256
        with patch.object(xg.TokenizerInfo, 'from_huggingface', return_value=info):
            result, _ = self.run_schema(schema)
        self.assertEqual(result['result']['status'], 'success', result)
        self.assertTrue(result['schema_valid'])
        self.assertGreater(result['mask_metrics']['steps'], 0)

    def test_many_holes_have_no_count_cutoff(self):
        properties = {str(i):{'type':'boolean'} for i in range(70)}
        result, session = self.run_schema(dict(type='object', properties=properties,
            required=list(properties), additionalProperties=False))
        self.assertEqual(result['result']['status'], 'success', result)
        self.assertEqual(len(session.calls), 70)

    def test_unbounded_unique_strings_use_local_defaults(self):
        result, _ = self.run_schema(dict(type='array', uniqueItems=True, minItems=2,
            items=dict(type='string', pattern='^[ab]+$')),
            {'max_value_bytes':8, 'max_items':3})
        self.assertEqual(result['result']['status'], 'success', result)
        self.assertLessEqual(len(result['result']['value']), 3)

    def test_random_allowed_trajectories_also_complete(self):
        schema = dict(type='array', minItems=2, maxItems=3, uniqueItems=True,
                      items=dict(type='string', pattern='^[ab]{1,2}$', maxLength=2))
        for seed in range(4):
            with self.subTest(seed=seed):
                result, _ = self.run_schema(schema, seed=seed)
                self.assertEqual(result['result']['status'], 'success', result)
                self.assertTrue(result['schema_valid'])


if __name__ == '__main__':
    unittest.main()
