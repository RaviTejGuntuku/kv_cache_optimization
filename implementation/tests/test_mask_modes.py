import math
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from implementation.mask_modes import MaskEngine, make_engine, syntax_schema


def fixed_mask(ids):
    def mask(scores, generated):
        out = torch.full_like(scores, -float('inf'))
        out[:, ids] = scores[:, ids]
        return out
    mask.cancelled = False
    def cancel():
        mask.cancelled = True
    mask.cancel = cancel
    return mask


class MaskModesTests(unittest.TestCase):
    def test_exact_mass_and_shadow(self):
        engine = MaskEngine(fixed_mask([0]), 'full', mode=2, temperature=1,
                            measure=True, shadow=fixed_mask([0, 1]))
        logits = torch.log(torch.tensor([.2, .3, .5]))
        original = logits.clone()
        engine.mask(logits)
        self.assertEqual(logits[0], original[0])
        self.assertTrue(torch.isneginf(logits[1:]).all())
        self.assertAlmostEqual(engine.metrics['removed_mass_sum'], .8, places=6)
        self.assertAlmostEqual(engine.metrics['syntax_removed_mass_sum'], .5, places=6)
        self.assertAlmostEqual(engine.metrics['additional_constraint_mass_sum'], .3, places=6)
        self.assertEqual(engine.metrics['argmax_blocked_steps'], 1)
        engine.accept(0)
        engine.mask(original.clone())
        self.assertAlmostEqual(engine.metrics['removed_mass_sum'], 1.6, places=6)
        self.assertEqual(engine.metrics['steps'], 2)

    def test_unmasked_and_disabled_measurement(self):
        for measure in (True, False):
            engine = make_engine(None, {}, 10, 0, measure=measure)
            logits = torch.tensor([1., 2., -float('inf')])
            before = logits.clone()
            engine.mask(logits)
            self.assertTrue(torch.equal(logits, before))
            self.assertEqual(engine.metrics['removed_mass_sum'], 0)
            self.assertEqual(engine.metrics['steps'], int(measure))

    def test_temperature_and_greedy_convention(self):
        engine = MaskEngine(fixed_mask([0]), 'full', mode=2, temperature=2, measure=True)
        engine.mask(torch.tensor([0., 2.]))
        self.assertAlmostEqual(engine.metrics['removed_mass_sum'], 1/(1+math.exp(-1)), places=6)
        greedy = MaskEngine(fixed_mask([0]), 'full', mode=2, temperature=0, measure=True)
        greedy.mask(torch.tensor([0., 2.]))
        self.assertEqual(greedy.metrics['distribution'], 'raw_logit_softmax_for_greedy')

    def test_token_and_eos_diagnostics_do_not_change_mask(self):
        engine = MaskEngine(fixed_mask([0, 2]), 'full', mode=2, temperature=0, measure=True)
        engine.eos_ids = {2}
        logits = torch.tensor([2., 5., 1.])
        engine.mask(logits)
        self.assertEqual(logits.tolist(), [2., -float('inf'), 1.])
        engine.accept(0)
        step = engine.metrics['per_step'][0]
        self.assertEqual(step['argmax_token'], 1)
        self.assertEqual(step['token'], 0)
        self.assertEqual(step['allowed_tokens'], 2)
        self.assertTrue(step['eos_allowed'])
        self.assertEqual(step['mask_sha256'], hashlib.sha256(bytes([1, 0, 1])).hexdigest())

    def test_subset_and_cleanup(self):
        full, syntax = fixed_mask([0, 1]), fixed_mask([0])
        engine = MaskEngine(full, 'full', mode=2, temperature=1, measure=True, shadow=syntax)
        with self.assertRaisesRegex(RuntimeError, 'NOT_SUBSET'):
            engine.mask(torch.zeros(3))
        engine.close()
        engine.close()
        self.assertTrue(full.cancelled and syntax.cancelled)

    def test_type_projection_removes_value_rules(self):
        schema = dict(type='array', minItems=2, maxItems=3, uniqueItems=True,
                      items=dict(type='string', minLength=4, pattern='^[A-Z]+$'))
        self.assertEqual(syntax_schema(schema), dict(type='array', items=dict(type='string')))
        self.assertEqual(syntax_schema({'oneOf': [{'type': 'number', 'minimum': 4},
                                                {'type': 'integer'}]}),
                         {'allOf': [{'anyOf': [{'type': 'number'}, {'type': 'integer'}]}]})
        with self.assertRaisesRegex(ValueError, 'RESOLVED'):
            syntax_schema({'$ref': '#/$defs/name'})

    def test_modes_construct_only_needed_masks(self):
        class Holes:
            max_value_bytes = 128
            def __init__(self):
                self.specs = []
            def make_native(self, spec, budget, decision):
                self.specs.append((spec, decision))
                return fixed_mask([0, 1])
            def make(self, decision, budget, allow_semantic_failure):
                self.assert_failure_disabled = not allow_semantic_failure
                return fixed_mask([0]), 'native_finite'
        holes = Holes()
        decision = dict(kind='CHOICE', options=['a', 'b'])
        engine = make_engine(holes, decision, 20, 1)
        self.assertEqual(holes.specs[-1][0]['kind'], 'number')
        self.assertNotIn('options', holes.specs[-1][1])
        engine.close()
        engine = make_engine(holes, decision, 20, 2)
        self.assertTrue(holes.assert_failure_disabled)
        self.assertIsNotNone(engine.shadow)
        engine.close()
        engine = make_engine(holes, decision, 20, 2, measure=False)
        self.assertIsNone(engine.shadow)
        engine.close()

    def test_invalid_configuration(self):
        for mode in (-1, 3, True, '2'):
            with self.assertRaises(ValueError):
                make_engine(None, {}, 10, mode)
        for temperature in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                make_engine(None, {}, 10, 0, temperature=temperature)

    def test_failed_shadow_setup_releases_full_mask(self):
        full = fixed_mask([0])
        class Holes:
            def make(self, *args, **kwargs):
                return full, 'native'
        with patch('implementation.mask_modes._syntax_mask', side_effect=ValueError('unsupported')):
            with self.assertRaises(ValueError):
                make_engine(Holes(), {}, 10, 2)
        self.assertTrue(full.cancelled)

    def test_native_choice_and_string_modes(self):
        from implementation.live_comparison import HoleMasks
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vocab.json'
            path.write_text(json.dumps(dict(vocabulary=['0', '1', '2', '"', 'a', 'EOS'], eos_id=5)))
            holes = HoleMasks(path, None, 6, max_value_bytes=32)
            self.addCleanup(holes.close)
            choice = dict(kind='CHOICE', options=['ground', 'air'])
            for mode in (0, 1, 2):
                engine = make_engine(holes, choice, 8, mode)
                try:
                    scores = torch.zeros(6)
                    engine.mask(scores)
                    self.assertEqual(bool(torch.isfinite(scores[2])), mode != 2)
                finally:
                    engine.close()

            decision = dict(kind='VALUE', schema_constraints=dict(type='string', minLength=2),
                            max_value_bytes=32)
            for mode in (1, 2):
                engine = make_engine(holes, decision, 8, mode)
                try:
                    engine.mask(torch.zeros(6))
                    engine.accept(3)
                    engine.mask(torch.zeros(6))
                    engine.accept(4)
                    scores = torch.zeros(6)
                    engine.mask(scores)
                    self.assertEqual(bool(torch.isfinite(scores[3])), mode == 1)
                finally:
                    engine.close()

    def test_full_fallback_is_rejected_and_closed(self):
        fallback = fixed_mask([0])
        class Holes:
            def make(self, *args, **kwargs):
                return fallback, 'syntax_only_json'
        with self.assertRaisesRegex(ValueError, 'FULL_HOLE_MASK_UNAVAILABLE'):
            make_engine(Holes(), {}, 10, 2, measure=False)
        self.assertTrue(fallback.cancelled)

    def test_native_numeric_and_array_dfa_with_eos_subset(self):
        import xgrammar as xg
        from implementation.live_comparison import HoleMasks

        def language(words):
            rows = [[-1] * 128]
            accepting = [False]
            for word in words:
                state = 0
                for ch in word:
                    if rows[state][ord(ch)] < 0:
                        rows[state][ord(ch)] = len(rows)
                        rows.append([-1] * 128)
                        accepting.append(False)
                    state = rows[state][ord(ch)]
                accepting[state] = True
            return dict(transitions=rows, accepting=accepting)

        vocabulary = ['0', '5', '10', '6', '[', '"a"', ',', '"b"', ']',
                      '["a","b"]', '["a","a"]', 'EOS']
        class Tokenizer:
            eos_token_id = len(vocabulary) - 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vocab.json'
            path.write_text(json.dumps(dict(vocabulary=vocabulary, eos_id=Tokenizer.eos_token_id)))
            holes = HoleMasks(path, Tokenizer(), len(vocabulary), max_value_bytes=32)
            self.addCleanup(holes.close)
            numeric = dict(kind='VALUE', schema_constraints=dict(type='integer', minimum=0,
                           maximum=10, multipleOf=5), byte_dfa=language(['0', '5', '10']),
                           max_value_bytes=32)
            for mode in (1, 2):
                engine = make_engine(holes, numeric, 16, mode)
                try:
                    scores = torch.zeros(len(vocabulary))
                    engine.mask(scores)
                    self.assertEqual(bool(torch.isfinite(scores[3])), mode == 1)
                    self.assertFalse(bool(torch.isfinite(scores[-1])))
                    engine.accept(2)
                    scores = torch.zeros(len(vocabulary))
                    engine.mask(scores)
                    self.assertTrue(bool(torch.isfinite(scores[-1])))
                finally:
                    engine.close()

            array = dict(kind='VALUE', schema_constraints=dict(type='array', items=dict(type='string'),
                         minItems=2, maxItems=2, uniqueItems=True),
                         byte_dfa=language(['["a","b"]']), max_value_bytes=32)
            # Use a real XGrammar grammar/matcher with the same raw vocabulary as
            # the native mask; avoid downloading a HuggingFace tokenizer fixture.
            info = xg.TokenizerInfo(vocabulary, stop_token_ids=[Tokenizer.eos_token_id])
            with patch.object(xg.TokenizerInfo, 'from_huggingface', return_value=info):
                for mode in (1, 2):
                    engine = make_engine(holes, array, 16, mode)
                    try:
                        scores = torch.zeros(len(vocabulary))
                        engine.mask(scores)
                        self.assertTrue(bool(torch.isfinite(scores[9])))
                        self.assertEqual(bool(torch.isfinite(scores[10])), mode == 1)
                        self.assertFalse(bool(torch.isfinite(scores[-1])))
                        # Check every boundary of the multi-token valid prefix,
                        # including EOS membership and the shadow subset guard.
                        for token in (4, 5, 6, 7, 8):
                            engine.accept(token)
                            scores = torch.zeros(len(vocabulary))
                            engine.mask(scores)
                        self.assertTrue(bool(torch.isfinite(scores[-1])))
                    finally:
                        engine.close()

    def test_object_syntax_preserves_order_optional_and_additional_keys(self):
        import xgrammar as xg
        from implementation.live_comparison import HoleMasks
        vocabulary = ['{"b":2,"a":1}', '{"a":1}', '{"z":0}', '{}',
                      '{"a":"wrong type"}', 'EOS']
        class Tokenizer:
            eos_token_id = len(vocabulary) - 1
        schema = dict(type='object', properties={'a': {'type': 'integer'},
                                                'b': {'type': 'integer'}},
                      required=['a', 'b'], additionalProperties=False)
        decision = dict(kind='VALUE', schema_constraints=schema,
                        response_codec='json_object_text', max_value_bytes=128)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vocab.json'
            path.write_text(json.dumps(dict(vocabulary=vocabulary, eos_id=Tokenizer.eos_token_id)))
            holes = HoleMasks(path, Tokenizer(), len(vocabulary), max_value_bytes=128)
            self.addCleanup(holes.close)
            info = xg.TokenizerInfo(vocabulary, stop_token_ids=[Tokenizer.eos_token_id])
            with patch.object(xg.TokenizerInfo, 'from_huggingface', return_value=info):
                engine = make_engine(holes, decision, 8, 1)
                try:
                    scores = torch.zeros(len(vocabulary))
                    engine.mask(scores)
                    self.assertTrue(torch.isfinite(scores[:4]).all())
                    self.assertFalse(bool(torch.isfinite(scores[4])))
                    self.assertFalse(bool(torch.isfinite(scores[5])))
                    engine.accept(0)
                    scores = torch.zeros(len(vocabulary))
                    engine.mask(scores)
                    self.assertTrue(bool(torch.isfinite(scores[5])))
                finally:
                    engine.close()



if __name__ == '__main__':
    unittest.main()
