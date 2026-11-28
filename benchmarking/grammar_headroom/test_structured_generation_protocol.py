import itertools
import json
import unittest
from pathlib import Path

from jsonschema.validators import validator_for

from .structured_generation_protocol import MODELS, normalize, plan, rng_seed, score, tasks


class ProtocolTests(unittest.TestCase):
    def test_grid_and_rng(self):
        self.assertEqual([m for m, _ in MODELS], ['Qwen/Qwen3-8B'])
        for phase, count in [('primary', 96), ('warm', 96), ('pilot', 20)]:
            rows = plan(phase)
            self.assertEqual(len(rows), count)
            self.assertEqual(len({r['attempt_id'] for r in rows}), count)
            self.assertEqual({r['seed'] for r in rows}, {0})
        self.assertNotEqual(rng_seed('m', 't', 0, 'reasoning'), rng_seed('m', 't', 0, 'final'))

    def test_serialization_taxonomy(self):
        for text, kind in [('```json\n{}\n```', 'markdown_or_prose'),
                           ('{"a":1,"a":2}', 'duplicate_key'), ('NaN', 'non_json_constant'),
                           ('"\\q"', 'escape')]:
            self.assertEqual(score(text, {})['errors'][0]['kind'], kind)
        self.assertEqual(score('{}', {'required':['a']})['status'], 'schema_error')

    def test_format_property_is_not_annotation(self):
        schema = {'type':'object', 'properties':{'format':{'type':'string', 'format':'uuid'}}}
        normalized, _ = normalize(schema)
        self.assertIn('format', normalized['properties'])
        self.assertNotIn('format', normalized['properties']['format'])

    def test_presence_xor_exhaustive(self):
        schema = {'type':'object', 'properties':{k:{'type':'integer'} for k in ['a','b','c']},
                  'additionalProperties':False, 'oneOf':[{'required':['a']},{'required':['b']}]}
        normalized, edits = normalize(schema)
        a, b = validator_for(schema)(schema), validator_for(normalized)(normalized)
        for values in itertools.product([None, 0, 'wrong'], repeat=3):
            instance = {k:v for k,v in zip(['a','b','c'], values) if v is not None}
            self.assertEqual(a.is_valid(instance), b.is_valid(instance))
        self.assertTrue(any(e['rule']=='closed-object-presence-xor' for e in edits))

    def test_frozen_examples(self):
        for task in tasks():
            original = json.loads(Path(task['schema_path']).read_text())
            normalized, edits = normalize(original)
            examples = json.loads(Path(task['examples_path']).read_text())
            a, b = validator_for(original)(original), validator_for(normalized)(normalized)
            for value in examples['valid']+[e['instance'] for e in examples['invalid']]:
                self.assertEqual(a.is_valid(value), b.is_valid(value), task['task_id'])
            self.assertEqual(original, json.loads(Path(task['schema_path']).read_text()))


if __name__ == '__main__':
    unittest.main()
