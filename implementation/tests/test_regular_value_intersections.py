"""Exact value-pattern products, including conditional narrowing and budgets."""
import itertools
import json
import unittest

from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.tests import test_regular_language as regular
from implementation.mask_client import MaskClient
from implementation.probe_generation import probe


class RegularValueIntersections(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile
    accepts = regular.RegexTests.accepts

    def test_allof_preserves_entire_intersection(self):
        schemas = [
            {'type': 'string', 'allOf': [{'pattern': 'a'}, {'pattern': 'b'}]},
            {'type': 'string', 'pattern': 'a', 'minLength': 2, 'allOf': [
                {'pattern': 'b', 'maxLength': 3}, {'pattern': '^[ab]*$'}]},
            {'allOf': [{'type': 'string', 'pattern': 'a'}, {'allOf': [
                {'pattern': 'b'}, {'minLength': 2, 'maxLength': 3}]}]},
            {'type': 'string', 'allOf': [{'pattern': '😀'}, {'pattern': 'a'},
                                         {'maxLength': 2}]},
        ]
        values = [''.join(xs) for n in range(4)
                  for xs in itertools.product(['a', 'b', '😀'], repeat=n)]
        for schema in schemas:
            result = self.compile(schema)
            self.assertEqual(result['status'], 'compiled', result)
            artifact = result['artifact']
            oracle = Draft202012Validator(schema)
            for value in values:
                valid = oracle.is_valid(value)
                self.assertEqual(self.accepts(artifact['plan'], value), valid, (schema, value))
            for value in ['ab', 'ba', 'a', '😀a']:
                result = self.call(finite.RUNTIME, artifact, [value])
                self.assertEqual(result['status'] == 'success', oracle.is_valid(value), (schema, value, result))

    def test_empty_and_byte_limited_are_distinct(self):
        empty = {'type': 'string', 'allOf': [{'pattern': '^a$'}, {'pattern': '^b$'}]}
        self.assertEqual(self.compile(empty)['code'], 'UNSATISFIABLE_SCHEMA')
        schema = {'type': 'string', 'allOf': [{'pattern': 'a'}, {'pattern': 'b'}]}
        self.assertEqual(self.compile(schema, 3)['code'], 'NO_INSTANCE_WITHIN_LIMITS')
        result = self.compile(schema, 4)
        self.assertEqual(result['status'], 'compiled', result)
        for value in ['ab', 'ba']:
            self.assertEqual(self.call(finite.RUNTIME, result['artifact'], [value])['value'], value)

    def test_conditional_narrows_existing_value_pattern(self):
        schema = {'type': 'object', 'properties': {
            'mode': {'type': 'boolean'}, 'value': {'type': 'string', 'pattern': 'a'}},
            'required': ['mode', 'value'], 'additionalProperties': False,
            'if': {'properties': {'mode': {'const': True}}, 'required': ['mode']},
            'then': {'properties': {'value': {'pattern': 'b'}}},
            'else': {'properties': {'value': {'pattern': 'c'}}}}
        result = self.compile(schema)
        self.assertEqual(result['status'], 'compiled', result)
        for mode, value in [(True, 'ab'), (True, 'ba'), (False, 'ac'),
                            (True, 'a'), (False, 'ab'), (False, 'ca')]:
            instance = {'mode': mode, 'value': value}
            result = probe(dict(id='conditional-pattern-product', schema=schema,
                                task='Use the supplied fields.', source='', max_output_bytes=100), instance)
            self.assertEqual(result['accepted_value'], Draft202012Validator(schema).is_valid(instance), result)

    def test_product_token_mask_has_budgeted_completions(self):
        schema = {'type': 'string', 'maxLength': 2,
                  'allOf': [{'pattern': 'a'}, {'pattern': 'b'}]}
        plan = self.compile(schema)['artifact']['plan']
        vocab = ['"', 'a', 'b', '"a', 'ab', 'b"', 'EOS']
        eos = 6
        path = self.path / 'vocab.json'
        path.write_text(json.dumps(dict(vocabulary=vocab, eos_id=eos)))
        with MaskClient(path) as client:
            self.assertEqual(client.command(op='compile', id='product',
                spec=dict(kind='dfa', byte_dfa=plan, max_value_bytes=4))['status'], 'compiled')
            serial = 0
            for budget in [2, 3, 4, 5]:
                accepted = [seq + (eos,) for n in range(budget)
                            for seq in itertools.product(range(eos), repeat=n)
                            if ''.join(vocab[t] for t in seq) in ['"ab"', '"ba"']]
                prefixes = {s[:i] for s in accepted for i in range(len(s) + 1)} | {()}
                for prefix in prefixes:
                    serial += 1
                    ident = str(serial)
                    state = client.command(op='start', id=ident, domain='product', max_tokens=budget, max_value_bytes=4)
                    for token in prefix:
                        state = client.command(op='accept', id=ident, token=token,
                            position=state['position'], generation=state['generation'])
                    expected = sorted({s[len(prefix)] for s in accepted
                        if len(s) > len(prefix) and s[:len(prefix)] == prefix})
                    self.assertEqual(state['allowed'], expected, (budget, prefix, state))
                    client.command(op='cancel', id=ident, generation=state['generation'])

    def test_unsupported_regex_and_key_overlap_stay_rejected(self):
        for schema in [
            {'type': 'string', 'allOf': [{'pattern': 'a'}, {'pattern': '(?=b)'}]},
            {'type': 'object', 'patternProperties': {'a': {'type': 'string'}, 'b': {'type': 'string'}}},
        ]:
            self.assertEqual(self.compile(schema)['status'], 'error')
