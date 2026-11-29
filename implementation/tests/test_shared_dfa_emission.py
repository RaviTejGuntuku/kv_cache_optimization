"""Shared DFA leaves preserve native execution, budgets, and model handoffs."""
import copy
import json
import subprocess
import unittest
from implementation.tests import test_finite as finite


class SharedDfaEmission(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call

    def artifact(self):
        properties = {f'n{i}': {'type': 'integer', 'minimum': 0, 'maximum': 9}
                      for i in range(3)}
        properties.update({f's{i}': {'type': 'string', 'pattern': '^[ab]+$',
                                    'minLength': 1, 'maxLength': 3}
                           for i in range(3)})
        schema = {'type': 'object', 'properties': properties,
                  'required': list(properties), 'additionalProperties': False}
        source = self.path / 'schema.json'
        source.write_text(json.dumps(schema))
        # Emitted sharing calls are not schema recursion and must work at zero.
        process = subprocess.run([str(finite.COMPILER), str(source), '512', 'null',
                                  '{"max_recursive_calls":0}'], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        artifact = json.loads(process.stdout)['artifact']
        self.assertEqual(artifact['max_recursive_calls'], 0)
        self.assertEqual(len(artifact['procedures']), 2)
        return artifact

    def expanded(self, artifact):
        def expand(value):
            if isinstance(value, dict):
                if value.get('op') == 'call':
                    body = artifact['procedures'][value['procedure']]
                    self.assertEqual(body['min_bytes'], value['min_bytes'])
                    return expand(body)
                return {key: expand(child) for key, child in value.items()}
            if isinstance(value, list):
                return [expand(child) for child in value]
            return value
        result = copy.deepcopy(artifact)
        result['plan'] = expand(artifact['plan'])
        result['procedures'] = []
        return result

    def test_repeated_leaf_handoffs_and_outputs_equal_inline_execution(self):
        shared = self.artifact()
        inline = self.expanded(shared)
        responses = ['1', '2', '3', 'a', 'ab', 'b']
        for count in range(len(responses) + 1):
            self.assertEqual(self.call(finite.RUNTIME, shared, responses[:count]),
                             self.call(finite.RUNTIME, inline, responses[:count]))
        result = self.call(finite.RUNTIME, shared, responses)
        self.assertEqual(result['status'], 'success')
        self.assertEqual(result['value'], dict(n0=1, n1=2, n2=3, s0='a', s1='ab', s2='b'))
        for responses in [['1', '10'], ['1', '2', '3', 'a', 'c']]:
            a = self.call(finite.RUNTIME, shared, responses)
            self.assertEqual(a, self.call(finite.RUNTIME, inline, responses))
            self.assertEqual(a['code'], 'MODEL_OUTPUT_INVALID')

    def test_shared_leaf_costs_preserve_tight_output_budget(self):
        shared = self.artifact()
        shared['max_output_bytes'] = shared['plan']['min_bytes']
        inline = self.expanded(shared)
        answers = ['0', '0', '0', 'a', 'a', 'a']
        result = self.call(finite.RUNTIME, shared, answers)
        self.assertEqual(result, self.call(finite.RUNTIME, inline, answers))
        self.assertEqual(result['status'], 'success')
        shared['max_output_bytes'] -= 1
        self.assertEqual(self.call(finite.RUNTIME, shared, [])['code'], 'INVALID_ARTIFACT')

    def test_shared_calls_are_verified_before_generation(self):
        artifact = self.artifact()
        for target in [-1, len(artifact['procedures'])]:
            bad = copy.deepcopy(artifact)
            bad['plan']['slots'][1]['plan']['procedure'] = target
            self.assertEqual(self.call(finite.RUNTIME, bad, [])['code'], 'INVALID_ARTIFACT')
        bad = copy.deepcopy(artifact)
        cost = bad['procedures'][0]['min_bytes']
        bad['procedures'][0] = {'op': 'call', 'procedure': 0, 'min_bytes': cost}
        self.assertEqual(self.call(finite.RUNTIME, bad, [])['code'], 'INVALID_ARTIFACT')


if __name__ == '__main__':
    unittest.main()
