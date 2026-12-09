import json
from pathlib import Path
import unittest

from implementation.gpu.demo_server import validate_request, validation, examples


class DemoContractTests(unittest.TestCase):
    def setUp(self):
        self.flight = examples()[0]

    def test_flight_conditional_failure_is_not_reported_as_valid_json_success(self):
        result = validation(self.flight['schema'], '{"action":"rebook","seats":2,"flightId":"flt_7319"}')
        self.assertTrue(result['json_valid'])
        self.assertFalse(result['schema_valid'])
        self.assertEqual({e['keyword'] for e in result['errors']}, {'required', 'not'})

    def test_correct_flight_and_invalid_json_are_distinct(self):
        self.assertTrue(validation(self.flight['schema'], '{"action":"rebook","seats":2,"offerId":"off_4821"}')['schema_valid'])
        self.assertFalse(validation(self.flight['schema'], '```json\n{}\n```')['json_valid'])

    def test_input_does_not_forward_reference_or_extra_fields(self):
        request = validate_request(dict(prompt='hello', schema={}, reference={'answer':42}))
        self.assertNotIn('reference', request)
        self.assertEqual(request['max_hole_tokens'], 4096)

    def test_remote_refs_and_invalid_limits_reject_before_gpu(self):
        for schema in [{'$ref':'https://example.org/schema'}, {'type':'nonsense'}]:
            with self.assertRaises(Exception):
                validate_request(dict(prompt='hello', schema=schema))
        for limit in [0, 4097, True]:
            with self.assertRaises(ValueError):
                validate_request(dict(prompt='hello', schema={}, max_hole_tokens=limit))

    def test_examples_use_full_original_schemas(self):
        root = Path(__file__).resolve().parents[2]
        corpus = json.loads((root/'experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
        by_id = {t['id']:t for t in corpus}
        for example in examples()[1:]:
            validate_request(example)
            if example['id'] in by_id:
                self.assertEqual(example['schema'], by_id[example['id']]['schema'])
                self.assertEqual(example['prompt'], by_id[example['id']]['input']['prompt_or_description'])

    def test_budget_example_reaches_admission_without_reference_leakage(self):
        example = next(e for e in examples() if e['id'] == 'one-token-budget')
        request = validate_request(example)
        self.assertEqual(request['max_hole_tokens'], 1)
        self.assertEqual(set(request), {'prompt', 'schema', 'max_hole_tokens'})
        self.assertTrue(validation(example['schema'], '{"message":"abcdefghijklmnopqrst"}')['schema_valid'])

    def test_unsupported_example_is_satisfiable_json_schema(self):
        example = next(e for e in examples() if e['id'] == 'unsupported-lookahead')
        self.assertTrue(validation(example['schema'], '"DEMO"')['schema_valid'])


if __name__ == '__main__':
    unittest.main()
