"""Semantic answers containing legal JSON whitespace retain NDJSON framing."""
from decimal import Decimal
import json
import subprocess
import unittest

from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.run_semantic_tasks import exact_json


class SemanticResponseFraming(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def check_answer(self, schema, wire, kind):
        compiled = self.compile(schema)
        self.assertEqual(compiled['status'], 'compiled', compiled)
        artifact = self.path / 'artifact.json'
        artifact.write_text(exact_json(compiled['artifact']))
        commands = json.dumps({'op': 'start'}) + '\n' + json.dumps(wire) + '\n'
        result = subprocess.run(
            [str(finite.RUNTIME), str(artifact), '--interactive-semantic-ready'],
            input=commands, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 3, result.stdout)
        self.assertEqual(json.loads(lines[0]), {'status': 'ready'})
        self.assertEqual(json.loads(lines[1])['kind'], kind)
        response = json.loads(lines[2], parse_float=Decimal)
        expected = json.loads(wire, parse_float=Decimal)
        self.assertEqual(response['status'], 'success')
        self.assertEqual(response['value'], expected)
        self.assertEqual(response['output_bytes'], len(wire.encode()))
        Draft202012Validator(schema).validate(response['value'])
        return lines[2]

    def test_multiline_list_preserves_string_whitespace_and_escapes(self):
        self.check_answer(
            {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 2},
            '\n [\n\t"a b\\n\\t\\\"c",\r\n"snow 雪"\n ]', 'LIST_VALUE')

    def test_multiline_map_preserves_exact_decimal_lexeme(self):
        literal = '0.12345678901234567890123456789'
        raw = self.check_answer(
            {'type': 'object', 'additionalProperties': {'type': 'number'},
             'minProperties': 1, 'maxProperties': 2},
            '\n{\t"a": ' + literal + ',\n"b":1.2300}', 'MAP_VALUE')
        self.assertIn(literal, raw)
        self.assertIn('1.2300', raw)


if __name__ == '__main__':
    unittest.main()
