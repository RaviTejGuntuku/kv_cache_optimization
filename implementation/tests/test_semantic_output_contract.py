"""Success must validate the actual returned JSON, even if native metadata differs."""
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from implementation.context_admission import ByteChatTokenizer
from implementation.semantic_question_generation import generate_semantic_questions
from implementation.tests.test_semantic_question_generation import ScriptedAnswers


class SerializedOutputContractTests(unittest.TestCase):
    def generate(self, wire):
        tokenizer = ByteChatTokenizer()
        session = ScriptedAnswers(tokenizer, [])
        native = MagicMock()
        native.__enter__.return_value = native
        native.receive.return_value = dict(status='success', value={'x': 1}, json_text=wire)
        case = dict(task='Extract x.', source='x is 1', schema=dict(
            type='object', properties={'x': dict(type='integer')},
            required=['x'], additionalProperties=False))
        with patch('implementation.semantic_question_generation.RuntimeSession', return_value=native):
            result = generate_semantic_questions(session, {'case': case},
                SimpleNamespace(vocabulary_bytes=[bytes([i]) for i in range(256)] + [b'']),
                SimpleNamespace(), 'unused')
        self.assertEqual(session.calls, [])
        return result

    def test_valid_serialization_is_preserved(self):
        wire = '{ "x" : 1.0 }'
        result = self.generate(wire)
        self.assertTrue(result['schema_valid'])
        self.assertEqual(result['output'], wire)

    def test_malformed_duplicate_and_non_json_wires_cannot_report_success(self):
        for wire in ('{"x":', '{"x":1,"x":2}', '{"x":NaN}', '{"x":1} trailing'):
            with self.subTest(wire=wire), self.assertRaisesRegex(
                    AssertionError, 'INVALID_SERIALIZED_SEMANTIC_SUCCESS'):
                self.generate(wire)

    def test_valid_metadata_cannot_hide_schema_invalid_document(self):
        for wire in ('{}', '{"x":"1"}', '{"x":1,"unexpected":2}'):
            with self.subTest(wire=wire), self.assertRaisesRegex(
                    AssertionError, 'SCHEMA_VIOLATING_SEMANTIC_SUCCESS'):
                self.generate(wire)


if __name__ == '__main__':
    unittest.main()
