"""Raw lexemes must survive compiler input, references, and feasibility checks."""
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from implementation.run_semantic_tasks import COMPILER, RUNTIME, exact_json


class ExactSchemaNumbers(unittest.TestCase):
    def compile_text(self,text):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'schema.json';path.write_text(text)
            run=subprocess.run([str(COMPILER),str(path),'8192'],capture_output=True,text=True)
            self.assertIn(run.returncode,[0,1],run.stderr)
            return json.loads(run.stdout,parse_float=Decimal)

    def test_source_numbers_are_never_rounded(self):
        schema='{"type":"boolean","examples":[9007199254740993,0.10000000000000000001,1e-10000,1e10000]}'
        result=self.compile_text(schema)
        self.assertEqual(result['status'],'compiled')
        self.assertEqual(result['artifact']['source_schema'],json.loads(schema,parse_float=Decimal))
        self.assertEqual(result['artifact']['plan']['values'],[False,True])
        with tempfile.TemporaryDirectory() as directory:
            artifact=Path(directory)/'artifact.json';answers=Path(directory)/'answers.json'
            artifact.write_text(exact_json(result['artifact']));answers.write_text('[0]')
            run=subprocess.run([str(RUNTIME),str(artifact),str(answers)],capture_output=True,text=True)
            self.assertEqual(json.loads(run.stdout)['value'],False,run.stdout)

    def test_exact_contradictions_including_static_references(self):
        for constraints in [
            '"minimum":0.10000000000000000001,"maximum":0.1',
            '"minimum":9007199254740993,"maximum":9007199254740992',
            '"minimum":1e-10000,"maximum":0',
            '"minimum":1e10000,"maximum":9e9999',
            '"minimum":0.1,"exclusiveMaximum":0.100',
        ]:
            body='{"type":"number",'+constraints+'}'
            self.assertEqual(self.compile_text(body)['code'],'UNSATISFIABLE_SCHEMA')
            schema='{"$defs":{"amount":'+body+'},"type":"object","properties":{"amount":{"$ref":"#/$defs/amount"}},"required":["amount"]}'
            self.assertEqual(self.compile_text(schema)['code'],'UNSATISFIABLE_SCHEMA')

    def test_valid_intervals_remain_pending_until_a_constructor_exists(self):
        for constraints in ['"minimum":0.1,"maximum":0.10000000000000000001',
                            '"minimum":0,"maximum":1e-10000',
                            '"minimum":1e10000,"maximum":2e10000',
                            '"multipleOf":1e-10000']:
            self.assertEqual(self.compile_text('{"type":"number",'+constraints+'}')['code'],'CONSTRUCTION_UNAVAILABLE')

    def test_invalid_numeric_assertions_fail_before_construction(self):
        for assertion in ['"multipleOf":0','"multipleOf":-0.01','"minimum":"0.1"','"exclusiveMaximum":true']:
            self.assertEqual(self.compile_text('{"type":"number",'+assertion+'}')['code'],'INVALID_SCHEMA')
