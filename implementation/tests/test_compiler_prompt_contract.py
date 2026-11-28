"""Compiler-to-renderer contract tests; native schema plan stays independent."""
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from implementation.concise_hole_prompt import render_with_stats
from implementation.tests.test_concise_hole_prompt import packet

ROOT = Path(__file__).resolve().parents[2]
COMPILER = Path(os.environ.get('SCHEMA_COMPILER', ROOT / 'implementation/_build/default/compiler/compile.exe'))
RUNTIME = Path(os.environ.get('SCHEMA_RUNTIME', ROOT / 'implementation/build/schema-runtime'))


class CompilerPromptContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'schema.json'
            path.write_text('{"const":"fixed"}')
            output = subprocess.run([str(COMPILER), str(path), '1024'], capture_output=True, text=True, check=True)
            cls.compiled = json.loads(output.stdout)
            cls.contract = cls.compiled['prompt_contract']

    def test_contract_is_additive_outside_native_artifact(self):
        self.assertEqual(self.contract['version'], 'compiler-hole-contract-v1')
        self.assertNotIn('prompt_contract', self.compiled['artifact'])
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / 'artifact.json'
            answers = Path(directory) / 'answers.json'
            artifact.write_text(json.dumps(self.compiled['artifact']))
            answers.write_text('[]')
            output = subprocess.run([str(RUNTIME), str(artifact), str(answers)], capture_output=True, text=True, check=True)
            result = json.loads(output.stdout)
            self.assertEqual(result['status'], 'success')
            self.assertEqual(result['value'], 'fixed')

    def test_all_compiler_templates_match_runtime_codecs(self):
        for kind, codec in [('CHOICE', 'index'), ('PRESENCE', 'presence_index'),
                            ('VALUE', 'json_value'), ('LIST', 'json_list'),
                            ('COUNT', 'count'), ('GROUP', 'tuple'),
                            ('CHECK_EVIDENCE', 'confirmation')]:
            with self.subTest(kind=kind):
                p = packet()
                p.update(breakpoint=kind, response_codec=codec)
                default, _ = render_with_stats(p)
                text, stats = render_with_stats(p, contract=self.contract)
                self.assertEqual(default, text)
                self.assertEqual(stats['compiler_contract_version'], 'compiler-hole-contract-v1')
                self.assertEqual(len(stats['compiler_contract_sha256']), 64)

    def test_compiler_stem_is_used_not_python_fallback(self):
        contract = copy.deepcopy(self.contract)
        contract['templates']['CHOICE']['question'] = 'Select the supplied alternative at {target}.'
        text, _ = render_with_stats(packet(), contract=contract)
        self.assertIn('Question: Select the supplied alternative at /item.', text)

    def test_compiler_summary_depth_is_used(self):
        contract = copy.deepcopy(self.contract)
        contract['context_policy']['schema_summary_depth'] = 0
        p = packet()
        p['schema_constraints']['local'] = {'properties': {'x': {'type': 'string'}}}
        text, _ = render_with_stats(p, contract=contract)
        self.assertIn('"field_names":["x"]', text)
        self.assertNotIn('"fields":', text)

    def test_incompatible_contracts_fail_explicitly(self):
        mutations = [lambda c: c.update(version='unknown'),
                     lambda c: c.update(renderer='unknown'),
                     lambda c: c['templates']['CHOICE'].update(response_codec='count'),
                     lambda c: c['templates']['CHOICE'].pop('question'),
                     lambda c: c['context_policy'].update(task_and_source='truncate'),
                     lambda c: c['context_policy'].update(schema_summary_depth=-1)]
        for mutate in mutations:
            contract = copy.deepcopy(self.contract)
            mutate(contract)
            with self.assertRaises(ValueError):
                render_with_stats(packet(), contract=contract)

    def test_old_packet_without_contract_remains_supported(self):
        _, stats = render_with_stats(packet())
        self.assertIsNone(stats['compiler_contract_version'])
        self.assertIsNone(stats['compiler_contract_sha256'])


if __name__ == '__main__':
    unittest.main()
