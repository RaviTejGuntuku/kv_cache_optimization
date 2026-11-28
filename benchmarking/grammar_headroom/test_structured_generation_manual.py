import ast
import json
from pathlib import Path
import re
import time
import unittest

import lmql
from jsonschema.validators import validator_for
from lmql.ops.regex import Regex
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from .structured_generation_manual import ManualAdapter, load_program, load_patterns
from .structured_generation_session import Session


class ManualProgramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',
            revision='b968826d9c46dd6066d109eabc6255188de91218', local_files_only=True)
        cls.model = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=32,
            intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
            eos_token_id=151645)).eval()
        cls.model.generation_config.eos_token_id = [151645, 151643]

    def test_missing_program_is_not_claimed_as_library_noncoverage(self):
        with self.assertRaisesRegex(RuntimeError, 'not prepared'):
            load_program('benchmark-stress-999')

    def test_35_scalar_native_regex_prefixes(self):
        patterns, _ = load_patterns('benchmark-stress-35')
        valid = {
            'STRING': ['""', '"a\\u000ab"', '"a\\"b"', '"a\\\\b"', '"\\ud800"'],
            'PATH_BODY': ['', '.a', '\\u000d.a', '\\ud800'],
            'IGLU': ['"iglu:a/b/c/1-0-0"', '"iglu:a/b/c/*-*-*"', '"iglu:a/b/c/1-0-0\\u000a"'],
        }
        invalid = {
            'STRING': ['"unterminated', '"bad\\x"', '"bad\nline"'],
            'PATH_BODY': ['\\n.a', '\\n'],
            'IGLU': ['"iglu:a/b/1-0-0"', '"iglu:a/b/c/0-0-0"'],
        }
        for name, examples in valid.items():
            for text in examples:
                with self.subTest(name=name, text=text):
                    self.assertIsNotNone(re.fullmatch(patterns[name], text))
                    # The native regex engine supplies follow sets by derivatives.
                    for n in range(len(text)+1):
                        derivative = Regex(patterns[name]).d(text[:n])
                        self.assertIsNotNone(derivative)
                        self.assertTrue(derivative.fullmatch(text[n:]))
        for name, examples in invalid.items():
            for text in examples:
                with self.subTest(name=name, invalid=text):
                    self.assertFalse(Regex(patterns[name]).fullmatch(text))

    def test_35_finite_choices_use_native_regex_without_losing_alternatives(self):
        source, _, _ = load_program('benchmark-stress-35')
        choices = {
            'EMIT': ['true', 'false'], 'ENABLED': ['true', 'false'],
            'START': [']', '{'], 'BRANCH': ['"pojo"', '"json"'],
            'POJO': ['"'+s+'"' for s in ['user_id','user_ipaddress','user_fingerprint','domain_userid',
                'network_userid','ip_organization','ip_domain','tr_orderid','ti_orderid','mkt_term',
                'mkt_content','se_category','se_action','se_label','se_property','mkt_clickid',
                'refr_domain_userid','domain_sessionid']],
            'FIELD': ['"contexts"', '"derived_contexts"', '"unstruct_event"'],
            'HASH': ['"'+s+'"' for s in ['MD2','MD5','SHA-1','SHA-256','SHA-384','SHA-512']],
            'TAIL': [',', ']'], 'PATHEND': ['"', '\\u000a"'],
        }
        for line in source.splitlines():
            if ' where ' not in line:
                continue
            call = ast.parse(line.rsplit(' where ', 1)[1], mode='eval').body
            variable = call.args[0].id
            if variable not in choices:
                continue
            patterns, _ = load_patterns('benchmark-stress-35')
            pattern = patterns[ast.literal_eval(call.args[1].slice)]
            for text in choices[variable]:
                for i in range(len(text)+1):
                    with self.subTest(variable=variable, text=text, prefix=i):
                        derivative = Regex(pattern).d(text[:i])
                        self.assertIsNotNone(derivative)
                        self.assertTrue(derivative.fullmatch(text[i:]))

    def test_35_native_program_scaffold_and_all_entry_branches(self):
        # CPU-only control-flow fixtures, NOT generated benchmark results.
        # Restrict choices only in the in-memory test query so execution follows
        # each branch predictably. The saved study program is never modified.
        tokenizer, model = self.tokenizer, self.model
        original = json.loads(Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-35.schema.json').read_text())
        validator = validator_for(original)(original)
        for branch in ('empty', 'pojo', 'json', 'json-lf'):
            with self.subTest(branch=branch):
                session = Session(model, tokenizer, 'Qwen/Qwen3-8B', time.monotonic()+30)
                adapter = ManualAdapter('benchmark-stress-35', tokenizer, session)
                source = adapter.query_source
                choices = dict(EMIT='true', ENABLED='false', NAME='""', SALT='"salt"',
                    VENDOR='"vendor"', START=']' if branch=='empty' else '{',
                    BRANCH='"'+('json' if branch.startswith('json') else branch)+'"', POJO='"user_id"', FIELD='"contexts"',
                    PATHBODY='' if branch=='json-lf' else '.a', PATHEND='\\u000a"' if branch=='json-lf' else '"', CRITERION='"iglu:a/b/c/1-0-0\\u000a"' if branch=='json-lf' else '"iglu:a/b/c/1-0-0"', TAIL=']', HASH='"MD5"')
                lines = []
                for line in source.splitlines():
                    if ' where ' in line:
                        statement, constraint = line.rsplit(' where ', 1)
                        variable = re.search(r'\[([A-Z]+)\]', statement).group(1)
                        line = statement+' where ('+constraint+') and REGEX('+variable+', FIXTURE['+repr(variable)+'])'
                    lines.append(line)
                adapter.query_inputs['FIXTURE'] = {key:re.escape(value) for key,value in choices.items()}
                adapter.query = lmql.query_from_string('\n'.join(lines)+'\n', input_variables=['PREFIX','PATTERNS','FIXTURE'], is_async=False)
                output, work = adapter.generate(session,
                    dict(final_ids=tokenizer.encode('Fixture: ', add_special_tokens=False)), 512)
                try:
                    value = json.loads(output)
                except ValueError as error:
                    self.fail(str(error)+'; output='+repr(output))
                self.assertTrue(validator.is_valid(value), list(validator.iter_errors(value)))
                self.assertEqual(len(value['parameters']['pii']), 0 if branch=='empty' else 1)
                if branch!='empty':
                    self.assertEqual(set(value['parameters']['pii'][0]), {'json' if branch.startswith('json') else branch})
                self.assertEqual(value['name'], '')

    def test_32_native_program_minimum_years_and_empty_semesters(self):
        self.check_32_program('empty')

    def test_32_native_program_course_branches(self):
        for branch in ('regular', 'elective', 'or-list', 'unicode'):
            with self.subTest(branch=branch):
                self.check_32_program(branch)

    def check_32_program(self, branch):
        session = Session(self.model, self.tokenizer, 'Qwen/Qwen3-8B', time.monotonic()+120)
        adapter = ManualAdapter('benchmark-stress-32', self.tokenizer, session)
        choices = dict(PROGRAM='"\\u00e9"' if branch=='unicode' else '"Engineering"', OPTION='"Option"', ENTRY='"Fall"',
            SOURCEURL='"https://example.org"', CREDITS_VALUE='"\\u0661"' if branch=='unicode' else '"120"',
            COURSE_START=']' if branch=='empty' else '[' if branch=='or-list' else '{',
            WORK_TERM='"false"', YEAR_END=']', COURSE_END=']', OR_END=']',
            CODE='"\\u000a"' if branch=='elective' else '"\\u00e9abc 123"' if branch=='unicode' else '"ABCD 123"',
            IS_ELECTIVE='"true\\n"' if branch=='elective' else '"false"',
            ELECTIVE_TYPE='"Science"', EMPTY_TYPE='"\\n"')
        lines = []
        for line in adapter.query_source.splitlines():
            if ' where ' in line:
                statement, constraint = line.rsplit(' where ', 1)
                variable = re.search(r'\[([A-Z_]+)\]', statement).group(1)
                if variable in choices:
                    line = statement+' where ('+constraint+') and REGEX('+variable+', FIXTURE['+repr(variable)+'])'
            lines.append(line)
        adapter.query_inputs['FIXTURE'] = {key:re.escape(value) for key,value in choices.items()}
        adapter.query = lmql.query_from_string('\n'.join(lines)+'\n', input_variables=['PREFIX','PATTERNS','FIXTURE'], is_async=False)
        output, work = adapter.generate(session,
            dict(final_ids=self.tokenizer.encode('Fixture: ', add_special_tokens=False)), 4096)
        value = json.loads(output)
        original = json.loads(Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-32.schema.json').read_text())
        validator = validator_for(original)(original)
        self.assertTrue(validator.is_valid(value), list(validator.iter_errors(value)))
        self.assertEqual(len(value['yearList']), 3)
        for year in value['yearList']:
            self.assertEqual(set(year), {'fall','winter','summer'})
            for semester in year.values():
                courses = semester['courseList']
                if branch=='empty':
                    self.assertEqual(courses, [])
                elif branch=='or-list':
                    self.assertEqual(len(courses), 1)
                    self.assertEqual(len(courses[0]), 2)
                else:
                    self.assertEqual(len(courses), 1)
                    self.assertEqual(courses[0]['isElective'], 'true\n' if branch=='elective' else 'false')

    def test_32_scalar_patterns_against_original_oracle(self):
        from .manual_lmql_case32 import checked_string32, code32
        from .structured_generation_session import ManualConstraintDeadEnd
        patterns, _ = load_patterns('benchmark-stress-32')
        for text in ['"Engineering"', '"\\u00e9"', '"!a!"']:
            self.assertIsInstance(checked_string32(text,patterns['WORD_VALUE'],['program']),str)
        for text in ['"120"', '"\\u0661"', '"120\\n"']:
            self.assertIsInstance(checked_string32(text,patterns['CREDITS_VALUE'],['credits']),str)
        for text in ['"ABCD 123"', '"\\u00e9abc 123"', '"ABCD\\n123"', '"ABCD 123\\n"']:
            self.assertEqual(code32(text),'regular')
        for text in ['""', '"\\n"']:
            self.assertEqual(code32(text),'elective')
        with self.assertRaises(ManualConstraintDeadEnd):
            code32('"ABC 123"')
        with self.assertRaises(ManualConstraintDeadEnd):
            checked_string32('""',patterns['WORD_VALUE'],['program'])


if __name__ == '__main__':
    unittest.main()
