"""CPU fixtures for the handwritten native case45; no accuracy measurements."""
import json
from pathlib import Path
import re
import time
import unittest

from jsonschema.validators import validator_for
from . import test_structured_generation_manual as fixture_models
from .structured_generation_manual import ManualAdapter
from .structured_generation_session import Session
from . import manual_lmql_case45 as helpers
P45 = helpers.P45
json_value = helpers.json_value


class Case45NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture_models.ManualProgramTests.setUpClass()
        cls.tokenizer = fixture_models.ManualProgramTests.tokenizer
        cls.model = fixture_models.ManualProgramTests.model

    def test_both_required_record_alternatives(self):
        schema = json.loads(Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-45.schema.json').read_text())
        validator = validator_for(schema)(schema)
        for branch in ('submissions', 'deletions'):
            with self.subTest(branch=branch):
                session = Session(self.model, self.tokenizer, 'Qwen/Qwen3-8B', time.monotonic()+90)
                adapter = ManualAdapter('benchmark-stress-45', self.tokenizer, session)
                # Test-only narrowing to members of the original scalar languages.
                for key, value in {'STRING':'""', 'INTEGER':'-1', 'PROCESSING':'"Success"',
                    'RELEASE':'"Released"', 'BRANCH':json.dumps(branch)}.items():
                    adapter.query_inputs['PATTERNS'][key] = re.escape(value)
                original = helpers.P45.copy()
                helpers.P45.update(STRING=re.escape('""'), STATUS=re.escape('"Success"'),
                    OBJECT_NEXT=re.escape('}'), ARRAY_NEXT=re.escape(']'))
                try:
                    output, work = adapter.generate(session, dict(final_ids=self.tokenizer.encode('Fixture: ', add_special_tokens=False)), 1024)
                finally:
                    helpers.P45.clear()
                    helpers.P45.update(original)
                value = json.loads(output)
                self.assertTrue(validator.is_valid(value), list(validator.iter_errors(value)))
                self.assertEqual(len(value[branch]), 1)
                self.assertEqual(value['totalCount'], -1)  # No formal nonnegative bound.
                identifier = 'clinvarLocalKey' if branch == 'submissions' else 'clinvarAccession'
                self.assertEqual(value[branch][0]['identifiers'], {identifier:''})




# Query source is narrowed only in this CPU test. Native original constraints
# remain in every where clause; these per-position fixtures merely choose paths.
RECORD_FIXTURES = {}


async def _fixture_record(KIND, SEEN, PREFIX=None):
    """Replaced in the test with inline LMQL, using the public decorator API."""


def _narrow_record_query():
    import lmql
    source = helpers.records45.lmql_code
    lines = []
    for line in source.splitlines():
        if '"[END]" where' in line or '"[EMPTY]" where' in line or '"[KEY]" where' in line or '"[SCALAR]" where' in line:
            statement, constraint = line.rsplit(' where ', 1)
            variable = re.search(r'\[([A-Z]+)\]', statement).group(1)
            slot = 'SCALAR' if variable == 'SCALAR' else 'KEY' if variable == 'KEY' else re.search(r"P\['([^']+)'\]", constraint).group(1)
            indent = line[:len(line)-len(line.lstrip())]
            lines.append(indent+'fixture_pattern = RECORD_FIXTURES['+repr(slot)+'].pop(0)')
            line = statement+' where '+constraint+' and REGEX('+variable+', fixture_pattern)'
        lines.append(line)
    _fixture_record.__doc__ = 'inline-lmql\n'+'\n'.join(lines)
    return lmql.query(_fixture_record)


class Case45NestedNativeTests(Case45NativeTests):
    def test_optional_errors_and_empty_input(self):
        schema = json.loads(Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-45.schema.json').read_text())
        validator = validator_for(schema)(schema)
        session = Session(self.model, self.tokenizer, 'Qwen/Qwen3-8B', time.monotonic()+120)
        # ids closes, record opens optional errors, message/output/error/record/root close.
        choices = {'OBJECT_NEXT':['}', ',', '}', '}', '}', '}', '}'],
            'ARRAY_FIRST':['', ']'], 'ARRAY_NEXT':[']', ']', ']'],
            'KEY':['"errors"'], 'SCALAR':['"x"', '"Success"', '"message"']}
        RECORD_FIXTURES.clear()
        RECORD_FIXTURES.update({key:[re.escape(x) for x in values] for key,values in choices.items()})
        original = helpers.records45
        helpers.records45 = _narrow_record_query()
        try:
            adapter = ManualAdapter('benchmark-stress-45', self.tokenizer, session)
            for key,value in {'STRING':'""', 'INTEGER':'0', 'PROCESSING':'"Success"',
                'RELEASE':'"Released"', 'BRANCH':'"deletions"'}.items():
                adapter.query_inputs['PATTERNS'][key] = re.escape(value)
            output, work = adapter.generate(session, dict(final_ids=self.tokenizer.encode('Fixture: ', add_special_tokens=False)), 2048)
        finally:
            helpers.records45 = original
        value = json.loads(output)
        self.assertTrue(validator.is_valid(value), list(validator.iter_errors(value)))
        self.assertEqual(value['deletions'][0]['errors'][0], {'input':[], 'output':{'errors':[{'userMessage':'message'}]}})


class Case45ScalarTests(unittest.TestCase):
    def test_native_scalar_boundaries(self):
        from lmql.ops.regex import Regex
        patterns = json.loads(Path('experiments/specs/structured_generation_headroom/manual/lmql/benchmark-stress-45.patterns.json').read_text())
        examples = {'INTEGER': [('0',True),('-1',True),('999999999999999999999999',True),('1.5',False),('01',False)],
            'PROCESSING': [('"Partial success"',True),('"Success"',True),('"success"',False)],
            'RELEASE': [('"Partial released"',True),('"Released"',True),('"Partial release"',False)],
            'BRANCH': [('"submissions"',True),('"deletions"',True),('"other"',False)]}
        for key, values in examples.items():
            for text, expected in values:
                with self.subTest(key=key,text=text):
                    self.assertEqual(bool(Regex(patterns[key]).fullmatch(text)), expected)
                    if expected:
                        for i in range(len(text)+1):
                            derivative = Regex(patterns[key]).d(text[:i])
                            self.assertIsNotNone(derivative)
                            self.assertTrue(derivative.fullmatch(text[i:]))


if __name__ == '__main__':
    unittest.main()
