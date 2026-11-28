"""Native CPU checks for the hand-authored OSC-EM program."""
import json
from pathlib import Path
import re
import time
import unittest
from jsonschema.validators import validator_for
from lmql.ops.regex import Regex
from . import test_structured_generation_manual as fixture_models
from .structured_generation_manual import ManualAdapter
from .structured_generation_session import Session
from . import manual_lmql_case43 as helpers
from .manual_lmql_primitives import JSON_PATTERNS


class Case43ScalarTests(unittest.TestCase):
    def test_email_and_enum_native_prefixes(self):
        patterns = helpers.P43
        examples = {'EMAIL': [('"a+b@example.org"',True), ('"a@b.c\\u000a"',True), ('"a@b.c\\u000ax"',False), ('"a"',False)],
            'ORGANIZATION':[(json.dumps(x),True) for x in ('Academic','Commercial','Government','Other')],
            'ASSEMBLY':[(json.dumps(x),True) for x in ('FILAMENT','HELICAL ARRAY','PARTICLE')],
            'MOLECULE':[(json.dumps(x),True) for x in ('Antibiotic','Carbohydrate','Chimera','None of these')]}
        for key,values in examples.items():
            for text,valid in values:
                with self.subTest(key=key,text=text):
                    self.assertEqual(bool(Regex(patterns[key]).fullmatch(text)),valid)
                    if valid:
                        for i in range(len(text)+1):
                            derivative=Regex(patterns[key]).d(text[:i])
                            self.assertIsNotNone(derivative)
                            self.assertTrue(derivative.fullmatch(text[i:]))


class Case43NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture_models.ManualProgramTests.setUpClass()
        cls.tokenizer=fixture_models.ManualProgramTests.tokenizer
        cls.model=fixture_models.ManualProgramTests.model

    def test_required_records_empty_arrays(self):
        previous=helpers.P43.copy()
        previous_json=JSON_PATTERNS.copy()
        helpers.P43.update(STRING=re.escape('""'), NUMBER='0', BOOLEAN='false',
            OBJECT_NEXT=re.escape('}'), ARRAY_FIRST=re.escape(']'), ASSEMBLY=re.escape('"PARTICLE"'))
        JSON_PATTERNS['OBJECT_NEXT']=re.escape('}')
        try:
            session=Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+90)
            adapter=ManualAdapter('benchmark-stress-43',self.tokenizer,session)
            output,work=adapter.generate(session,dict(final_ids=self.tokenizer.encode('Fixture: ',add_special_tokens=False)),2048)
        finally:
            helpers.P43.clear();helpers.P43.update(previous)
            JSON_PATTERNS.clear();JSON_PATTERNS.update(previous_json)
        value=json.loads(output)
        schema=json.loads(Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-43.schema.json').read_text())
        validator=validator_for(schema)(schema)
        self.assertTrue(validator.is_valid(value),list(validator.iter_errors(value)))
        self.assertEqual(value['sample']['molecule'],[])
        self.assertEqual(value['organizational'],{'authors':[],'funder':[]})


if __name__=='__main__':unittest.main()
