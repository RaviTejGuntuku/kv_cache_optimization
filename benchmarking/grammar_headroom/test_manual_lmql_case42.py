"""CPU control-flow fixtures for conditional media records, case42."""
import json
from pathlib import Path
import re
import time
import unittest
import lmql
from jsonschema.validators import validator_for
from . import test_structured_generation_manual as fixture_models
from .structured_generation_manual import ManualAdapter
from .structured_generation_session import Session
from . import manual_lmql_case42 as helpers
from .manual_lmql_primitives import JSON_PATTERNS, END_QUOTE


class Case42NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture_models.ManualProgramTests.setUpClass()
        cls.tokenizer=fixture_models.ManualProgramTests.tokenizer
        cls.model=fixture_models.ManualProgramTests.model

    def test_four_conditional_data_shapes(self):
        previous=helpers.P42.copy()
        previous_char=helpers.CHAR
        previous_unit=helpers.STRING_UNIT_OR_END
        helpers.CHAR='a'
        helpers.STRING_UNIT_OR_END='"'
        helpers.P42.update(OBJECT_NEXT=re.escape('}'), ARRAY_NEXT=re.escape(']'), INDEX='1')
        schema=json.loads(Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-42.schema.json').read_text())
        validator=validator_for(schema)(schema)
        try:
            for kind in ('MOVIE','TVSHOW','SEASON','EPISODE'):
                with self.subTest(kind=kind):
                    helpers.P42['TYPE']=re.escape(json.dumps(kind))
                    session=Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+90)
                    adapter=ManualAdapter('benchmark-stress-42',self.tokenizer,session)
                    output,work=adapter.generate(session,dict(final_ids=self.tokenizer.encode('Fixture: ',add_special_tokens=False)),1024)
                    value=json.loads(output)
                    self.assertTrue(validator.is_valid(value),list(validator.iter_errors(value)))
                    self.assertEqual(value['items'][0]['type'],kind)
        finally:
            helpers.P42.clear();helpers.P42.update(previous)
            helpers.CHAR=previous_char;helpers.STRING_UNIT_OR_END=previous_unit

    def test_lone_newline_and_last_position_nonwhitespace(self):
        previous_char=helpers.CHAR
        previous_unit=helpers.STRING_UNIT_OR_END
        previous_nonwhite=helpers.P42['NONWHITESPACE_UNIT']
        try:
            for first,expected in [(re.escape('\\u000a'),'\n'),(' ',' '*49+'a')]:
                helpers.CHAR=first
                helpers.STRING_UNIT_OR_END='"'
                helpers.P42['NONWHITESPACE_UNIT']='a'
                session=Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+90)
                adapter=ManualAdapter('benchmark-stress-42',self.tokenizer,session)
                source='''from benchmarking.grammar_headroom.manual_lmql_case42 import nonempty42
sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
    "{PREFIX}"
    VALUE = nonempty42(50, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
    "{VALUE}"
    return context.prompt[len(PREFIX):]
'''
                adapter.query=lmql.query_from_string(source,input_variables=['PREFIX','PATTERNS'],is_async=False)
                output,work=adapter.generate(session,dict(final_ids=self.tokenizer.encode('Fixture: ',add_special_tokens=False)),1024)
                self.assertEqual(json.loads(output),expected)
        finally:
            helpers.CHAR=previous_char;helpers.STRING_UNIT_OR_END=previous_unit
            helpers.P42['NONWHITESPACE_UNIT']=previous_nonwhite


class Case42AlphabetTests(unittest.TestCase):
    def test_nonwhitespace_canonical_bmp_alphabet(self):
        from lmql.ops.regex import Regex
        regex=Regex(helpers.P42['NONWHITESPACE_UNIT'])
        for code in range(65536):
            value=chr(code)
            spelling=json.dumps(value,ensure_ascii=True)[1:-1]
            if code<32 or code==127:spelling='\\u'+format(code,'04x')
            self.assertEqual(bool(regex.fullmatch(spelling)),not value.isspace(),code)

    def test_country_native_prefixes(self):
        from lmql.ops.regex import Regex
        pattern=helpers.P42['COUNTRY']
        for text in ('"US"','"US\\u000a"'):
            for i in range(len(text)+1):
                derivative=Regex(pattern).d(text[:i])
                self.assertIsNotNone(derivative)
                self.assertTrue(derivative.fullmatch(text[i:]))
        for text in ('"usa"','"USA"','"US\\u000ax"'):
            self.assertFalse(Regex(pattern).fullmatch(text))


if __name__=='__main__':unittest.main()
