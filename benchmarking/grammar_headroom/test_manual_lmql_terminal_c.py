"""Actual CPU native execution of completed-value checks and terminal failure."""
import json
from pathlib import Path
import re
import time
import unittest
import lmql
from . import test_structured_generation_manual as fixture_models
from .structured_generation_manual import ManualAdapter
from .structured_generation_session import Session, ManualConstraintDeadEnd, StopRequest
from .test_manual_lmql_checks_c import oracle


FIXTURE_VALUES={}


@lmql.query
async def fixture_text(NAME, PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        if PREFIX is not None:
            "{PREFIX}"
        pattern = FIXTURE_VALUES[NAME]
        "[VALUE]" where REGEX(VALUE,pattern)
        return VALUE
    """


class NativeTerminalChecksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture_models.ManualProgramTests.setUpClass()
        cls.tokenizer=fixture_models.ManualProgramTests.tokenizer
        cls.model=fixture_models.ManualProgramTests.model

    def run_fixture(self,number,choices):
        session=Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+120)
        adapter=ManualAdapter('benchmark-stress-'+str(number),self.tokenizer,session)
        self.last_session=session
        FIXTURE_VALUES.clear()
        FIXTURE_VALUES.update({key:re.escape(value) for key,value in choices.items()})
        lines=['from benchmarking.grammar_headroom.test_manual_lmql_terminal_c import fixture_text']
        for line in adapter.query_source.splitlines():
            match=re.match(r'(\s*)([A-Z]+) = \w+\(',line)
            if match and match.group(2) in choices:
                indent,variable=match.groups()
                line=indent+variable+' = fixture_text('+repr(variable)+', PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])'
            if '[TAIL]' in line and 'TAIL' in choices and ' where ' in line:
                line += " and REGEX(TAIL, FIXTURES['TAIL'])"
            lines.append(line)
        adapter.query_inputs['FIXTURES']={key:re.escape(value)for key,value in choices.items()}
        adapter.query=lmql.query_from_string('\n'.join(lines)+'\n',input_variables=['PREFIX','PATTERNS','FIXTURES'],is_async=False)
        output,work=adapter.generate(session,dict(final_ids=self.tokenizer.encode('Fixture: ',add_special_tokens=False)),4096)
        return output,session

    def test36_and37_positive_and_negative_completed_subtrees(self):
        for number,key,valid,invalid in [(36,'MENU',{'entries':[{'reply':{'displayText':''}}]}, {'entries':[]}),
                (37,'FIELDS',[{'name':''}],[])]:
            # The valid menu displayText has a formal minLength1.
            if number==36:valid['entries'][0]['reply']['displayText']='x'
            with self.subTest(number=number,valid=True):
                output,session=self.run_fixture(number,{key:json.dumps(valid,separators=(',',':')),'TAIL':'}'})
                self.assertTrue(oracle(number).is_valid(json.loads(output)))
            with self.subTest(number=number,valid=False):
                with self.assertRaises(StopRequest)as caught:
                    self.run_fixture(number,{key:json.dumps(invalid,separators=(',',':')),'TAIL':'}'})
                self.assertEqual(caught.exception.status,'constraint_failure')
                self.assertIsInstance(caught.exception,ManualConstraintDeadEnd)
                self.assertTrue(self.last_session.lmql_partial_output)

    def test44_root_scaffold_and_configuration_terminal_check(self):
        configuration={'module-version':{'major':0,'minor':0,'patch':0,'suffix':''}}
        choices={key:'[]'for key in ('AREAS','BUILDINGS','DECORATIONS','EVENTS','NODES','SERIES','STREAMS','LINKS')}
        choices.update(CONFIGURATION=json.dumps(configuration,separators=(',',':')),TAIL='}')
        output,session=self.run_fixture(44,choices)
        self.assertTrue(oracle(44).is_valid(json.loads(output)))
        choices['CONFIGURATION']='{}'
        with self.assertRaises(StopRequest)as caught:self.run_fixture(44,choices)
        self.assertEqual(caught.exception.status,'constraint_failure')

    def test39_biological_subtree_and_terminal_condition(self):
        cluster={'mibig_accession':'','biosyn_class':['Other'],'compounds':[{}],
            'organism_name':'','ncbi_tax_id':'','minimal':False,'status':'pending'}
        change=[{'comments':[],'contributors':[],'version':'next'}]
        choices={'CHANGELOG':json.dumps(change,separators=(',',':')),
            'CLUSTER':json.dumps(cluster,separators=(',',':')),'TAIL':'}'}
        output,session=self.run_fixture(39,choices)
        self.assertTrue(oracle(39).is_valid(json.loads(output)))
        cluster['status']='active'
        choices['CLUSTER']=json.dumps(cluster,separators=(',',':'))
        with self.assertRaises(StopRequest)as caught:self.run_fixture(39,choices)
        self.assertEqual(caught.exception.status,'constraint_failure')
        self.assertTrue(self.last_session.lmql_partial_output)


if __name__=='__main__':unittest.main()
