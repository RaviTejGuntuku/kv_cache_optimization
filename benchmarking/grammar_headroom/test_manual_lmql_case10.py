"""Independent original-schema audit and native CPU integration for case10."""
import json
from pathlib import Path
import re
import time
import unittest
from jsonschema.validators import validator_for
from . import manual_lmql_case10 as authored
from .manual_lmql_primitives import JSON_PATTERNS
from .structured_generation_session import ManualConstraintDeadEnd, Session
from .structured_generation_manual import ManualAdapter
from . import test_structured_generation_manual as fixture_models

SCHEMA_PATH=Path('experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-10.schema.json')


def valid_fixture():
    return {'modulesContent':{
        '$edgeAgent':{'properties.desired':{'schemaVersion':'','runtime':{'type':'docker','settings':{}},
            'systemModules':{'edgeAgent':{'type':'docker','settings':{'image':''}},
                'edgeHub':{'type':'docker','settings':{'image':''},'status':'running','restartPolicy':'always'}},'modules':{}}},
        '$edgeHub':{'properties.desired':{'schemaVersion':'','routes':{}}}}}


AGENT=('modulesContent','$edgeAgent','properties.desired')
HUB=('modulesContent','$edgeHub','properties.desired')
SYSTEM=AGENT+('systemModules',)


def changed(path,value):
    document=valid_fixture()
    target=document
    for key in path[:-1]:target=target[key]
    target[path[-1]]=value
    return document


class Case10OracleTests(unittest.TestCase):
    def test_handwritten_guard_against_original_corner_cases(self):
        schema=json.loads(SCHEMA_PATH.read_text())
        validator=validator_for(schema)(schema)
        cases=[('minimal',valid_fixture(),True),
            ('extra-root',changed(('unknown',),1),False),
            ('runtime-extra',changed(AGENT+('runtime','settings','unknown'),True),False),
            ('createOptions-annotation',changed(SYSTEM+('edgeAgent','settings','createOptions'),'{not JSON'),True),
            ('createOptions-final-newline',changed(SYSTEM+('edgeAgent','settings','createOptions0\n'),''),True),
            ('createOptions-nonstring',changed(SYSTEM+('edgeAgent','settings','createoptions'),{}),False),
            ('createOptions-unmatched',changed(SYSTEM+('edgeAgent','settings','createOptions-1'),''),False),
            ('agent-no-startup',changed(SYSTEM+('edgeAgent','startupOrder'),0),False),
            ('agent-no-status',changed(SYSTEM+('edgeAgent','status'),'running'),False),
            ('store-negative-ttl',changed(HUB+('storeAndForwardConfiguration',),{'timeToLiveSecs':-1}),True),
            ('store-float-ttl',changed(HUB+('storeAndForwardConfiguration',),{'timeToLiveSecs':1.0}),False),
            ('custom-desired-open',changed(('modulesContent','worker\n'),{'properties.desired':{'anything':[None,{},True]}}),True),
            ('custom-wrapper-closed',changed(('modulesContent','worker'),{'properties.desired':{},'extra':True}),False),
            ('custom-desired-object',changed(('modulesContent','worker'),{'properties.desired':[]}),False)]
        for value,expected in [(0,True),(4294967295,True),(-1,False),(4294967296,False),(True,False),(1.0,False)]:
            cases.append(('startup-'+repr(value),changed(SYSTEM+('edgeHub','startupOrder'),value),expected))
        for value,expected in [(1,True),(1.5,True),('x',True),(True,True),(None,False),([],False),({},False)]:
            cases.append(('env-'+repr(value),changed(SYSTEM+('edgeAgent','env'),{'A':{'value':value}}),expected))
        for name,expected in [('A\n',True),('\n',False),('A B',False),('A\t',False),('A.B',False)]:
            cases.append(('env-key-'+repr(name),changed(SYSTEM+('edgeAgent','env'),{name:{'value':''}}),expected))
        cases.append(('env-value-closed',changed(SYSTEM+('edgeAgent','env'),{'A':{'value':'','extra':0}}),False))
        credential={'username':'','password':'','address':'host\n'}
        for name,expected in [('\n',True),('registry\tname',True),('registry.name',False),('registry name',False)]:
            cases.append(('registry-key-'+repr(name),changed(AGENT+('runtime','settings','registryCredentials'),{name:credential}),expected))
        cases.append(('registry-whitespace-address',changed(AGENT+('runtime','settings','registryCredentials'),{'registry':{**credential,'address':' host'}}),False))
        for name,expected in [('worker\n',True),('worker.dot',False),('',False)]:
            module={'type':'docker','status':'stopped','restartPolicy':'never','settings':{'image':'arbitrary'}}
            cases.append(('module-key-'+repr(name),changed(AGENT+('modules',),{name:module}),expected))
        for priority,expected in [(-1,False),(0,True),(9,True),(10,False),(True,False),(1.0,False)]:
            cases.append(('priority-'+repr(priority),changed(HUB+('routes',),{'route':{'route':'x','priority':priority}}),expected))
        for ttl,expected in [(-1,False),(0,True),(4294967295,True),(4294967296,False),(True,False),(1.0,False)]:
            cases.append(('route-ttl-'+repr(ttl),changed(HUB+('routes',),{'route':{'route':'x','timeToLiveSecs':ttl}}),expected))
        for route,expected in [('x',True),('x\n',True),('',False),('\n',False),('x\ny',False),
                ({'route':'x'},True),({'route':'x','extra':0},False),(True,False)]:
            cases.append(('route-union-'+repr(route),changed(HUB+('routes',),{'\n':route}),expected))
        for label,document,expected in cases:
            with self.subTest(label=label):
                original=validator.is_valid(document)
                self.assertEqual(original,expected,list(validator.iter_errors(document)))
                try:actual=authored.check10(document)
                except ManualConstraintDeadEnd as error:
                    self.assertEqual(error.status,'constraint_failure')
                    actual=False
                self.assertEqual(actual,original)

    def test_native_finite_choice_prefixes(self):
        from lmql.ops.regex import Regex
        for key,values in {'STATUS':['running','stopped'], 'RESTART':['never','on-failure','on-unhealthy','always']}.items():
            for value in values:
                spelling=json.dumps(value)
                for i in range(len(spelling)+1):
                    derivative=Regex(authored.P10[key]).d(spelling[:i])
                    self.assertIsNotNone(derivative)
                    self.assertTrue(derivative.fullmatch(spelling[i:]),(key,value,i))


class Case10NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture_models.ManualProgramTests.setUpClass()
        cls.tokenizer=fixture_models.ManualProgramTests.tokenizer
        cls.model=fixture_models.ManualProgramTests.model

    def test_minimal_azure_edge_deep_frame(self):
        previous=authored.P10.copy()
        previous_json=JSON_PATTERNS.copy()
        # Test-only finite choices, each independently inside the original native
        # scalar language. Root/known-key scaffolds and all completed checks stay.
        authored.P10.update(STRING=re.escape('"fixture-image"'),STATUS=re.escape('"running"'),RESTART=re.escape('"always"'))
        JSON_PATTERNS.update(OBJECT_FIRST=re.escape('}'),OBJECT_NEXT=re.escape('}'))
        try:
            session=Session(self.model,self.tokenizer,'Qwen/Qwen3-8B',time.monotonic()+120)
            adapter=ManualAdapter('benchmark-stress-10',self.tokenizer,session)
            adapter.query_inputs['PATTERNS']['STRING']=re.escape('"fixture-version"')
            output,work=adapter.generate(session,dict(final_ids=self.tokenizer.encode('Original reasoning fixture completed. Final: ',add_special_tokens=False)),2048)
        finally:
            authored.P10.clear();authored.P10.update(previous)
            JSON_PATTERNS.clear();JSON_PATTERNS.update(previous_json)
        value=json.loads(output)
        schema=json.loads(SCHEMA_PATH.read_text())
        validator=validator_for(schema)(schema)
        self.assertTrue(validator.is_valid(value),list(validator.iter_errors(value)))
        desired=value['modulesContent']['$edgeAgent']['properties.desired']
        self.assertEqual(desired['runtime']['settings'],{})
        self.assertEqual(desired['modules'],{})
        for module in ('edgeAgent','edgeHub'):
            self.assertEqual(desired['systemModules'][module]['settings']['image'],'fixture-image')
        self.assertEqual(value['modulesContent']['$edgeHub']['properties.desired']['routes'],{})


if __name__=='__main__':unittest.main()
