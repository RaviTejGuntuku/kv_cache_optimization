import json
import unittest
from implementation.tests import test_finite as finite
from implementation.tests.check_contract_tasks import MANIFEST

class SchemaPreflightTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_original_failure_tasks_fail_before_construction(self):
        tasks={t['id']:t for t in json.loads(MANIFEST.read_text())['tasks']}
        for key,code in [('T21','INVALID_SCHEMA'),('T24','MISSING_DEPENDENCY')]:
            result=self.compile(tasks[key]['schema'])
            self.assertEqual(result['code'],code,result)

    def test_schema_locations_not_instance_member_names(self):
        schema={'type':'object','properties':{'items':{'const':'ordinary field'},'required':{'type':'boolean'}},'additionalProperties':False}
        self.assertEqual(self.compile(schema)['status'],'compiled')
        self.assertEqual(self.compile({'type':'object','properties':{'optional':{'items':[]}}})['code'],'INVALID_SCHEMA')

    def test_scope_rules_precede_pending_constructors(self):
        schema={'type':'array','uniqueItems':True,'items':{'type':'object','properties':{'history':{'type':'array','items':{'type':'string'}}}}}
        self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_COMBINATION')
        self.assertEqual(self.compile({'pattern':'^(?!secret).*$'})['code'],'UNSUPPORTED_COMBINATION')
        self.assertEqual(self.compile({'patternProperties':{'(?<=a)b':{'type':'string'}}})['code'],'UNSUPPORTED_COMBINATION')
        self.assertEqual(self.compile({'properties':{'child':{'$dynamicRef':'#node'}}})['code'],'UNSUPPORTED_FEATURE')
        # Instance payloads are not interpreted as keywords or regular expressions.
        schema={'enum':['(?=literal)','$dynamicRef'],'description':'(?=annotation)'}
        self.assertEqual(self.compile(schema)['status'],'compiled')
        # Escaped parentheses and noncapturing groups are not lookaround.
        for pattern in [r'^\(\?=literal\)$',r'^(?:ab)$',r'^[()?=]+$']:
            self.assertEqual(self.compile({'type':'string','pattern':pattern})['status'],'compiled')
