import unittest
from implementation.tests import test_finite as finite
from implementation.tests.test_finite import RUNTIME


class UniqueArrayTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile
    enumerate=finite.Pipeline.enumerate
    assert_language=finite.Pipeline.assert_language

    def test_every_order_and_exact_remaining_budget(self):
        schema={'type':'array','items':{'enum':['a','long',None]},'uniqueItems':True,'minItems':0,'maxItems':3}
        self.assert_language(schema,[1,2,5,6,7,9,10,11,12,14,16,30])
        # The most expensive first choice is removed only when it would strand
        # the required suffix. Reusing the cheapest item is never an option.
        schema.update(minItems=2,maxItems=2)
        artifact=self.compile(schema,10)['artifact']
        pending=self.call(RUNTIME,artifact,[])
        self.assertEqual(pending['options'],['a',None])
        self.assertEqual(self.call(RUNTIME,artifact,[0])['value'],['a',None])
        self.assertEqual(self.call(RUNTIME,artifact,[1])['value'],[None,'a'])

    def test_capacity_and_boolean_domains(self):
        schema={'type':'array','items':{'type':'boolean'},'uniqueItems':True,'minItems':3}
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')
        schema.update(minItems=0,maxItems=4)
        self.assert_language(schema,[2,6,7,10,12,100])
        schema['uniqueItems']=False
        self.assertEqual(self.compile(schema)['status'],'compiled')
        self.assertEqual(self.compile({'type':'array','items':{'type':'string'},'uniqueItems':True})['status'],'compiled')
        self.assertEqual(self.compile({'type':'array','uniqueItems':1})['code'],'INVALID_SCHEMA')
