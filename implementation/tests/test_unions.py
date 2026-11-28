"""Type unions preserve alternatives and reserve exact completion budgets."""
import unittest
from implementation.tests import test_finite as finite

class UnionTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile
    def test_nullable_string_limits(self):
        schema={'type':['string','null'],'minLength':5}
        compiled=self.compile(schema,6)
        self.assertEqual(compiled['status'],'compiled')
        # Only null fits: no model choice or fabricated short string.
        result=self.call(RUNTIME,compiled['artifact'],[])
        self.assertEqual(result['value'],None)
        compiled=self.compile(schema,20)
        self.assertEqual(self.call(RUNTIME,compiled['artifact'],[0,'hello'])['value'],'hello')
        self.assertEqual(self.call(RUNTIME,compiled['artifact'],[1])['value'],None)
        self.assertEqual(self.call(RUNTIME,compiled['artifact'],[0,'hi'])['code'],'MODEL_OUTPUT_INVALID')

    def test_finite_nullable_boolean_and_invalid_types(self):
        result=self.compile({'type':['boolean','null']})
        self.assertCountEqual(result['artifact']['plan']['values'],[False,True,None])
        for types in [[],['string','string'],['not-a-type']]:
            self.assertEqual(self.compile({'type':types})['code'],'INVALID_SCHEMA')

from implementation.tests.test_finite import RUNTIME
