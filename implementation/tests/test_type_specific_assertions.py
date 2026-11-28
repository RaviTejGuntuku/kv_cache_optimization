"""Absent type is not an implicit object/string/array type assertion."""
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class TypeSpecificAssertions(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,schema,candidates):
        self.assertEqual(self.compile(schema)['status'],'compiled')
        validator=Draft202012Validator(schema)
        case=dict(id='type-specific',schema=schema,task='',source='',max_output_bytes=200)
        for value in candidates:
            result=probe(case,value)
            self.assertEqual(result['accepted_value'],validator.is_valid(value),(schema,value,result))

    def test_required_without_type_and_all_json_types(self):
        self.check({'required':['x']},[None,True,0,1.5,'',[],[1],{}, {'x':None},{'x':{}},{'y':1}])
        self.check({'properties':{'x':{'type':'string'}},'additionalProperties':False},
                   [None,False,1,'s',[],{}, {'x':'ok'},{'x':1},{'y':'bad'}])

    def test_independent_type_assertions(self):
        schema={'required':['x'],'minItems':2,'maxItems':3,'minLength':2,'maxLength':3}
        self.check(schema,[None,True,1,'','a','ab','abcd',[],[1],[1,2],[1,2,3],[1,2,3,4],{}, {'x':None}])
        self.check({'pattern':'^a$'},[None,0,True,[],{},'a','b','aa'])

    def test_irrelevant_assertions_do_not_restrict_explicit_union(self):
        schema={'type':['null','boolean','string','object'],'required':['x'],'minLength':2,'maxLength':3}
        self.check(schema,[None,True,0,[],{}, {'x':1},'', 'ab','abcd'])
        self.check({'type':'number','required':['x'],'pattern':'^a$'},[0,1.5,'a',None])

    def test_dependencies_and_positional_arrays_without_type(self):
        self.check({'dependentRequired':{'x':['y']}},[None,0,'x',[],{}, {'x':1},{'x':1,'y':2}])
        self.check({'prefixItems':[{'type':'string'}],'items':False},[None,True,0,'x',{},[],['x'],[0],['x','y']])

    def test_unsatisfiable_type_branch_does_not_remove_other_types(self):
        self.check({'minLength':3,'maxLength':1},[None,True,1,[],{},'', 'abcd'])
        self.check({'required':['x'],'additionalProperties':False},[None,True,1,'x',[],{}, {'x':1}])
