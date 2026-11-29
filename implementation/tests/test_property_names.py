"""Key filtering preserves feasible names, values and object alternatives."""
import itertools
import unittest
from implementation.schema_validation import validator_for
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class PropertyNamesTests(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def check_values(self, schema, values, budgets=(128,)):
        for budget in budgets:
            result = self.compile(schema, budget)
            self.assertEqual(result['status'], 'compiled', result)
            validator = validator_for(schema)
            for value in values:
                case = dict(id='key-filter',schema=schema,task='',source='',max_output_bytes=budget)
                expected = validator.is_valid(value) and len(finite.canonical(value).encode()) <= budget
                with self.subTest(schema=schema,value=value,budget=budget):
                    self.assertEqual(probe(case,value)['accepted_value'],expected)

    def test_regular_additional_keys_and_unicode_lengths(self):
        self.check_values({'type':'object','propertyNames':{'pattern':'^[a-z]+$'},
                           'additionalProperties':{'type':'string'}},
                          [{},{'a':'x'},{'ab':'x','z':'y'},{'A':'x'},{'':'x'},{'a':True}])
        self.check_values({'type':'object','propertyNames':{'pattern':'^[é😀]+$','maxLength':1},
                           'additionalProperties':{'type':'boolean'}},
                          [{},{'é':True},{'😀':False},{'é😀':True},{'a':True}], (8,12,128))

    def test_finite_names_every_order_and_budget(self):
        schema={'type':'object','propertyNames':{'enum':['a','long',3]},
                'additionalProperties':{'type':'boolean'}}
        values=[{}]
        for count in (1,2):
            for keys in itertools.permutations(['a','long'],count):
                for vals in itertools.product([True,False],repeat=count):
                    values.append(dict(zip(keys,vals)))
        values += [{'3':True},{'other':False},{'a':'bad'}]
        self.check_values(schema,values,(2,10,20,128))

    def test_closed_named_keys_and_required_failure(self):
        schema={'type':'object','properties':{'yes':{'type':'string'},'NO':{'type':'boolean'}},
                'propertyNames':{'pattern':'^[a-z]+$'},'additionalProperties':False}
        self.check_values(schema,[{},{'yes':'x'},{'NO':True},{'yes':'x','NO':False},{'extra':'x'}])
        self.assertEqual(self.compile(dict(schema,required=['NO']))['code'],'UNSATISFIABLE_SCHEMA')
        self.check_values(dict(schema,required=['yes']),[{'yes':'x'},{},{'yes':'x','NO':True}])

    def test_empty_key_language_and_other_instance_types(self):
        for rule in [False,{'type':'number'},{'enum':[]},{'pattern':'^[]$'}]:
            self.check_values({'type':'object','propertyNames':rule},[{}, {'a':True}])
        self.check_values({'type':['object','null'],'propertyNames':False},[{},None,{'a':True},False])
        self.check_values({'type':'object','propertyNames':{'minLength':1,'maxLength':2}},
                          [{},{'a':[]},{'é😀':{}},{'abc':True},{'':True}])

    def test_excluded_keys_and_explicit_unsupported_combinations(self):
        self.check_values({'type':'object','propertyNames':{'type':'string','not':{'enum':['secret']}},
                           'additionalProperties':{'type':'boolean'}},
                          [{},{'public':True},{'secret':True}])
        base={'type':'object','propertyNames':{'pattern':'^[a-z]+$'}}
        self.check_values(dict(base,minProperties=1,maxProperties=1),
                          [{},{'a':True},{'A':True},{'a':True,'b':False}])

    def test_mixed_named_pattern_and_additional_domains(self):
        schema={'type':'object','properties':{'name':{'type':'string'},'NO':False},
                'patternProperties':{'^x_':{'type':'boolean'}},
                'propertyNames':{'pattern':'^[a-z_]+$','maxLength':6},
                'additionalProperties':{'type':'null'},'required':['name','x_a']}
        base={'name':'n','x_a':True}
        self.check_values(schema,[base,dict(base,x_b=False),dict(base,extra=None),
                                  dict(base,x_1=True),dict(base,NAME=None),
                                  dict(base,toolong=None),dict(base,x_a=1),{'name':'n'}])
        self.assertEqual(self.compile(dict(schema,required=['NAME']))['code'],'UNSATISFIABLE_SCHEMA')
        # Filtering does not relax the deliberately conservative overlap policy.
        self.assertEqual(self.compile(dict(schema,properties={'x_1':False}))['code'],
                         'UNSUPPORTED_COMBINATION')

    def test_unreachable_value_domain_is_not_lowered(self):
        schema={'type':'object','propertyNames':{'enum':['good']},
                'patternProperties':{'^bad$':{'type':'string','pattern':r'(a)\1'}},
                'properties':{'good':{'const':True}},'additionalProperties':False}
        self.check_values(schema,[{}, {'good':True}, {'bad':'aa'}])

    def test_required_key_representation_limit(self):
        schema={'type':'object','propertyNames':{'minLength':8},
                'required':['abcdefgh'],'additionalProperties':{'const':True}}
        self.assertEqual(self.compile(schema,9)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile(dict(schema,required=['a']))['code'],'UNSATISFIABLE_SCHEMA')
        self.check_values(schema,[{'abcdefgh':True},{},{'abcdefghi':True}],(32,))
