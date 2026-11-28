"""Required-tag exclusivity and parent requirements, checked against JSON Schema."""
import itertools
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class TaggedAlternatives(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def test_parent_requirements_and_every_small_instance(self):
        schema={'type':'object','required':['kind','value'],'oneOf':[
            {'properties':{'kind':{'const':'point'},'value':{'enum':[0,1]}},'additionalProperties':False},
            {'properties':{'kind':{'const':'line'},'value':{'enum':[[0,1],[1,0]]}},'additionalProperties':False}]}
        validator=Draft202012Validator(schema)
        candidates=[{}]
        for kind,value in itertools.product(['point','line','bad',None],[0,1,2,[0,1],[1,0],None]):
            candidates += [{'kind':kind,'value':value},{'kind':kind},{'value':value}]
        case=dict(id='tagged-geometry-shape',schema=schema,task='',source='',max_output_bytes=100)
        for value in candidates:
            self.assertEqual(probe(case,value)['accepted_value'],validator.is_valid(value),value)
        artifact=self.compile(schema)['artifact']
        values=finite.Pipeline.enumerate(self,artifact)
        self.assertEqual(values,{finite.canonical(v) for v in candidates if validator.is_valid(v)})

    def test_optional_tags_and_overlap_are_not_proofs(self):
        def branch(tag,required):
            return dict(type='object',properties={'kind':{'enum':tag},'v':{'type':'string'}},required=required)
        for branches in [
            [branch(['a'],[]),branch(['b'],[])],
            [branch(['a','b'],['kind']),branch(['b','c'],['kind'])],
            [branch([1],['kind']),branch([1.0],['kind'])]]:
            self.assertEqual(self.compile({'oneOf':branches})['code'],'UNSUPPORTED_COMBINATION')
        schema={'oneOf':[branch([True],['kind']),branch([1],['kind'])]}
        for value in [{'kind':True,'v':'x'},{'kind':1,'v':'x'}]:
            self.assertTrue(probe(dict(id='exact-tag',schema=schema,task='',source='',max_output_bytes=60),value)['accepted_value'])

    def test_required_key_forbidden_by_closed_alternative(self):
        # F5/iApp uses tagged address/port records and an untagged value record.
        def branch(key, required=True, closed=True):
            return dict(type='object', properties={key:{'type':'string'}},
                        required=[key] if required else [], additionalProperties=not closed)
        schema={'oneOf':[branch('kind'),branch('value')]}
        self.assertEqual(self.compile(schema)['status'],'compiled')
        validator=Draft202012Validator(schema)
        for value in [{'kind':'IPAddress'},{'value':'x'},{},{'kind':'x','value':'y'},
                      {'kind':'x','extra':1},'x',None]:
            case=dict(id='closed-exclusive-keys',schema=schema,task='',source='',max_output_bytes=100)
            self.assertEqual(probe(case,value)['accepted_value'],validator.is_valid(value),value)
        # Neither optional keys nor two open records prove disjointness.
        for branches in [[branch('kind',False),branch('value',False)],
                         [branch('kind',closed=False),branch('value',closed=False)]]:
            self.assertEqual(self.compile({'oneOf':branches})['code'],'UNSUPPORTED_COMBINATION')

    def test_scope_and_type_specialization(self):
        # Requiring a field does not declare it in a closed child.
        schema={'type':'object','required':['missing'],'anyOf':[
            {'type':'object','additionalProperties':False},{'type':'string'}]}
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')
        schema={'type':'object','required':['a'],'anyOf':[
            {'type':['string','object'],'properties':{'a':{'const':'x'}},'additionalProperties':False},
            {'type':'object','properties':{'a':{'const':'y'}},'additionalProperties':False}]}
        for value in [{'a':'x'},{'a':'y'},{},'x']:
            case=dict(id='object-parent',schema=schema,task='',source='',max_output_bytes=20)
            self.assertEqual(probe(case,value)['accepted_value'],Draft202012Validator(schema).is_valid(value))

    def test_regular_string_tags_are_proved_disjoint_aot(self):
        def branch(pattern,typed=True):
            tag={'pattern':pattern}
            if typed:tag['type']='string'
            return {'type':'object','properties':{'kind':tag},'required':['kind'],
                    'additionalProperties':False}
        schema={'oneOf':[branch('^regular_[a-z]+$'),branch('^elective_[a-z]+$')]}
        for value in [{'kind':'regular_math'},{'kind':'elective_art'},
                      {'kind':'regular_'},{'kind':'other'},{'kind':3},{}]:
            case=dict(id='regular-tags',schema=schema,task='',source='',max_output_bytes=100)
            self.assertEqual(probe(case,value)['accepted_value'],Draft202012Validator(schema).is_valid(value))
        for branches in [[branch('^a'),branch('^ab')],
                         [branch('^a$',False),branch('^b$',False)]]:
            self.assertEqual(self.compile({'oneOf':branches})['code'],'UNSUPPORTED_COMBINATION')

    def test_independent_nested_choice_and_budget(self):
        schema={'oneOf':[
            {'type':'object','properties':{'kind':{'const':'a'},'v':{'anyOf':[{'const':'x'},{'const':'y'}]}},
             'required':['kind','v'],'additionalProperties':False},
            {'type':'object','properties':{'kind':{'const':'long-name'},'v':{'type':'string','minLength':30}},
             'required':['kind','v'],'additionalProperties':False}]}
        for value in [{'kind':'a','v':'x'},{'kind':'a','v':'y'}]:
            self.assertTrue(probe(dict(id='bounded-tag',schema=schema,task='',source='',max_output_bytes=20),value)['accepted_value'])
