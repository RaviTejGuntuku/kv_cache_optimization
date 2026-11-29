"""One choice plus common assertions: linear normalization, no choice products."""
import itertools
import json
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import compile_schema


class ChoiceIntersections(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,schema,candidates,profile=None):
        path=self.path/'schema.json';path.write_text(json.dumps(schema))
        result=compile_schema(path,4096,profile)
        self.assertEqual(result['status'],'compiled',result)
        oracle=Draft202012Validator(schema)
        for value in candidates:
            case=dict(id='choice-common-fields',schema=schema,task='',source='',max_output_bytes=4096)
            if profile:case['numeric_profile']=profile
            result=probe(case,value)
            self.assertEqual(result['accepted_value'],oracle.is_valid(value),(value,result))

    def test_original_progress_record(self):
        manifest=json.loads((finite.ROOT.parent/'docs/development_suite/manifest.json').read_text())
        schema=next(c['schema'] for c in manifest['cases'] if c['case_id']=='D13')
        candidates=[{}, {'state':'stopped'}, {'builder':{},'id':1}]
        for state in ['stopped','waiting','running','error','unknown']:
            candidates.append(dict(state=state,builder={},id=1))
        candidates += [dict(state='running',builder={},id=1,current=0,total=4),
                       dict(state='running',builder={},id=1,current=-1),
                       dict(state='waiting',builder={},id=1,status=5),
                       dict(state='stopped',builder={},id=1,status=5),
                       dict(state='error',builder={},id=1,error={'reason':'failed'}),
                       dict(state='error',builder='bad',id=1),
                       dict(state='error',builder={},id='bad')]
        self.check(schema,candidates,dict(significant_digits=16,min_order=-12,max_order=12))

    def test_scope_preserved_and_every_finite_alternative(self):
        choice={'oneOf':[
            {'type':'object','properties':{'kind':{'const':'a'},'x':{'enum':[0,1]}},'required':['kind'],'additionalProperties':False},
            {'type':'object','properties':{'kind':{'const':'b'},'x':{'enum':[0,1]}},'required':['kind'],'additionalProperties':False}]}
        common={'properties':{'x':{'const':1}},'required':['x']}
        for branches in [[choice,common],[common,choice], [{'allOf':[common,choice]}]]:
            schema={'allOf':branches}
            candidates=[dict(kind=k,x=v) for k,v in itertools.product(['a','b','c'],[0,1,2])]
            candidates += [{'kind':'a'},{'kind':'b','x':1,'extra':0}]
            self.check(schema,candidates)
            self.assertEqual(finite.Pipeline.enumerate(self,self.compile(schema)['artifact']),
                             {finite.canonical(dict(kind=k,x=1)) for k in ['a','b']})
        self.assertEqual(self.compile({'allOf':[choice,{'required':['extra']}]})['code'],'UNSATISFIABLE_SCHEMA')

    def test_overlapping_oneof_is_not_weakened_to_anyof(self):
        schema={'allOf':[{'oneOf':[{'enum':[0,1]},{'enum':[1,2]}]}, {'type':'number'}]}
        self.check(schema,[0,1,2,3,'0',None])
        schema={'allOf':[{'anyOf':[{'enum':[0,1]},{'enum':[1,2]}]}, {'type':'number'}]}
        self.check(schema,[0,1,2,3,'0',None])

    def test_sibling_fields_intersect_each_exclusive_closed_branch(self):
        schema={'type':'object','properties':{'person':{'type':'string'},'company':{'type':'string'}},
                'oneOf':[{'type':'object','properties':{'person':{'type':'string'}},
                          'required':['person'],'additionalProperties':False},
                         {'type':'object','properties':{'company':{'type':'string'}},
                          'required':['company'],'additionalProperties':False}]}
        self.check(schema,[{'person':'Ada'},{'company':'Acme'},{},
                           {'person':'Ada','company':'Acme'},{'person':3},{'person':'Ada','extra':1}])

    def test_sibling_rules_are_not_overwritten_by_open_anyof(self):
        schema={'type':'object','properties':{'owner':{'type':'string'}},'required':['owner'],
                'anyOf':[{'type':'object','properties':{'url':{'type':'string'}},'required':['url']},
                         {'type':'object','properties':{'url':{'type':'string'}},'required':['url']}]}
        self.check(schema,[{'owner':'Ada','url':'u'},{'owner':3,'url':'u'},
                           {'owner':'Ada'},{'url':'u'},{'owner':'Ada','url':'u','extra':True}])

    def test_choice_products_still_rejected_including_refs(self):
        choice={'anyOf':[{'type':'string'},{'type':'number'}]}
        for schema in [
            {'allOf':[choice,choice]},
            {'allOf':[{'allOf':[choice]},{'allOf':[choice]}]},
            {'$defs':{'c':choice},'allOf':[{'$ref':'#/$defs/c'},{'$ref':'#/$defs/c'}]},
            {'anyOf':[{'allOf':[choice]}]},
            {'allOf':[{'oneOf':[choice,{'type':'null'}]}]}]:
            self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_COMBINATION',schema)
