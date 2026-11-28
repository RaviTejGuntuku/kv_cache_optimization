"""Draft-04 integer types constrain the emitted numeric wire, not just value."""
import json
import unittest
from jsonschema import Draft4Validator
from implementation.tests import test_finite as finite
from implementation.tests import test_numeric_profile as numeric_tests
from implementation.run_semantic_tasks import compile_schema, exact_json
from implementation.probe_generation import probe

DRAFT4='http://json-schema.org/draft-04/schema#'

class Draft4Integers(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def profiled(self,schema,budget=8192):
        path=self.path/'schema.json';path.write_text(exact_json(schema))
        return compile_schema(path,budget,dict(significant_digits=2,min_order=-2,max_order=3))

    def test_integer_wires_and_bounds(self):
        schema={'$schema':DRAFT4,'type':'integer','minimum':-1200,'maximum':1500}
        artifact=self.compile(schema)['artifact']
        for wire in ['-1200','-1','0','1000','1500']:
            result=self.call(finite.RUNTIME,artifact,[wire])
            self.assertEqual(result['value'],int(wire))
            self.assertTrue(Draft4Validator(schema).is_valid(result['value']))
        for wire in ['1e3','1000.0','1E3','-1201','1501','01']:
            self.assertEqual(self.call(finite.RUNTIME,artifact,[wire])['code'],'MODEL_OUTPUT_INVALID',wire)
        modern={k:v for k,v in schema.items() if k!='$schema'}
        self.assertEqual(self.call(finite.RUNTIME,self.compile(modern)['artifact'],['1e3'])['value'],1000)

    def test_fixed_notation_changes_byte_feasibility(self):
        schema={'$schema':DRAFT4,'type':'integer','minimum':1000,'maximum':1000}
        self.assertEqual(self.compile(schema,3)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        artifact=self.compile(schema,4)['artifact']
        self.assertEqual(artifact['plan']['min_bytes'],4)
        self.assertEqual(self.call(finite.RUNTIME,artifact,['1000'])['value'],1000)

    def test_deterministic_integer_conjunctions_preserve_wires(self):
        for fragment in [
                {'allOf':[{'type':'integer'},{'minimum':1000},{'maximum':1002}]},
                {'definitions':{'i':{'type':'integer'}},
                 'allOf':[{'$ref':'#/definitions/i'},{'type':'number','minimum':1000,'maximum':1002}]},
                {'allOf':[{'type':['number','string']},
                          {'allOf':[{'type':'integer'},{'minimum':1000,'maximum':1002}]}]}]:
            schema={'$schema':DRAFT4,**fragment}
            artifact=self.compile(schema,4)['artifact']
            for wire in ['1000','1001','1002']:
                result=self.call(finite.RUNTIME,artifact,[wire])
                self.assertEqual(result['value'],int(wire))
                self.assertTrue(Draft4Validator(schema).is_valid(result['value']))
            for wire in ['1e3','1000.0','999','1003']:
                self.assertEqual(self.call(finite.RUNTIME,artifact,[wire])['code'],'MODEL_OUTPUT_INVALID')
            self.assertEqual(self.compile(schema,3)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile({'$schema':DRAFT4,'allOf':[
            {'type':'integer','minimum':2},{'maximum':1}]})['code'],'UNSATISFIABLE_SCHEMA')

    def test_small_profile_retains_all_integer_values(self):
        schema={'$schema':DRAFT4,'type':'integer','minimum':-80,'maximum':120,'multipleOf':0.3}
        artifact=self.profiled(schema)['artifact']
        wires=numeric_tests.NumericProfileTests.wires(self,artifact['plan'])
        self.assertTrue(all('.' not in wire and 'e' not in wire for wire in wires))
        expected={i for i in range(-80,121) if i%3==0 and len(str(abs(i)).rstrip('0'))<=2}
        self.assertEqual({int(wire) for wire in wires},expected)
        self.assertEqual(len(wires),len(expected))

    def test_lexically_sensitive_compositions_are_explicit_errors(self):
        integer={'type':'integer'}
        fragments=[{'type':'number','not':integer},
                   {'enum':[{'n':1000}],'properties':{'n':integer}},
                   {'allOf':[{'enum':[{'n':1000}]}],'properties':{'n':integer}},
                   {'definitions':{'i':integer},'enum':[1000],'anyOf':[{'$ref':'#/definitions/i'}]},
                   {'definitions':{'i':integer},'properties':{'next':{'$ref':'#'}},
                    'enum':[1000],'anyOf':[{'$ref':'#/definitions/i'}]}]
        for fragment in fragments:
            result=self.compile({'$schema':DRAFT4,**fragment})
            self.assertEqual(result['code'],'UNSUPPORTED_DIALECT',result)

    def test_uniqueness_uses_the_same_integer_wire_domain(self):
        schema={'$schema':DRAFT4,'type':'array','items':{'type':'integer','minimum':1000,'maximum':1100},
                'uniqueItems':True,'minItems':2,'maxItems':2}
        artifact=self.profiled(schema)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,['1000','1100'])['value'],[1000,1100])
        self.assertEqual(self.call(finite.RUNTIME,artifact,['1e3','1100'])['code'],'MODEL_OUTPUT_INVALID')

    def test_original_d14_and_integer_wire(self):
        cases=json.loads((finite.ROOT.parent/'docs/development_suite/manifest.json').read_text())['cases']
        schema=next(case['schema'] for case in cases if case['case_id']=='D14')
        result=self.profiled(schema)
        self.assertEqual(result['status'],'compiled',result.get('message'))
        # Unchanged original byte-field subschema, with an authored dialect wrapper.
        byte_schema={'$schema':DRAFT4,**schema['properties']['resources']['items']['properties']['bytes']}
        artifact=self.profiled(byte_schema)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,['1000'])['value'],1000)

    def test_unique_records_preserve_integer_spelling(self):
        schema={'$schema':DRAFT4,'type':'array','items':{'type':'object',
                'properties':{'bytes':{'type':'integer','minimum':1000,'maximum':1100}},
                'required':['bytes'],'additionalProperties':False},
                'uniqueItems':True,'minItems':2,'maxItems':2}
        artifact=self.profiled(schema)['artifact']
        value=self.call(finite.RUNTIME,artifact,['{"bytes":1000}','{"bytes":1100}'])['value']
        self.assertTrue(Draft4Validator(schema).is_valid(value))
        self.assertEqual(value,[{'bytes':1000},{'bytes':1100}])

    def test_token_mask_rejects_exponent_alias_before_generation(self):
        from implementation.mask_client import MaskClient
        plan=self.profiled({'$schema':DRAFT4,'type':'integer','minimum':1000,'maximum':1000})['artifact']['plan']
        vocab=self.path/'vocabulary.json'
        vocab.write_text(json.dumps(dict(vocabulary=['1000','1e3','1000.0','10','00','EOS'],eos_id=5)))
        with MaskClient(vocab) as client:
            result=client.command(op='compile',id='legacy-integer',spec=dict(kind='dfa',
                byte_dfa=dict(transitions=plan['transitions'],accepting=plan['accepting']),
                max_value_bytes=plan['max_bytes']))
            self.assertEqual(result['status'],'compiled')
            self.assertEqual(client.command(op='start',id='short',domain='legacy-integer',max_tokens=2)['allowed'],[0])
            self.assertEqual(client.command(op='start',id='long',domain='legacy-integer',max_tokens=3)['allowed'],[0,3])

    def test_positive_parent_choices_keep_child_integer_wires(self):
        schema={'$schema':DRAFT4,'anyOf':[{'type':'string'},
                {'type':'object','properties':{'n':{'type':'integer','minimum':1000}},
                 'required':['n'],'additionalProperties':False}]}
        artifact=self.compile(schema,32)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'1000'])['value'],{'n':1000})
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'1e3'])['code'],'MODEL_OUTPUT_INVALID')
        for candidate in ['x',{'n':1000},{'n':999}]:
            result=probe(dict(id='draft4-positive-child',schema=schema,task='',source='',max_output_bytes=32),candidate)
            self.assertEqual(result['accepted_value'],Draft4Validator(schema).is_valid(candidate))
        schema['anyOf'][1]['properties']['n']={'$ref':'#/definitions/int'}
        schema['definitions']={'int':{'type':'integer','minimum':1000}}
        artifact=self.compile(schema,32)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'1000'])['value'],{'n':1000})

    def test_parent_finite_or_negative_scopes_still_reject(self):
        integer={'type':'integer'}
        for fragment in [
                {'not':{'type':'object','properties':{'n':integer}}},
                {'allOf':[{'$ref':'#/definitions/literal'}],
                 'definitions':{'literal':{'enum':[{'n':1000}]}},
                 'properties':{'n':integer}}]:
            self.assertEqual(self.compile({'$schema':DRAFT4,**fragment})['code'],'UNSUPPORTED_DIALECT')

    def test_direct_integer_enums_use_digits_and_exact_budget(self):
        schema={'$schema':DRAFT4,'type':'integer','enum':[1000,2000,1.5,-1000]}
        artifact=self.compile(schema,4)['artifact']
        self.assertEqual(artifact['plan']['wires'],['1000','2000'])
        for option,value in enumerate([1000,2000]):
            result=self.call(finite.RUNTIME,artifact,[option])
            self.assertEqual(result['value'],value)
            self.assertTrue(Draft4Validator(schema).is_valid(result['value']))
        self.assertEqual(self.compile(schema,3)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        artifact=self.compile(schema,5)['artifact']
        self.assertEqual(artifact['plan']['wires'],['1000','2000','-1000'])
        nested={'$schema':DRAFT4,'type':'array','items':{'type':'integer','enum':[1000,2000]},
                'uniqueItems':True,'minItems':2,'maxItems':2}
        artifact=self.compile(nested,11)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,['2000','1000'])['value'],[2000,1000])
        self.assertEqual(self.call(finite.RUNTIME,artifact,['2e3','1000'])['code'],'MODEL_OUTPUT_INVALID')

    def test_huge_integer_enum_is_rejected_without_expansion(self):
        import subprocess
        path=self.path/'huge.json'
        path.write_text('{"$schema":"http://json-schema.org/draft-04/schema#","type":"integer","enum":[1e1000000000000]}')
        result=subprocess.run([str(finite.COMPILER),str(path),'100'],capture_output=True,text=True,timeout=5)
        self.assertEqual(json.loads(result.stdout)['code'],'NO_INSTANCE_WITHIN_LIMITS')
