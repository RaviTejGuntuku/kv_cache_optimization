"""Cross-language finite-slice tests, independent Draft 2020-12 oracle."""
import copy
import itertools
import os
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(os.environ.get("SCHEMA_COMPILER", str(ROOT / '_build/default/compiler/compile.exe')))
RUNTIME = Path(os.environ.get('SCHEMA_RUNTIME', str(ROOT / 'build/schema-runtime')))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def domain(schema):
    if schema is False:
        return []
    if schema.get('type') == 'object':
        values = [{}]
        for key, sub in schema.get('properties', {}).items():
            new = []
            for base in values:
                if key not in schema.get('required', []):
                    new.append(base)
                for val in domain(sub):
                    new.append(dict(base, **{key: val}))
            values = new
    elif schema.get('type') == 'array':
        values = [list(v) for n in range(schema.get('minItems', 0), schema['maxItems'] + 1)
                  for v in itertools.product(domain(schema['items']), repeat=n)]
    elif 'enum' in schema:
        values = schema['enum']
    elif 'const' in schema:
        values = [schema['const']]
    elif schema['type'] == 'boolean':
        values = [False, True]
    else:
        values = [None]
    return [v for v in values if Draft202012Validator(schema).is_valid(v)]


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def call(self, binary, value, other):
        source = self.path / 'input.json'
        source.write_text(json.dumps(value, ensure_ascii=False))
        if isinstance(other, list):
            target = self.path / 'answers.json'
            target.write_text(json.dumps(other))
            other = str(target)
        proc = subprocess.run([str(binary), str(source), str(other)], capture_output=True, text=True)
        self.assertIn(proc.returncode, [0, 1, 2], proc.stderr)
        return json.loads(proc.stdout)

    def compile(self, schema, budget=4096):
        return self.call(COMPILER, schema, budget)

    def enumerate(self, artifact):
        pending = [[]]
        outputs = set()
        while pending:
            choices = pending.pop()
            result = self.call(RUNTIME, artifact, choices)
            if result['status'] == 'need_input':
                self.assertEqual(result['answer_index'], len(choices))
                options = range(result['min_count'], result['max_count'] + 1) if result['kind'] == 'COUNT' else range(len(result['options']))
                pending.extend(choices + [i] for i in options)
            else:
                self.assertEqual(result['status'], 'success', result)
                value = result['value']
                self.assertEqual(len(canonical(value).encode()), result['output_bytes'])
                outputs.add(canonical(value))
        return outputs

    def assert_language(self, schema, budgets):
        candidates = domain(schema)
        for budget in budgets:
            expected = {canonical(v) for v in candidates if len(canonical(v).encode()) <= budget}
            compiled = self.compile(schema, budget)
            if not expected:
                self.assertEqual(compiled['status'], 'error')
                self.assertIn(compiled['code'], ['UNSATISFIABLE_SCHEMA', 'NO_INSTANCE_WITHIN_LIMITS'])
            else:
                self.assertEqual(compiled['status'], 'compiled', compiled)
                self.assertEqual(self.enumerate(compiled['artifact']), expected)

    def test_finite_scalar_intersections(self):
        self.assert_language({'enum': ['a', 'long', False, None], 'type': 'string'}, range(0, 8))
        self.assert_language({'type': 'boolean'}, range(0, 7))
        self.assert_language({'type': 'null'}, [3, 4])
        self.assert_language({'enum': ['a', 'b'], 'const': 'b'}, [2, 3])
        self.assert_language({'enum': ['a', 'a', 'b']}, [3])

    def test_optional_objects_preserve_all_values(self):
        s = {'type': 'object', 'additionalProperties': False,
             'properties': {'a': {'enum': ['x', 'long']}, 'b': {'type': 'boolean'},
                            'c': {'const': None}}, 'required': ['b']}
        self.assert_language(s, range(0, 43, 2))

    def test_nested_and_escaped_values(self):
        s = {'type': 'object', 'additionalProperties': False, 'required': ['a/~'],
             'properties': {'a/~': {'type': 'object', 'additionalProperties': False,
                                    'properties': {'x': {'enum': ['é', '"\n\\', '😀', '\u2028']}},
                                    'required': ['x']}, 'z': {'const': True}}}
        self.assert_language(s, range(15, 46))

    def test_false_optional_property_and_closed_required(self):
        s = {'type': 'object', 'additionalProperties': False, 'properties': {'never': False}}
        self.assert_language(s, [1, 2, 50])
        s['required'] = ['never']
        self.assertEqual(self.compile(s)['code'], 'UNSATISFIABLE_SCHEMA')
        s['required'] = ['undeclared']
        self.assertEqual(self.compile(s)['code'], 'UNSATISFIABLE_SCHEMA')

    def test_no_silent_constraint_dropping(self):
        self.assertEqual(self.compile({'type': 'string', 'enum': ['a'], 'pattern': '^b$'})['code'], 'UNSATISFIABLE_SCHEMA')
        self.assertEqual(self.compile({'$dynamicRef': '#'})['code'], 'UNSUPPORTED_FEATURE')
        self.assertEqual(self.compile({'type': 'object'})['status'], 'compiled')
        literal = self.compile({'type': 'integer', 'enum': [1]})['artifact']
        self.assertEqual(self.call(RUNTIME, literal, [])['value'], 1)
        self.assertEqual(self.compile({'type': 'integer', 'enum': [1], 'minimum': 2})['code'], 'UNSATISFIABLE_SCHEMA')

    def test_empty_enum_is_unsatisfiable_not_invalid(self):
        Draft202012Validator.check_schema({'enum': []})
        self.assertEqual(self.compile({'enum': []})['code'], 'UNSATISFIABLE_SCHEMA')

    def test_invalid_inputs(self):
        for s in [{'type': 1}, {'type': 'banana'}, {'enum': 'a'}]:
            self.assertEqual(self.compile(s)['code'], 'INVALID_SCHEMA')
        self.assertEqual(self.compile({'type': 'boolean'}, -1)['code'], 'INVALID_REQUEST')

    def test_invalid_responses_are_atomic_errors(self):
        a = self.compile({'type': 'boolean'})['artifact']
        for responses in [[-1], [2], [True], ['1'], [0, 1]]:
            r = self.call(RUNTIME, a, responses)
            self.assertEqual(r['code'], 'MODEL_OUTPUT_INVALID')
            self.assertNotIn('value', r)

    def test_conditional_dispatch_preserves_language(self):
        s = {'type': 'object', 'additionalProperties': False, 'required': ['method'],
             'properties': {'address': {'enum': ['A', 'Long address']},
                            'method': {'enum': ['pickup', 'delivery']}},
             'if': {'properties': {'method': {'const': 'delivery'}}},
             'then': {'required': ['address']}}
        self.assert_language(s, range(15, 57, 2))
        a = self.compile(s)['artifact']
        pending = self.call(RUNTIME, a, [])
        self.assertEqual(pending['path'], '/method')
        self.assertEqual(pending['options'], ['pickup', 'delivery'])
        # This schema allows an optional address for pickup. Do not silently forbid it.
        s['else'] = False
        self.assert_language(s, [25, 40, 70])

    def test_conditional_prunes_infeasible_absent_branch(self):
        s = {'type': 'object', 'additionalProperties': False,
             'properties': {'a': {'type': 'boolean'}},
             'if': {'properties': {'a': {'const': True}}},
             'then': {'required': ['b']}}
        self.assertEqual(self.compile(s)['status'], 'compiled')

    def test_optional_conditional_preserves_absent_and_null(self):
        schema = {'type':'object', 'additionalProperties':False,
                  'properties':{'flag':{'enum':[None, False, True]}, 'x':{'const':'x'}, 'y':{'const':'y'}},
                  'if':{'properties':{'flag':{'const':True}}},
                  'then':{'required':['x']}, 'else':{'required':['y']}}
        self.assert_language(schema, [2, 9, 18, 25, 40])
        a = self.compile(schema)['artifact']
        options = self.call(RUNTIME, a, [])['options']
        self.assertEqual(options, [{'present':False}, {'present':True,'value':None},
                                   {'present':True,'value':False}, {'present':True,'value':True}])
        # A missing property satisfies properties, but not required.
        schema['if']['required'] = ['flag']
        self.assert_language(schema, [2, 9, 18, 25, 40])
        schema['then'] = False
        self.assert_language(schema, [9, 25, 40])
        schema['properties']['flag'] = False
        self.assert_language(schema, [9, 25, 40])

    def test_string_length_unicode_and_budget(self):
        a = self.compile({'type': 'string', 'minLength': 1, 'maxLength': 1}, 6)['artifact']
        for value in ['a', 'é', '😀', '\n']:
            self.assertEqual(self.call(RUNTIME, a, [value])['value'], value)
        for value in ['', 'ab', 1, True]:
            self.assertEqual(self.call(RUNTIME, a, [value])['code'], 'MODEL_OUTPUT_INVALID')
        a = self.compile({'type': 'string'}, 3)['artifact']
        self.assertEqual(self.call(RUNTIME, a, ['é'])['code'], 'MODEL_OUTPUT_INVALID')
        self.assertEqual(self.compile({'type': 'string', 'minLength': 2}, 3)['code'], 'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile({'type': 'string', 'minLength': 2, 'maxLength': 1})['code'], 'UNSATISFIABLE_SCHEMA')

    def test_string_reserves_required_suffix(self):
        s = {'type': 'object', 'additionalProperties': False, 'required': ['a', 'b'],
             'properties': {'a': {'type': 'string'}, 'b': {'const': 'tail'}}}
        a = self.compile(s, 22)['artifact']
        pending = self.call(RUNTIME, a, [])
        self.assertEqual(pending['kind'], 'VALUE')
        self.assertEqual(pending['max_value_bytes'], 5)
        self.assertEqual(self.call(RUNTIME, a, ['abc'])['value'], {'a':'abc', 'b':'tail'})
        self.assertEqual(self.call(RUNTIME, a, ['abcd'])['code'], 'MODEL_OUTPUT_INVALID')

    def test_explicit_failure_discards_output(self):
        a = self.compile({'type':'string'})['artifact']
        r = self.call(RUNTIME, a, [{'failure':'EVIDENCE_MISSING'}])
        self.assertEqual(r['code'], 'EVIDENCE_MISSING')
        self.assertNotIn('value', r)
        self.assertEqual(self.call(RUNTIME, a, [{'failure':'made_up'}])['code'], 'MODEL_OUTPUT_INVALID')

    def test_open_objects_preserve_extra_fields(self):
        s={'type':'object', 'properties':{'fixed':{'const':'x'}, 'forbidden':False}, 'required':['fixed']}
        a=self.compile(s)['artifact']
        pending=self.call(RUNTIME,a,[])
        self.assertEqual(pending['role'],'additional_field_presence')
        self.assertEqual(self.call(RUNTIME,a,[0])['value'],{'fixed':'x'})
        for extra in [{'n':123456789012345678901234567890}, {'nested':[{'v':True},None,'é']}]:
            from implementation.probe_generation import probe
            case=dict(id='extra-fields',schema=s,task='',source='',max_output_bytes=1000)
            self.assertTrue(probe(case,dict(fixed='x',**extra))['accepted_value'])
        for key in ['"fixed"','"forbidden"','"\\u0066ixed"','[]']:
            self.assertEqual(self.call(RUNTIME,a,[1,key])['code'],'MODEL_OUTPUT_INVALID',key)
        for value in ['{"x":0,"x":1}','NaN','01','[1,]','true junk']:
            self.assertEqual(self.call(RUNTIME,a,[1,'"new"',value])['code'],'MODEL_OUTPUT_INVALID',value)
        self.assertEqual(self.call(RUNTIME,a,[1,'"new"',0,'0',1,'"new"'])['code'],'MODEL_OUTPUT_INVALID')

    def test_open_object_budget_boundary(self):
        a=self.compile({'type':'object'},6)['artifact']
        self.assertEqual(self.call(RUNTIME,a,[1,'""','0'])['output_bytes'],6)
        self.assertEqual(self.call(RUNTIME,a,[1,'"long"'])['code'],'MODEL_OUTPUT_INVALID')
        a=self.compile({'type':'object'},5)['artifact']
        self.assertEqual(self.call(RUNTIME,a,[])['value'],{})
        # The empty key is declared (and forbidden). A fresh key needs three bytes.
        a=self.compile({'type':'object','properties':{'':False}},6)['artifact']
        self.assertEqual(self.call(RUNTIME,a,[])['value'],{})
        a=self.compile({'type':'object','properties':{'':False}},7)['artifact']
        self.assertEqual(self.call(RUNTIME,a,[1,'"x"','0'])['value'],{'x':0})

    def test_large_number_lexeme_preserved_in_output(self):
        a=self.compile({'type':'object'})['artifact']
        src=self.path/'a.json'; src.write_text(json.dumps(a))
        answers=self.path/'b.json'; answers.write_text(json.dumps([1,'"v"',0,'1e400',0]))
        proc=subprocess.run([str(RUNTIME),str(src),str(answers)],capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertIn('"v":1e400',proc.stdout)
        self.assertNotIn('null',proc.stdout)

    def test_numeric_types_exactly(self):
        from decimal import Decimal
        samples = ['0', '-0', '1', '-123', '1.0', '0.01', '10e-1', '1e-1',
                   '1000e-3', '1000e-4', '1.20e1', '1.20e0',
                   '123456789012345678901234567890', '1e400', '-0.0e-99999']
        for integer in [False, True]:
            schema = {'type': 'integer' if integer else 'number'}
            a = self.compile(schema)['artifact']
            for raw in samples:
                val = Decimal(raw)
                valid = not integer or val == val.to_integral_value()
                r = self.call(RUNTIME, a, [raw])
                self.assertEqual(r['status'] == 'success', valid, (schema, raw, r))
            for raw in ['NaN', 'Infinity', '+1', '01', '1.', '.1', '1e', '--1', 'true', '[]', '1,2']:
                self.assertEqual(self.call(RUNTIME, a, [raw])['code'], 'MODEL_OUTPUT_INVALID')
        a = self.compile({'type': 'integer'})['artifact']
        self.assertEqual(self.call(RUNTIME, a, ['1e' + '9'*1000])['status'], 'success')
        self.assertEqual(self.call(RUNTIME, a, ['1e-' + '9'*1000])['code'], 'MODEL_OUTPUT_INVALID')
        a = self.compile({'type': 'number'}, 1)['artifact']
        self.assertEqual(self.call(RUNTIME, a, ['0'])['value'], 0)
        self.assertEqual(self.call(RUNTIME, a, ['10'])['code'], 'MODEL_OUTPUT_INVALID')
        for key in ['minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf']:
            self.assertEqual(self.compile({'type':'number', key: 1})['code'], 'CONSTRUCTION_UNAVAILABLE')

    def test_array_language_and_budget_reservation(self):
        schema = {'type':'array', 'items':{'enum':['a','long']}, 'minItems':0, 'maxItems':3}
        self.assert_language(schema, [0, 2, 5, 9, 12, 18, 22])
        schema['items'] = {'type':'array', 'items':{'type':'boolean'}, 'maxItems':1}
        schema['maxItems'] = 2
        self.assert_language(schema, [2, 4, 8, 14, 20])
        a = self.compile({'type':'array', 'items':{'type':'string'}, 'minItems':2}, 10)['artifact']
        prompt = self.call(RUNTIME,a,[])
        self.assertEqual((prompt['min_count'],prompt['max_count']),(2,3))
        prompt = self.call(RUNTIME,a,[2])
        self.assertEqual(prompt['max_value_bytes'],5)
        self.assertEqual(self.call(RUNTIME,a,[2,'abc',''])['value'],['abc',''])
        self.assertEqual(self.call(RUNTIME,a,[2,'abcd'])['code'],'MODEL_OUTPUT_INVALID')
        for count in [-1, 0, 4, True, 2.5, '2']:
            self.assertEqual(self.call(RUNTIME,a,[count])['code'],'MODEL_OUTPUT_INVALID')

    def test_array_impossible_items_and_invalid_schemas(self):
        self.assertEqual(self.compile({'type':'array','items':False,'minItems':1})['code'],'UNSATISFIABLE_SCHEMA')
        a = self.compile({'type':'array','items':False})['artifact']
        self.assertEqual(self.call(RUNTIME,a,[])['value'],[])
        a = self.compile({'type':'array','items':{'type':'string','minLength':100000001}})['artifact']
        self.assertEqual(self.call(RUNTIME,a,[])['value'],[])
        for schema in [{'type':'array','items':[]}, {'type':'array','items':False,'minItems':-1}]:
            self.assertEqual(self.compile(schema)['code'],'INVALID_SCHEMA')
        self.assertEqual(self.compile({'type':'array','items':{'type':'boolean'},'minItems':2},10)['code'],'NO_INSTANCE_WITHIN_LIMITS')

    def test_artifact_validation(self):
        a = self.compile({'type': 'boolean'})['artifact']
        for key, value in [('version', 'bad'), ('max_output_bytes', -1)]:
            b = copy.deepcopy(a); b[key] = value
            self.assertEqual(self.call(RUNTIME, b, [])['code'], 'INVALID_ARTIFACT')
        a['plan']['min_bytes'] = 0
        self.assertEqual(self.call(RUNTIME, a, [])['code'], 'INVALID_ARTIFACT')


if __name__ == '__main__':
    unittest.main()
