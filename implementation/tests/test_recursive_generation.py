"""Bounded recursive generation against independent original-schema validation."""
import itertools
import json
import unittest
from jsonschema import Draft202012Validator, Draft4Validator
from implementation.tests import test_finite as finite
from implementation.run_semantic_tasks import compile_schema, exact_json
from implementation.probe_generation import probe


class RecursiveGeneration(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call

    def compile(self, schema, depth, budget=8192):
        path = self.path/'recursive.json'
        path.write_text(exact_json(schema))
        return compile_schema(path, budget, generation_limits={'max_recursive_calls': depth})

    def reach(self, schema, value, depth, budget=8192):
        case = dict(id='recursion', schema=schema, task='', source='',
                    max_output_bytes=budget, generation_limits={'max_recursive_calls': depth})
        return probe(case, value)['accepted_value']

    def test_all_bounded_optional_binary_trees_remain_reachable(self):
        schema = {'type':'object','properties':{'left':{'$ref':'#'}, 'right':{'$ref':'#'}},
                  'additionalProperties':False}
        levels = [[{}]]
        for depth in range(1, 3):
            values = []
            for left, right in itertools.product([None]+levels[-1], repeat=2):
                values.append({key:value for key,value in [('left',left),('right',right)] if value is not None})
            levels.append(values)
        for depth, values in enumerate(levels):
            for value in values:
                self.assertTrue(Draft202012Validator(schema).is_valid(value))
                self.assertTrue(self.reach(schema, value, depth), (depth,value))
        self.assertFalse(self.reach(schema, {'left':{'left':{}}}, 1))
        self.assertFalse(self.reach(schema, {'left':3}, 2))
        self.assertFalse(self.reach(schema, {'extra':{}}, 2))
        artifact = self.compile(schema, 30)['artifact']
        self.assertEqual(len(artifact['procedures']), 30)
        self.assertLess(len(exact_json(artifact)), 30000)

    def test_required_recursion_cannot_be_silently_omitted(self):
        schema = {'type':'object','properties':{'next':{'$ref':'#'}},'required':['next']}
        for depth in [0,1,8]:
            self.assertEqual(self.compile(schema, depth)['code'], 'NO_INSTANCE_WITHIN_LIMITS')
        array = {'type':'array','items':{'$ref':'#'},'minItems':1}
        self.assertEqual(self.compile(array, 8)['code'], 'NO_INSTANCE_WITHIN_LIMITS')

    def test_array_exit_and_exact_byte_budget(self):
        schema = {'type':'array','items':{'$ref':'#'},'maxItems':2}
        for value in [[], [[]], [[], []], [[[]], []], [[[], []], [[]]]]:
            budget = len(exact_json(value))
            self.assertTrue(self.reach(schema, value, 2, budget))
            if budget > 2:
                self.assertFalse(self.reach(schema, value, 2, budget-1))
        self.assertFalse(self.reach(schema, [[[[]]]], 2))
        self.assertTrue(self.reach(schema, [], 0, 2))

    def test_nullable_recursive_choice_keeps_every_feasible_branch(self):
        schema = {'anyOf':[{'type':'null'}, {'type':'object',
                  'properties':{'next':{'$ref':'#'}}, 'required':['next'],
                  'additionalProperties':False}]}
        for depth in range(4):
            artifact = self.compile(schema, depth)['artifact']
            for nesting in range(depth+1):
                # The exhausted state has only null and needs no model choice.
                answers = [1]*nesting + ([0] if nesting < depth else [])
                result = self.call(finite.RUNTIME, artifact, answers)
                value = None
                for _ in range(nesting): value = {'next':value}
                self.assertEqual(result['value'], value)
                self.assertTrue(Draft202012Validator(schema).is_valid(value))

    def test_original_d17_valid_and_invalid_nested_records(self):
        manifest = json.loads((finite.ROOT.parent/'docs/development_suite/manifest.json').read_text())
        schema = next(case['schema'] for case in manifest['cases'] if case['case_id']=='D17')
        good = [{'name':'compiler','installed':True,'packages':[{'name':'runtime','installed':False}]}]
        bad = [{'name':'compiler','installed':True,'packages':[{'name':'runtime'}]}]
        self.assertTrue(Draft4Validator(schema).is_valid(good))
        self.assertFalse(Draft4Validator(schema).is_valid(bad))
        self.assertTrue(self.reach(schema, good, 2))
        self.assertFalse(self.reach(schema, good, 1))
        self.assertFalse(self.reach(schema, bad, 2))

    def test_mutual_recursion_and_limits_validation(self):
        schema = {'$ref':'#/$defs/a','$defs':{
            'a':{'type':'array','items':{'$ref':'#/$defs/b'}},
            'b':{'type':'object','properties':{'child':{'$ref':'#/$defs/a'}},'additionalProperties':False}}}
        for value in [[], [{}], [{'child':[]}]]:
            self.assertTrue(self.reach(schema, value, 3))
        for invalid in [-1, True, '2', 1.5]:
            self.assertEqual(self.compile(schema, invalid)['code'], 'INVALID_REQUEST')

    def test_deep_chain_and_disjoint_oneof(self):
        schema = {'type':'object','properties':{'next':{'$ref':'#'}},'additionalProperties':False}
        value = {}
        for _ in range(100): value = {'next':value}
        self.assertTrue(self.reach(schema, value, 100, 2048))
        choice = {'oneOf':[{'type':'null'},{'type':'array','items':{'$ref':'#'},'minItems':1,'maxItems':1}]}
        for depth in range(4):
            artifact = self.compile(choice, depth)['artifact']
            result = self.call(finite.RUNTIME, artifact, [1]*depth)
            value = None
            for _ in range(depth): value = [value]
            self.assertEqual(result['value'], value)
            self.assertTrue(Draft202012Validator(choice).is_valid(value))

    def test_recursive_choices_do_not_bypass_composition_policy(self):
        schema = {'anyOf':[{'type':'null'}, {'allOf':[
            {'type':'object','properties':{'next':{'$ref':'#'}}},
            {'anyOf':[{'required':['next']}, {'required':['other']}]}]}]}
        self.assertEqual(self.compile(schema, 2)['code'], 'UNSUPPORTED_COMBINATION')

    def test_acyclic_value_references_keep_their_full_constraints(self):
        schema = {'type':'object','$defs':{'label':{'enum':['a','bb','cc']}},
                  'properties':{'label':{'$ref':'#/$defs/label','minLength':2},
                                'child':{'$ref':'#'}},
                  'required':['label'],'additionalProperties':False}
        for value in [{'label':'bb'}, {'label':'cc','child':{'label':'bb'}}]:
            self.assertTrue(self.reach(schema, value, 1))
        self.assertFalse(self.reach(schema, {'label':'a'}, 1))

    def test_branching_mutual_cycle_uses_shared_graph_policy_and_plans(self):
        definitions = {}
        for index in range(30):
            target = {'$ref':f'#/$defs/n{(index+1)%30}'}
            definitions[f'n{index}'] = {'type':'object', 'properties':{'left':target, 'right':target},
                                        'additionalProperties':False}
        schema = {'$ref':'#/$defs/n0', '$defs':definitions}
        artifact = self.compile(schema, 12)['artifact']
        self.assertEqual(len(artifact['procedures']), 12)
        self.assertTrue(self.reach(schema, {'left':{'right':{}}}, 12))
