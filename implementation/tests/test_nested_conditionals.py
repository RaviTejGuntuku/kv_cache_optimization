"""Same-controller trees specialize exact branches; cross-controller trees reject."""
import copy
import itertools
import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import compile_schema


class NestedConditionals(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def schema(self):
        return {'type': 'object', 'properties': {
            'mode': {'enum': ['a', 'b', 'c']},
            'x': {'enum': ['p', 'q']}, 'y': {'type': 'boolean'}},
            'additionalProperties': False,
            'if': {'properties': {'mode': {'const': 'a'}}, 'required': ['mode']},
            'then': {'required': ['x']},
            'else': {'if': {'properties': {'mode': {'const': 'b'}}, 'required': ['mode']},
                     'then': {'required': ['y']},
                     'else': {'not': {'required': ['x']}}}}

    def check(self, schema, values):
        compiled = self.compile(schema)
        self.assertEqual(compiled['status'], 'compiled', compiled)
        oracle = Draft202012Validator(schema)
        case = dict(id='nested', schema=schema, task='', source='', max_output_bytes=300)
        for value in values:
            result = probe(case, value)
            self.assertEqual(result['accepted_value'], oracle.is_valid(value), (value, result))

    def test_presence_values_and_every_guard_path(self):
        values = []
        for mode, x, y in itertools.product([None, 'a', 'b', 'c'], [None, 'p', 'q'], [None, False, True]):
            values.append({k: v for k, v in [('mode', mode), ('x', x), ('y', y)] if v is not None})
        self.check(self.schema(), values)
        schema = self.schema()
        del schema['if']['required']
        del schema['else']['if']['required']
        self.check(schema, values)

    def test_common_consequence_constraints_are_not_discarded(self):
        schema = self.schema()
        schema['else']['properties'] = {'x': {'const': 'q'}}
        schema['else']['else'] = {'required': ['x']}
        self.check(schema, [{'mode': mode, 'x': x, 'y': True}
                            for mode in ['a', 'b', 'c'] for x in ['p', 'q']])

    def test_then_nesting_constants_and_dead_arms(self):
        schema = self.schema()
        schema['then'] = {'if': {'properties': {'mode': {'enum': ['a', 'b']}}},
                          'then': {'required': ['x']}, 'else': False}
        schema['else'] = {'if': False, 'then': False, 'else': {'required': ['y']}}
        self.check(schema, [{'mode': m, **fields} for m in ['a', 'b', 'c']
                            for fields in [{}, {'x': 'p'}, {'y': True}, {'x': 'q', 'y': False}]])

    def test_interacting_guards_and_controller_rewrites_stay_rejected(self):
        cases = []
        for guard in [{'properties': {'y': {'const': True}}}, {'required': ['x']},
                      {'properties': {'mode': {'const': 'b'}}, 'required': ['mode', 'y']}]:
            schema = self.schema(); schema['else']['if'] = guard; cases.append(schema)
        schema = self.schema(); schema['else']['then']['properties'] = {'mode': {'const': 'c'}}; cases.append(schema)
        schema = self.schema(); schema['else']['then']['anyOf'] = [{'required': ['x']}, {}]; cases.append(schema)
        # Even an impossible nested guard cannot hide unsupported interaction.
        schema = self.schema(); schema['else']['if'] = False
        schema['else']['then'] = {'properties': {'mode': {'const': 'c'}}}; cases.append(schema)
        for schema in cases:
            result = self.compile(schema)
            self.assertEqual(result['code'], 'UNSUPPORTED_COMBINATION', result)

    def test_real_benchmark_trees_compile_and_preserve_reference(self):
        manifest = json.loads((Path(__file__).resolve().parents[2] /
            'experiments/specs/targeted_semantic60/tasks.json').read_text())
        tasks = {t['id']: t for t in manifest['tasks']}
        for identity in ['M-eval-293', 'M-eval-274', 'M-eval-283']:
            task = tasks[identity]
            # Small explicit numeric profile keeps this a conditional-constructor
            # regression; full production-profile compilation is audited separately.
            profile = {'significant_digits': 4, 'min_order': -3, 'max_order': 3}
            source = self.path / (identity + '.json')
            source.write_text(json.dumps(task['schema']))
            compiled = compile_schema(source, 8192, profile)
            self.assertEqual(compiled['status'], 'compiled', compiled)
            case = dict(id=identity, schema=task['schema'], task='', source='', max_output_bytes=8192,
                        numeric_profile=profile)
            self.assertTrue(probe(case, task['reference'])['accepted_value'], identity)
            controller = 'inspection_category' if identity == 'M-eval-293' else 'pattern_family'
            # Exercise each case's second guard, not only its first/source branch.
            instance = copy.deepcopy(task['reference'])
            if identity == 'M-eval-293':
                instance[controller] = 'incident'
                instance.update(incident_reference='INC-2026-AB', reporting_authority='coastguard')
                missing = 'incident_reference'
            elif identity == 'M-eval-274':
                instance[controller] = 'dry'; instance['floating_coating'] = False; missing = 'floating_coating'
            else:
                instance[controller] = 'streamer'; instance['weighting_wire_g'] = 0; missing = 'weighting_wire_g'
            self.assertTrue(Draft202012Validator(task['schema']).is_valid(instance))
            self.assertTrue(probe(case, instance)['accepted_value'], identity)
            del instance[missing]
            self.assertFalse(probe(case, instance)['accepted_value'], identity)


if __name__ == '__main__':
    unittest.main()
