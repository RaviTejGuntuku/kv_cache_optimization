import copy
import unittest
from implementation.run_benchmark_tasks import calendar_case, telemetry_case, spores_case, cheese_case, scores_case
from implementation.run_semantic_tasks import run


class BenchmarkTasks(unittest.TestCase):
    def test_original_calendar_task(self):
        case = calendar_case()
        result = run(case)
        self.assertTrue(result['schema_valid'])
        self.assertEqual(len(result['trace']), 5)
        self.assertNotIn('additionalProperties', case['schema'])
        for step in result['trace']:
            self.assertEqual(step['packet']['task'], case['task'])
            self.assertNotIn('expected', step['packet'])

    def test_calendar_exact_budget_and_explicit_failure(self):
        case = calendar_case()
        full = run(case)
        exact = copy.deepcopy(case)
        exact['max_output_bytes'] = full['result']['output_bytes']
        exact['script'].pop()  # No room for an extra key: no extra-field question.
        self.assertTrue(run(exact)['schema_valid'])
        failure = copy.deepcopy(case)
        failure['script'] = [dict(path='/event_date', kind='VALUE',
                                  response={'failure': 'MODEL_REFUSED'})]
        failure['expected'] = {'status': 'error', 'code': 'MODEL_REFUSED'}
        self.assertNotIn('value', run(failure)['result'])

    def test_numeric_benchmark_tasks(self):
        for case in [telemetry_case(), spores_case()]:
            self.assertTrue(run(case)['schema_valid'])

    def test_spores_missing_evidence_failure(self):
        case = spores_case()
        case['script'] = [
            dict(path='/spores_observed', kind='CHOICE', response=1),
            dict(path='/spore_count_estimate', kind='VALUE', response={'failure': 'EVIDENCE_MISSING'}),
        ]
        case['expected'] = {'status': 'error', 'code': 'EVIDENCE_MISSING'}
        result = run(case)
        self.assertNotIn('value', result['result'])
        self.assertEqual(result['trace'][-1]['packet']['target'], '/spore_count_estimate')

    def test_optional_controller_original_extraction(self):
        case = cheese_case()
        result = run(case)
        self.assertTrue(result['schema_valid'])
        self.assertEqual(result['trace'][0]['packet']['target'], '/rind_microlattice')
        self.assertEqual(len(result['trace'][0]['packet']['options']), 3)
        # Authored conformance alternatives on the unchanged schema. These do not
        # answer the original prose; they verify that absent and false differ.
        absent = copy.deepcopy(case)
        absent['script'][0]['response'] = 0
        absent['expected']['value'].pop('rind_microlattice')
        self.assertTrue(run(absent)['schema_valid'])
        false = copy.deepcopy(case)
        false['script'][0]['response'] = 1
        false['script'][3] = dict(path='/culture_lineage', kind='PRESENCE', response=0)
        false['expected']['value']['rind_microlattice'] = False
        false['expected']['value'].pop('culture_lineage')
        self.assertTrue(run(false)['schema_valid'])

    def test_spores_else_branch_conformance_alternative(self):
        case = spores_case()
        case['script'] = [
            dict(path='/spores_observed', kind='CHOICE', response=0),
            dict(path='/odor_descriptor', kind='VALUE', response='earthy'),
            dict(path='/spore_print_richness', kind='PRESENCE', response=0),
            dict(path='/spore_count_estimate', kind='PRESENCE', response=0),
            dict(path='', kind='CHOICE', response=0),
        ]
        case['expected']['value'] = {'spores_observed': False, 'odor_descriptor': 'earthy'}
        self.assertTrue(run(case)['schema_valid'])

    def test_scores_original_task_order_and_optional_role(self):
        case = scores_case()
        result = run(case)
        self.assertTrue(result['schema_valid'])
        self.assertEqual([x['userId'] for x in result['result']['value']], ['user_001','user_002','user_003'])
        self.assertNotIn('role', result['result']['value'][2])
        self.assertEqual(result['trace'][0]['packet']['breakpoint'], 'COUNT')
