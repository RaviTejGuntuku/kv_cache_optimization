"""Cross-artifact regressions for actual corpus cases and accounting."""
import json
import unittest
from collections import Counter
from pathlib import Path

class FinalProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=json.loads(Path('docs/final_support_profile.json').read_text())
        cls.rows={(r['benchmark'],r['id']):r for r in cls.data['rows']}
    def test_conservation(self):
        self.assertEqual(len(self.data['rows']),5223)
        self.assertEqual(len({(r['benchmark'],r['id'],r['schema_sha256']) for r in self.data['rows']}),5223)
        self.assertEqual(dict(Counter(r['status'] for r in self.data['rows'])),self.data['total'])
        self.assertEqual(sum(sum(v.values()) for v in self.data['by_benchmark'].values()),5223)
    def test_integer_and_product_examples_are_candidates(self):
        for id in ['eval-032','eval-042','eval-052','eval-263','eval-398','eval-401','eval-478']:
            self.assertEqual(self.rows['mdonigian',id]['status'],'feature_candidate',id)
    def test_array_valued_record_is_outside(self):
        r=self.rows['mdonigian','eval-476']
        self.assertEqual(r['status'],'outside_initial_profile')
        self.assertIn('unique_item_domain:non_product_field',r['outside_reasons'])
    def test_legacy_tuple_is_input_dialect_issue(self):
        for id in ['eval-346','eval-353']:
            self.assertEqual(self.rows['mdonigian',id]['status'],'invalid_schema')
    def test_nested_choices_and_plain_intersection_survive(self):
        for id in ['Github_hard/o84205','Github_medium/o19022','Github_trivial/o64859']:
            self.assertEqual(self.rows['JSONSchemaBench-test',id]['status'],'feature_candidate',id)
    def test_supported_recursive_target_is_not_silently_rejected(self):
        rows=[r for r in self.data['rows'] if r['status']=='construction_certificate_required' and 'bounded_recursive_procedure_analysis' in r['certificate_requirements']]
        self.assertTrue(rows)
        self.assertTrue(all(not r['outside_reasons'] for r in rows))
    def test_no_unexplained_residual_bucket(self):
        for r in self.data['rows']:
            if r['status']=='construction_certificate_required':
                self.assertTrue(r['certificate_requirements'])
                self.assertLessEqual(set(r['certificate_requirements']),{'bounded_recursive_procedure_analysis','exact_regex_adapter_and_completed_automaton'})
            if r['status']=='outside_initial_profile':self.assertTrue(r['outside_reasons'])
            if r['status']=='dependency_error':self.assertTrue(r['reference_errors'])

if __name__=='__main__':unittest.main()
