import copy
import json
from pathlib import Path
import unittest

from implementation.targeted_semantic_scoring import score, RUBRICS


class TargetedSemanticScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = {t['id']: t for t in json.loads((RUBRICS.parent/'tasks.json').read_text())['tasks']}

    def test_every_task_has_frozen_rubric_and_reference_acceptance_is_not_blind(self):
        self.assertEqual(set(self.tasks), set(json.loads(RUBRICS.read_text())['tasks']))
        for identity, task in self.tasks.items():
            expected = 'unscored' if identity == 'T15' else 'semantic_pass'
            self.assertEqual(score(task, task['reference'])['status'], expected, identity)

    def test_generated_id_is_not_reference_literal(self):
        t=self.tasks['T12'];v=copy.deepcopy(t['reference']);v['log_entry_id']='AR-Z9Z9Z9'
        self.assertTrue(score(t,v)['passed'])
        v['log_entry_id']='AR-invalid'
        self.assertFalse(score(t,v)['passed'])

    def test_time_and_hex_normalization(self):
        t=self.tasks['T12'];v=copy.deepcopy(t['reference']);v['utc_timestamp']='2026-03-12T09:22:00-05:00';v['ft8_sequence']['decoded_hash']=v['ft8_sequence']['decoded_hash'].upper()
        self.assertTrue(score(t,v)['passed'])
        v['utc_timestamp']='2026-03-12T09:22:00'
        self.assertFalse(score(t,v)['passed'])

    def test_wrong_fact_and_boolean_numeric_confusion_fail(self):
        t=self.tasks['M-eval-434'];v=copy.deepcopy(t['reference']);v['platen_hardness_shore']=True
        self.assertEqual(score(t,v)['status'],'semantic_fail')
        v['platen_hardness_shore']=72.5
        self.assertEqual(score(t,v)['status'],'semantic_pass')
        v['platen_hardness_shore']=72.6
        self.assertEqual(score(t,v)['status'],'semantic_fail')

    def test_prose_paraphrase_is_review_not_false_fail(self):
        t=self.tasks['M-eval-140'];v=copy.deepcopy(t['reference']);v['structural_notes']='Aft bilge pitting needs sanding and repainting.'
        self.assertEqual(score(t,v)['status'],'unscored')
        v['hull_stress_coefficient']=99
        self.assertEqual(score(t,v)['status'],'semantic_fail')

    def test_unknown_extra_source_facts_require_review(self):
        t=self.tasks['M-eval-319'];v=copy.deepcopy(t['reference']);v['edibility_notes']='Further lab confirmation is needed.'
        self.assertEqual(score(t,v)['status'],'unscored')

    def test_identified_array_order_and_duplicate_identity(self):
        t=self.tasks['T19'];v=copy.deepcopy(t['reference']);v['accession_batches'].reverse()
        self.assertTrue(score(t,v)['passed'])
        v['accession_batches'][0]=copy.deepcopy(v['accession_batches'][1])
        self.assertFalse(score(t,v)['passed'])

    def test_numeric_sequence_order_is_significant(self):
        t=self.tasks['M-eval-324'];v=copy.deepcopy(t['reference']);v['kombucha_pH_profile'].reverse()
        self.assertFalse(score(t,v)['passed'])

    def test_unsupported_reference_prose_is_not_rewarded(self):
        t=self.tasks['T15'];v=copy.deepcopy(t['reference'])
        self.assertIsNone(score(t,v)['passed'])
        del v['finds'][0]['laboratory_notes']
        self.assertTrue(score(t,v)['passed'])

    def test_changed_task_cannot_reuse_rubric(self):
        t=copy.deepcopy(self.tasks['T12']);t['input']['prompt_or_description']='Different task'
        self.assertEqual(score(t,t['reference'])['issues'][0]['reason'],'rubric_task_mismatch')

    def test_missing_fact_fails(self):
        t=self.tasks['M-eval-434'];v=copy.deepcopy(t['reference']);del v['escapement_count']
        self.assertFalse(score(t,v)['passed'])

    def test_source_absence_and_unused_default_do_not_require_reference_fields(self):
        t=self.tasks['B-o60293'];v=copy.deepcopy(t['reference'])
        for key in ('confluent-license','keystore_secret','virtual_network_plugin_labels','virtual_network_name'):
            del v['control-center'][key]
        self.assertTrue(score(t,v)['passed'])
        v['control-center']['keystore_secret']='invented-secret'
        self.assertFalse(score(t,v)['passed'])

    def test_explicit_source_configuration_still_required(self):
        t=self.tasks['B-o60293']
        for section,key in [('control-center','virtual_network_enabled'),('kafka','client_security_protocol'),('kafka','client_sasl_mechanism'),('kafka','client_sasl_kerberos_service_name'),('kafka','kerberos_enabled')]:
            v=copy.deepcopy(t['reference']);del v[section][key]
            self.assertFalse(score(t,v)['passed'],key)
        v=copy.deepcopy(t['reference']);v['control-center']['ciphers']=v['control-center']['ciphers'][:230]
        self.assertFalse(score(t,v)['passed'])

    def test_unspecified_secret_reference_names_need_review(self):
        t=self.tasks['B-o60293'];v=copy.deepcopy(t['reference'])
        for key in ('kerberos_jaas_secret','kerberos_keytab_secret','kerberos_krb5_secret'):
            del v['kafka'][key]
        self.assertEqual(score(t,v)['status'],'unscored')
        self.assertEqual(score(t,v)['field_counts']['review'],3)
        v=copy.deepcopy(t['reference']);v['kafka']['kerberos_jaas_secret']='custom-jaas-reference'
        self.assertEqual(score(t,v)['status'],'unscored')

    def test_explicit_preference_order_is_required(self):
        t=self.tasks['B-kb_1095_Normalized'];v=copy.deepcopy(t['reference']);v['admissionReviewVersions'].reverse()
        self.assertFalse(score(t,v)['passed'])


if __name__=='__main__': unittest.main()
