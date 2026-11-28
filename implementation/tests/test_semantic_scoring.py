import unittest
from implementation.semantic_scoring import score


class ScoringTests(unittest.TestCase):
    def test_calendar_does_not_penalize_timezone_spelling(self):
        task=dict(id='T01',reference=dict(event_time='09:30:00',event_title='Meeting'))
        for spelling in ['09:30:00','09:30:00.000','09:30:00-07:00']:
            self.assertTrue(score(task,dict(status='success',value=dict(event_time=spelling,event_title='Meeting')))['passed'])
        self.assertFalse(score(task,dict(status='success',value=dict(event_time='10:30:00',event_title='Meeting')))['passed'])
        self.assertFalse(score(task,dict(status='error'))['passed'])

    def test_list_facts_and_missing_evidence(self):
        task=dict(id='T03',reference=[{'id':'a','role':'member'}])
        self.assertFalse(score(task,dict(status='success',value=[{'id':'a'}]))['passed'])
        self.assertTrue(score(dict(id='T07'),dict(status='error',code='EVIDENCE_MISSING',path='/spore_count_estimate'))['passed'])
        self.assertFalse(score(dict(id='T07'),dict(status='success',value={'count':42}))['passed'])

    def test_abstention_at_supported_controller_is_not_correct(self):
        self.assertFalse(score(dict(id='T07'),dict(status='error',code='EVIDENCE_MISSING',path='/spores_observed'))['passed'])

    def test_targeted_tasks_use_source_appropriate_rubrics(self):
        self.assertIsInstance(score(dict(id='S02'),dict(status='success',value={})),str)
        self.assertTrue(score(dict(id='S05'),dict(status='error',code='EVIDENCE_MISSING',path='/spore_count_estimate'))['passed'])
        task=dict(id='S08',reference=['ready','blocked','ready'])
        self.assertTrue(score(task,dict(status='success',value=task['reference']))['passed'])
        self.assertFalse(score(task,dict(status='success',value=['ready','ready','blocked']))['passed'])
        task=dict(id='S04',reference={'toxicity_assay_performed':True,'assay_result_mg':0.32})
        self.assertTrue(score(task,dict(status='success',value={**task['reference'],'edibility_notes':'Caution pending confirmation'}))['passed'])
        self.assertFalse(score(task,dict(status='success',value={'toxicity_assay_performed':False,'assay_result_mg':0.32}))['passed'])

    def test_radio_log_scores_facts_without_fixing_generated_id(self):
        import copy,json
        from pathlib import Path
        tasks=json.loads((Path(__file__).resolve().parents[2]/'docs/benchmark_contract_tasks/tasks.json').read_text())['tasks']
        task=next(t for t in tasks if t['id']=='T12')
        value=copy.deepcopy(task['reference'])
        value['log_entry_id']='AR-Z9X8Y7'
        value['utc_timestamp']='2026-03-12T09:22:00-05:00'
        value['ft8_sequence']['decoded_hash']=value['ft8_sequence']['decoded_hash'].upper()
        self.assertTrue(score(task,dict(status='success',value=value))['passed'])
        value['frequency_hz']=7074001
        self.assertFalse(score(task,dict(status='success',value=value))['passed'])
        value=copy.deepcopy(task['reference']);del value['ft8_sequence']
        self.assertFalse(score(task,dict(status='success',value=value))['passed'])

    def test_numeric_pilot_source_facts(self):
        import copy,json
        from pathlib import Path
        tasks=json.loads((Path(__file__).resolve().parents[2]/'docs/benchmark_contract_tasks/tasks.json').read_text())['tasks']
        for identity in ['T14','T19']:
            task=next(t for t in tasks if t['id']==identity)
            value=copy.deepcopy(task['reference'])
            if identity=='T19':value['accession_batches'].reverse()
            self.assertTrue(score(task,dict(status='success',value=value))['passed'])
            if identity=='T19':value['accession_batches'][0]['sample_count']=999
            else:del value['sedimentation_rate_mg_per_l']
            self.assertFalse(score(task,dict(status='success',value=value))['passed'])
