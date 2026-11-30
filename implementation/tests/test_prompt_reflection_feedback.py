import copy
import json
import unittest
from decimal import Decimal
from implementation.prompt_reflection_feedback import build_reflection_feedback, serialize_feedback


class ReflectionFeedbackTests(unittest.TestCase):
    def fixture(self):
        task = {'id':'example', 'input':{'prompt_or_description':'Measured keel bonding resistance 2.7 ohm.'}, 'schema':{'type':'object'}, 'reference':{'secret':'not generation'}}
        row = {'status':'valid_completion','schema_valid':True,'output':'{}',
               'optimizer_semantic':{'status':'semantic_fail','passed':False,'issues':[{'path':'/keel','expected':2.7,'actual':None,'disposition':'fail'}]},
               'generation':{'trace':[{'decision':{'path':'/keel','kind':'OPTIONAL_VALUE'},'question':'What is the measured keel value?', 'wire':'{"missing":true}', 'call':{'finish_reason':'eos'},'mask_metrics':{'argmax_blocked_steps':0,'per_step':[{'huge':'omitted'}]},'context_budget':{'input_tokens':50,'remaining_answer_tokens':950}}]}}
        return task,row

    def test_exact_evidence_and_no_mutation(self):
        task,row=self.fixture();before=copy.deepcopy((task,row))
        pack=build_reflection_feedback(task,row,raw_path='raw/result.json')
        self.assertEqual(pack['calls'][0]['answer']['text'],'{"missing":true}')
        self.assertEqual(pack['calls'][0]['question']['text'],'What is the measured keel value?')
        self.assertEqual(pack['calls'][0]['mask']['argmax_blocked_steps'],0)
        self.assertNotIn('per_step',serialize_feedback(pack));self.assertNotIn('secret',serialize_feedback(pack))
        self.assertEqual((task,row),before)
        for item in pack['source_excerpts']:
            e=item['excerpt'];self.assertEqual(e['text'],task['input'][item['field']][e['start']:e['end']])

    def test_large_repetition_unicode_and_many_issues_bounded(self):
        task,row=self.fixture();task['input']['prompt_or_description']='雪'*20000
        row['generation']['trace'][0]['wire']='</think>'*10000
        row['optimizer_semantic']['issues']*=30
        pack=build_reflection_feedback(task,row,max_chars=5000)
        self.assertLessEqual(len(serialize_feedback(pack)),5000)
        self.assertTrue(pack['calls'][0]['answer']['truncated'])
        self.assertGreater(pack['omitted']['issues'],0)
        self.assertFalse(pack['budget']['tokenizer_checked'])

    def test_parent_decision_matches_missing_child_not_prefix_collision(self):
        task,row=self.fixture();row['optimizer_semantic']['issues'][0]['path']='/keel/value'
        row['generation']['trace'].append({'decision':{'path':'/keelish','kind':'VALUE'},'question':'unrelated','wire':'0'})
        pack=build_reflection_feedback(task,row)
        self.assertEqual(len(pack['calls']),1)
        self.assertEqual(pack['calls'][0]['matched_issue_paths'][0]['text'],'/keel/value')

    def test_call_only_fallback_is_labelled_and_actual(self):
        task,row=self.fixture();row.pop('generation');row['calls']=[{'hole':{'target':'/keel','kind':'VALUE'},'conversation_messages':[{'role':'user','content':'context then actual question'}],'text':'0'}]
        call=build_reflection_feedback(task,row)['calls'][0]
        self.assertEqual(call['question_location'],'calls.conversation_messages.last_user')
        self.assertEqual(call['question']['text'],'context then actual question')

    def test_success_and_failure_without_document(self):
        task,row=self.fixture()
        for semantic in ({'status':'semantic_pass','passed':True},{'status':'no_document','passed':False}):
            row['optimizer_semantic']=semantic
            pack=build_reflection_feedback(task,row)
            self.assertEqual(pack['semantic_pass'],semantic['passed'])
            self.assertTrue(pack['calls'])

    def test_budget_validation(self):
        for budget in (100,True,1.5):
            with self.assertRaises(ValueError):build_reflection_feedback({}, {}, max_chars=budget)

    def test_nested_exact_decimal_scoring_evidence(self):
        task,row=self.fixture()
        actual={'value':Decimal('1.0500000000000000000001')}
        row['optimizer_semantic']['issues'][0]['actual']=actual
        before=copy.deepcopy(row)
        pack=build_reflection_feedback(task,row)
        self.assertEqual(json.loads(pack['issues'][0]['actual']['text']),
                         {'value':{'decimal':'1.0500000000000000000001'}})
        self.assertEqual(row,before)
        self.assertLessEqual(len(serialize_feedback(pack)),16000)

if __name__=='__main__':unittest.main()
