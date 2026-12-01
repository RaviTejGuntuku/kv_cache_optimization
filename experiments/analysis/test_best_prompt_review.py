import json
from pathlib import Path
import tempfile
import unittest
from experiments.analysis.best_prompt_review import score, semantic, compact, store

class BestPromptReviewTests(unittest.TestCase):
    def test_legacy_placeholder_is_not_a_semantic_score(self):
        self.assertEqual(score({'semantic_score':'not_scored'}),{})
        self.assertTrue(score({'optimizer_semantic':{'passed':True},'semantic_score':'old'})['passed'])

    def test_source_review_is_separate_from_automatic_result(self):
        card={'automatic':{'passed':False},'review':{'decision':'pass'}}
        self.assertEqual(semantic(card),'pass')
        self.assertFalse(card['automatic']['passed'])
        self.assertEqual(semantic({'automatic':{},'review':None}),'unknown')

    def test_exact_calls_loaded_separately_and_raw_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=root/'raw.json'
            value={'system':'ours','status':'valid_completion','schema_valid':True,'output':'{"x":1}',
                   'optimizer_semantic':{'passed':False},'calls':[{'input_text':'exact\nsource','text':'1','hole':{'target':'/x'}}]}
            raw.write_text(json.dumps(value));before=raw.read_bytes()
            ours=compact(raw,'Best ours')
            baseline=dict(ours,system='xgrammar_ordered',label='Historical XGrammar',automatic={'passed':True},calls=[])
            row=store(root/'out','original60','model','task',[ours,baseline],{'x':1},['Historical, not contemporaneous'])
            self.assertTrue(row['baseline_better'])
            d=json.loads((root/'out'/row['file']).read_text());call=d['cards'][0]['calls'][0]
            self.assertNotIn('input_text',call)
            exact=json.loads((root/'out'/call['evidence_file']).read_text())
            self.assertEqual(exact['input_text'],'exact\nsource')
            self.assertEqual(raw.read_bytes(),before)

if __name__=='__main__':unittest.main()
