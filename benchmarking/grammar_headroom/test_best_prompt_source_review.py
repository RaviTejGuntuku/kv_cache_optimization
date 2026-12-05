import json
from pathlib import Path
import tempfile
import unittest
from benchmarking.grammar_headroom.best_prompt_source_review import save, load, key


class SourceReviewTests(unittest.TestCase):
    def test_persistence_isolation_clear_and_stale_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'report.json').write_text(json.dumps({'cohorts':[{'id':'c','rows':[{'model':'m','task':'t','file':'task.json'}]}]}))
            task={'cards':[{'raw_result_sha256':'abc','output':'{}','automatic':{'passed':False}}]}
            (root/'task.json').write_text(json.dumps(task)); original=(root/'task.json').read_bytes()
            value=dict(cohort='c',model='m',task='t',method=0,raw_result_sha256='abc',decision='pass',note='source supports it')
            save(value,root); self.assertEqual(load(root)[key(value)]['decision'],'pass')
            self.assertEqual((root/'task.json').read_bytes(),original)
            save({**value,'decision':'fail'},root);self.assertEqual(load(root)[key(value)]['decision'],'fail')
            with self.assertRaises(ValueError):save({**value,'raw_result_sha256':'stale'},root)
            with self.assertRaises(ValueError):save({**value,'method':-1},root)
            save({**value,'decision':'clear'},root);self.assertEqual(load(root),{})
            task['cards'][0]['output']=None;(root/'task.json').write_text(json.dumps(task))
            with self.assertRaises(ValueError):save(value,root)


if __name__=='__main__':unittest.main()
