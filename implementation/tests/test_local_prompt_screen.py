import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from implementation.local_prompt_screen import screen, TASK_IDS, VARIANTS

class ScreenTests(unittest.TestCase):
    def test_frozen_matrix_forwards_each_bundle_without_baseline_runs(self):
        tasks=[{'id':i} for i in TASK_IDS]; seen=[]
        with tempfile.TemporaryDirectory() as temp:
            args=SimpleNamespace(output=Path(temp),systems=['ours','xgrammar_ordered','unconstrained'])
            evaluator=SimpleNamespace(args=args)
            def run(e,t,b):
                self.assertEqual(e.args.systems,['ours'])
                self.assertEqual([x['id'] for x in t],list(TASK_IDS))
                seen.append((e.args.output.name,b.renderer))
            with patch('implementation.local_prompt_screen.run',side_effect=run):screen(evaluator,tasks)
            self.assertEqual(seen,[(v,'deterministic-local-v2-'+v) for v in VARIANTS])
            self.assertEqual(args.output,Path(temp))
            self.assertEqual(len(args.systems),3)
            self.assertEqual(json.loads((Path(temp)/'screen.json').read_text())['scheduled'],48)

class RevisionTests(unittest.TestCase):
    def test_pilot_gate_and_no_repeated_tasks(self):
        from implementation.local_prompt_screen import revision
        for valid in (True,False):
            with tempfile.TemporaryDirectory() as temp:
                args=SimpleNamespace(output=Path(temp),systems=['ours'])
                evaluator=SimpleNamespace(args=args,seconds_remaining=lambda:1000)
                seen=[]
                def run(e,t,b):
                    seen.extend(x['id'] for x in t)
                    for x in t:
                        path=e.args.output/'evaluations'/f"{x['id']}__ours"/'result.json'
                        path.parent.mkdir(parents=True,exist_ok=True)
                        path.write_text(json.dumps({'status':'valid_completion','schema_valid':valid,'semantic_score':{'passed':True}}))
                tasks=[{'id':i} for i in (*TASK_IDS,'extra')]
                with patch('implementation.local_prompt_screen.run',side_effect=run):revision(evaluator,tasks)
                self.assertEqual(seen,list(TASK_IDS)+(['extra'] if valid else []))
                self.assertEqual(args.output,Path(temp))

if __name__=='__main__':unittest.main()
