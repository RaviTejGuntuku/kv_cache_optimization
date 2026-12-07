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

if __name__=='__main__':unittest.main()
