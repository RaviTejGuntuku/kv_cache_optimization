"""Token-budget reachability, independently enumerated over a toy vocabulary."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

RUNTIME = Path(os.environ.get('SCHEMA_RUNTIME', str(Path(__file__).resolve().parents[1]/'build/schema-runtime')))


class FiniteMasks(unittest.TestCase):
    def call(self, values, vocabulary, eos, budget, tokens):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'request.json'
            path.write_text(json.dumps(dict(values=values,vocabulary=vocabulary,eos_id=eos,max_tokens=budget,tokens=tokens)))
            p=subprocess.run([str(RUNTIME.with_name('finite-mask')),str(path)],capture_output=True,text=True)
            self.assertIn(p.returncode,[0,1],p.stderr)
            return json.loads(p.stdout)

    def test_exact_token_language_and_completion_budget(self):
        vocabulary=['a','b','ab','aa','x','','<eos>']; eos=6
        values=['a','ab','aab','b']
        for budget in [0,1,2,3,4]:
            accepted=[]
            for n in range(budget):
                for seq in itertools.product(range(5),repeat=n):
                    if ''.join(vocabulary[i] for i in seq) in values:
                        accepted.append(seq+(eos,))
            prefixes={seq[:i] for seq in accepted for i in range(len(seq)+1)} | {()}
            for prefix in prefixes:
                expected=sorted({seq[len(prefix)] for seq in accepted if seq[:len(prefix)]==prefix and len(seq)>len(prefix)})
                result=self.call(values,vocabulary,eos,budget,list(prefix))
                self.assertEqual(result['allowed'],expected,(budget,prefix,result))
                if prefix and prefix[-1]==eos: self.assertEqual(result['status'],'complete')
                elif not expected: self.assertEqual(result['status'],'no_completion_within_limits')
                else: self.assertEqual(result['status'],'pending')

    def test_eos_and_invalid_transitions(self):
        vocab=['0','1','10','00','','EOS']; eos=5
        # Two tokens total means one value token and EOS. '1' is a valid prefix
        # of 10 but cannot finish within budget, so only token '10' is legal.
        self.assertEqual(self.call(['10'],vocab,eos,2,[])['allowed'],[2])
        self.assertEqual(self.call(['10'],vocab,eos,2,[1])['status'],'error')
        for tokens in [[eos],[4],[99],[-1],[True],[2,eos,0]]:
            self.assertEqual(self.call(['10'],vocab,eos,3,tokens)['status'],'error')
        self.assertEqual(self.call([''],vocab,eos,1,[])['allowed'],[eos])

    def test_choice_indices_and_failure_frame(self):
        # Same core accepts the final-frame control language; this is not yet
        # wired into the serving backend or its reasoning channel.
        failure='\n!FAIL EVIDENCE_MISSING'
        vocab=['0','1',failure,'EOS']; eos=3
        result=self.call(['0','1',failure],vocab,eos,2,[])
        self.assertEqual(result['allowed'],[0,1,2])
        self.assertEqual(self.call(['0','1',failure],vocab,eos,2,[2,eos])['wire'],failure)
