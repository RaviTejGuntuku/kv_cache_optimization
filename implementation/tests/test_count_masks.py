"""Range masks compared with independent enumeration on small intervals."""
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from implementation.run_semantic_tasks import RUNTIME, COMPILER, invoke, parse_final
from implementation.run_benchmark_tasks import scores_case


class CountMasks(unittest.TestCase):
    def call(self, lo, hi, vocabulary, eos, budget, tokens):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'request.json'
            path.write_text(json.dumps(dict(kind='count', min_count=lo,max_count=hi,
                vocabulary=vocabulary,eos_id=eos,max_tokens=budget,tokens=tokens)))
            p=subprocess.run([str(RUNTIME.with_name('finite-mask')),str(path)],capture_output=True,text=True)
            self.assertIn(p.returncode,[0,1],p.stderr)
            return json.loads(p.stdout)

    def test_exact_language_and_budget(self):
        vocab=['0','1','2','10','12','00','','EOS']; eos=7
        for lo,hi in [(0,0),(0,12),(2,12),(10,21),(21,22),(99,100)]:
            for budget in [1,2,3]:
                accepted=[]
                for n in range(budget):
                    for seq in itertools.product(range(6),repeat=n):
                        wire=''.join(vocab[i] for i in seq)
                        if wire and str(int(wire))==wire and lo<=int(wire)<=hi:
                            accepted.append(seq+(eos,))
                prefixes={seq[:i] for seq in accepted for i in range(len(seq)+1)}|{()}
                for prefix in prefixes:
                    expected=sorted({s[len(prefix)] for s in accepted if s[:len(prefix)]==prefix and len(s)>len(prefix)})
                    result=self.call(lo,hi,vocab,eos,budget,list(prefix))
                    self.assertEqual(result['allowed'],expected,(lo,hi,budget,prefix,result))

    def test_large_interval_is_compact(self):
        vocab=list('0123456789')+['EOS']; eos=10
        result=self.call(0,100000000,vocab,eos,10,[])
        self.assertEqual(result['allowed'],list(range(10)))
        self.assertLess(result['automaton_states'],100)
        self.assertEqual(self.call(0,100000000,vocab,eos,10,[1]+[0]*8+[eos])['status'],'complete')
        for tokens in [[0,0],[eos],[9]*9,[-1],[True]]:
            self.assertEqual(self.call(0,100000000,vocab,eos,10,tokens)['status'],'error')
        self.assertEqual(self.call(3,2,vocab,eos,10,[])['status'],'error')

    def test_original_scores_count_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            schema=root/'schema.json'; artifact=root/'artifact.json'; answers=root/'answers.json'
            schema.write_text(json.dumps(scores_case()['schema']))
            artifact.write_text(json.dumps(invoke(COMPILER,schema,8192)['artifact']))
            answers.write_text('[]')
            decision=invoke(RUNTIME,artifact,answers)
            self.assertEqual(decision['kind'],'COUNT')
            result=self.call(decision['min_count'],decision['max_count'],list('0123456789')+['EOS'],10,2,[3,10])
            answers.write_text(json.dumps([parse_final(result['wire'])]))
            pending=invoke(RUNTIME,artifact,answers)
            self.assertEqual(pending['path'],'/0/score')
            self.assertEqual(pending['committed']['/@count'],3)
