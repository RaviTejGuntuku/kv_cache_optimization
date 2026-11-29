"""Independent lexical and budget oracle for numeric value masks."""
import itertools
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from implementation.run_semantic_tasks import RUNTIME, COMPILER, invoke
from implementation.run_benchmark_tasks import telemetry_case

NUMBER=re.compile(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z')


class NumberMasks(unittest.TestCase):
    def call(self,vocab,eos,budget,byte_limit,tokens,**extra):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'request.json'
            path.write_text(json.dumps(dict(kind='number',vocabulary=vocab,eos_id=eos,
                max_tokens=budget,max_value_bytes=byte_limit,tokens=tokens,**extra)))
            p=subprocess.run([str(RUNTIME.with_name('finite-mask')),str(path)],capture_output=True,text=True)
            self.assertIn(p.returncode,[0,1],p.stderr)
            return json.loads(p.stdout)

    def test_complete_language_and_two_budgets(self):
        vocab=['0','1','-','.','e','+','1e','01','EOS']; eos=8
        for byte_limit,budget in [(0,3),(1,1),(1,2),(2,3),(3,3),(4,4)]:
            accepted=[]
            for n in range(budget):
                for seq in itertools.product(range(eos),repeat=n):
                    wire=''.join(vocab[i] for i in seq)
                    if len(wire)<=byte_limit and NUMBER.fullmatch(wire): accepted.append(seq+(eos,))
            prefixes={s[:i] for s in accepted for i in range(len(s)+1)}|{()}
            for prefix in prefixes:
                expected=sorted({s[len(prefix)] for s in accepted if s[:len(prefix)]==prefix and len(s)>len(prefix)})
                result=self.call(vocab,eos,budget,byte_limit,list(prefix))
                self.assertEqual(result['allowed'],expected,(byte_limit,budget,prefix,result))

    def test_exponent_and_atomic_rejection(self):
        vocab=['-','1.2','e+','3','0','EOS']; eos=5
        result=self.call(vocab,eos,5,7,[0,1,2,3,eos])
        self.assertEqual((result['status'],result['wire']),('complete','-1.2e+3'))
        # Prefix-valid 'e+' cannot be offered with no room for exponent and EOS.
        self.assertNotIn(2,self.call(vocab,eos,3,7,[1])['allowed'])
        self.assertNotIn(2,self.call(vocab,eos,5,4,[1])['allowed'])
        self.assertEqual(self.call(vocab,eos,5,7,[eos])['status'],'error')
        self.assertNotIn(1,self.call(vocab,eos,5,7,[],integer=True)['allowed'])
        self.assertEqual(self.call(vocab,eos,5,7,[4,4])['status'],'error')
        self.assertEqual(self.call(vocab,eos,2,1,[],compiled_max_bytes=100)['allowed'],[3,4])
        self.assertEqual(self.call(vocab,eos,2,101,[],compiled_max_bytes=100)['status'],'error')

    def test_original_telemetry_numeric_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); schema=root/'schema'; artifact=root/'artifact'; answers=root/'answers'
            schema.write_text(json.dumps(telemetry_case()['schema']))
            artifact.write_text(json.dumps(invoke(COMPILER,schema,8192)['artifact']))
            answers.write_text('[]')
            decision=invoke(RUNTIME,artifact,answers)
            self.assertEqual(decision['path'],'/apogee_m')
            result=self.call(['312.5','EOS'],1,2,decision['max_value_bytes'],[0,1])
            answers.write_text(json.dumps([result['wire']]))
            pending=invoke(RUNTIME,artifact,answers)
            self.assertEqual(pending['path'],'/wing_loading_kgm2')
            self.assertEqual(pending['committed']['/apogee_m'],{'serialized_json':'312.5'})
