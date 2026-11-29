import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from implementation.run_semantic_tasks import RUNTIME, COMPILER, invoke
from implementation.run_benchmark_tasks import calendar_case


class StringMasks(unittest.TestCase):
    def call(self,vocab,eos,budget,byte_limit,tokens,**extra):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'request.json'
            path.write_text(json.dumps(dict(kind='string',vocabulary=vocab,eos_id=eos,max_tokens=budget,
                max_value_bytes=byte_limit,tokens=tokens,**extra)))
            p=subprocess.run([str(RUNTIME.with_name('finite-mask')),str(path)],capture_output=True,text=True)
            self.assertIn(p.returncode,[0,1],p.stderr)
            return json.loads(p.stdout)

    def test_complete_language_and_budget(self):
        vocab=['"','a','\\','n','"a','a"','""','EOS']; eos=7
        for byte_limit,budget in [(1,4),(2,2),(3,3),(4,4),(5,4)]:
            accepted=[]
            for n in range(budget):
                for seq in itertools.product(range(eos),repeat=n):
                    wire=''.join(vocab[i] for i in seq)
                    try: value=json.loads(wire)
                    except ValueError: continue
                    if isinstance(value,str) and json.dumps(value,ensure_ascii=False)==wire and len(wire.encode())<=byte_limit:
                        accepted.append(seq+(eos,))
            prefixes={s[:i] for s in accepted for i in range(len(s)+1)}|{()}
            for prefix in prefixes:
                expected=sorted({s[len(prefix)] for s in accepted if s[:len(prefix)]==prefix and len(s)>len(prefix)})
                result=self.call(vocab,eos,budget,byte_limit,list(prefix))
                self.assertEqual(result['allowed'],expected,(byte_limit,budget,prefix,result))

    def test_unicode_controls_and_noncanonical_spellings(self):
        for value in ['é','中文','😀','\0\b\t\n\f\r\x0b\x1f','"\\/','\u2028','\x7f']:
            wire=json.dumps(value,ensure_ascii=False).encode()
            vocab=[[b] for b in range(256)]+[[]]
            result=self.call(vocab,256,len(wire)+1,len(wire),list(wire)+[256])
            self.assertEqual(result['status'],'complete',(wire,result))
            self.assertEqual(json.loads(result['wire']),value)
        for wire in [b'"\xed\xa0\x80"',b'"\xc0\x80"',b'"\xf4\x90\x80\x80"',
                     b'"\\u00e9"',b'"\\/"',b'"\\u000a"']:
            self.assertEqual(self.call([list(wire),[]],1,2,len(wire),[0,1])['status'],'error',wire)
        self.assertEqual(self.call(['""','EOS'],1,2,2,[],min_chars=1)['status'],'error')
        partial=self.call([[34],[195],[169],[34],[]],4,5,4,[0,1])
        self.assertEqual(partial['status'],'pending')
        self.assertIsNone(partial['wire'])
        self.assertEqual(partial['wire_bytes'],[34,195])
        self.assertEqual(partial['allowed'],[2])


    def test_closure_reservation_and_original_calendar_handoff(self):
        self.assertEqual(self.call(['"','abc','""','EOS'],3,2,5,[])['allowed'],[2])
        # Cannot spend all output bytes on content and lose the closing quote.
        self.assertNotIn(1,self.call(['"','abc','EOS'],2,4,4,[0])['allowed'])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); schema=root/'schema'; artifact=root/'artifact'; answers=root/'answers'
            schema.write_text(json.dumps(calendar_case()['schema']))
            artifact.write_text(json.dumps(invoke(COMPILER,schema,8192)['artifact']))
            answers.write_text('[]')
            decision=invoke(RUNTIME,artifact,answers)
            self.assertEqual(decision['path'],'/event_date')
            wire='"2026-09-15"'
            result=self.call([wire,'EOS'],1,2,decision['max_value_bytes'],[0,1])
            answers.write_text(json.dumps([json.loads(result['wire'])]))
            pending=invoke(RUNTIME,artifact,answers)
            self.assertEqual(pending['path'],'/event_location')
