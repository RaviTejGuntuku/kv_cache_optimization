import json
from pathlib import Path
import random
import tempfile
import unittest
from implementation.adversarial_context60 import choose_resistant,ResistantSession,run_task
from implementation.context_admission import ByteChatTokenizer
from implementation.prepared_schema import PreparedSchema

class AdversarialContextTests(unittest.TestCase):
    def test_refuses_eos_and_whole_token_closure(self):
        vocab=[b'a',b'"',b'b"',b''];rng=random.Random(0)
        for _ in range(20):self.assertEqual(choose_resistant([0,1,2,3],b'"',vocab,3,rng),(0,False))
        self.assertTrue(choose_resistant([1,2,3],b'"',vocab,3,rng)[1])
        # An accepting one-digit index does not terminate until explicit EOS.
        self.assertEqual(choose_resistant([0,1],b'1',[b'0',b''],1,rng),(0,False))
        with self.assertRaisesRegex(AssertionError,'EMPTY_ALLOWED_MASK'):choose_resistant([],b'',vocab,3,rng)

    def test_real_backend_success_and_pre_generation_refusals(self):
        tok=ByteChatTokenizer();vocab=[bytes([i]) for i in range(256)]+[b'']
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'vocab.json';path.write_text(json.dumps(dict(vocabulary=[list(v) for v in vocab],eos_id=256)))
            schema={'type':'string','minLength':1,'maxLength':4,'pattern':'^[a-z]+$'}
            h=PreparedSchema.prepare(schema,path,tok,257,completion_policy=dict(max_value_bytes=8),measure_mass=False)
            try:
                task=dict(id='test',schema=schema,input={'prompt_or_description':'Extract a string.'})
                r=run_task(h,task,tok,vocab,256,'',100000,20,0)
                self.assertEqual([x['status'] for x in r['records']],['expected_pre_generation_refusal','expected_pre_generation_refusal','admitted','valid_completion'])
                self.assertGreater(r['records'][-1]['forced_closing_steps'],0)
                self.assertTrue(r['records'][-1]['schema_valid'])
            finally:h.close()

if __name__=='__main__':unittest.main()
