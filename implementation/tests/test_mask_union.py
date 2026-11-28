import unittest
import torch
from implementation.mask_union import MaskUnion


class Language:
    def __init__(self, words):
        self.words=words;self.cancelled=False
    def __call__(self,scores,prefix):
        if self.cancelled:raise AssertionError('dead branch called')
        ids={word[len(prefix)] for word in self.words if word[:len(prefix)]==prefix and len(word)>len(prefix)}
        result=torch.full_like(scores,-float('inf'))
        for i in ids:result[0,i]=scores[0,i]
        return result
    def cancel(self):self.cancelled=True


class MaskUnionTests(unittest.TestCase):
    def test_shared_prefix_and_diverging_branches(self):
        a=Language([[1,2,0],[3,0]]);b=Language([[1,4,0],[5,0]])
        m=MaskUnion([a,b]);scores=torch.arange(6,dtype=torch.float)[None,:]
        def allowed(prefix):
            result=m(scores,prefix)
            ids=torch.isfinite(result[0]).nonzero().flatten().tolist()
            for i in ids:self.assertEqual(result[0,i],scores[0,i])
            return ids
        self.assertEqual(allowed([]),[1,3,5])
        self.assertEqual(allowed([1]),[2,4])
        self.assertEqual(allowed([1]),[2,4])
        self.assertEqual(allowed([1,4]),[0]);self.assertTrue(a.cancelled)
        m.cancel();self.assertTrue(b.cancelled)

    def test_failure_route_remains_available(self):
        a=Language([[1,0]]);b=Language([[2,3,0]])
        m=MaskUnion([a,b]);scores=torch.zeros((1,4))
        m(scores,[])
        self.assertEqual(torch.isfinite(m(scores,[2])[0]).nonzero().flatten().tolist(),[3])
        self.assertTrue(a.cancelled)
        with self.assertRaisesRegex(ValueError,'NONSEQUENTIAL'):m(scores,[2,3,0])

    def test_real_native_failure_and_value_languages_with_exact_budget(self):
        import json
        import tempfile
        from pathlib import Path
        from implementation.live_comparison import HoleMasks
        from implementation.run_semantic_tasks import FAILURES,parse_final
        # Deliberately include a token crossing the failure marker boundary.
        vocabulary=['0','1','\n!FA','IL ']+sorted(set(''.join(FAILURES)))+['!FA','EOS']
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'vocab.json'
            path.write_text(json.dumps(dict(vocabulary=vocabulary,eos_id=len(vocabulary)-1)))
            masks=HoleMasks(path,None,len(vocabulary))
            try:
                self.assertGreaterEqual(masks.prewarm(),0)
                self.assertEqual(len(masks.domains),4)
                masks.prewarm();self.assertEqual(len(masks.domains),4)
                for code,head in [(code,head) for code in sorted(FAILURES) for head in [len(vocabulary)-2]]:
                    tokens=[head,3]+[vocabulary.index(c) for c in code]+[len(vocabulary)-1]
                    mask,_=masks.make(dict(kind='CHOICE',options=['yes','no']),len(tokens))
                    prefix=[];scores=torch.zeros((1,len(vocabulary)))
                    for token in tokens:
                        self.assertTrue(torch.isfinite(mask(scores,prefix)[0,token]));prefix.append(token)
                    self.assertEqual(parse_final(''.join(vocabulary[i] for i in prefix[:-1])),{'failure':code})
                    mask.cancel()
                # Conformance-only mode excludes failure even with ample tokens.
                mask,kind=masks.make(dict(kind='CHOICE',options=['yes','no']),100,allow_semantic_failure=False)
                self.assertEqual(kind,'native_finite')
                self.assertEqual(torch.isfinite(mask(scores,[])[0]).nonzero().flatten().tolist(),[0,1])
                mask.cancel()
                # Failure cannot fit two tokens, but a valid option still can.
                mask,_=masks.make(dict(kind='CHOICE',options=['yes','no']),2)
                self.assertEqual(torch.isfinite(mask(scores,[])[0]).nonzero().flatten().tolist(),[0,1])
                self.assertEqual(torch.isfinite(mask(scores,[0])[0]).nonzero().flatten().tolist(),[len(vocabulary)-1])
                mask.cancel()
            finally:masks.close()
