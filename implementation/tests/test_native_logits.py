import gc
import json
from pathlib import Path
import tempfile
import unittest
import torch
from implementation.native_logits import NativeLogits


class Request:
    def __init__(self): self.output_ids=[]


class NativeLogitsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        p=Path(self.temp.name)/'vocab'
        p.write_text(json.dumps(dict(vocabulary=['0','1','2','"','a','EOS'],eos_id=5)))
        self.bridge=NativeLogits(p,{'choice':dict(kind='finite',values=['0','1']),
                                    'string':dict(kind='string',max_value_bytes=16)})
        self.addCleanup(self.bridge.close)

    def params(self,req,profile='choice',budget=2,**other):
        return dict(__req__=req,mask_profile=profile,mask_max_tokens=budget,**other)

    def test_row_reordering_and_duplicate_callbacks(self):
        a=Request(); b=Request(); pa=self.params(a); pb=self.params(b)
        out=self.bridge(torch.zeros(2,8),[pa,pb])
        self.assertEqual(torch.isfinite(out).nonzero().tolist(),[[0,0],[0,1],[1,0],[1,1]])
        a.output_ids.append(1)
        out=self.bridge(torch.zeros(2,8),[pb,pa])
        self.assertEqual(torch.isfinite(out).nonzero().tolist(),[[0,0],[0,1],[1,5]])
        self.bridge(torch.zeros(2,8),[pb,pa])
        self.assertEqual(a._native_schema_mask['state']['position'],1)
        b.output_ids.append(0)
        self.assertEqual(torch.isfinite(self.bridge(torch.zeros(2,8),[pa,pb])).nonzero().tolist(),[[0,5],[1,5]])

    def test_logits_preserved_and_mass_recorded(self):
        r=Request(); values=torch.tensor([[2.,1.,3.,0.,0.,0.]])
        original=values.clone()
        self.bridge(values,[self.params(r,mask_record_mass=True)])
        self.assertTrue(torch.equal(values[0,:2],original[0,:2]))
        expected=torch.softmax(original,dim=-1)[0,:2].sum().item()
        self.assertAlmostEqual(r._native_schema_mask['retained_mass'][0],expected,places=6)

    def test_invalid_histories_fail_closed(self):
        r=Request(); p=self.params(r)
        self.bridge(torch.zeros(1,6),[p]); r.output_ids.append(0)
        self.bridge(torch.zeros(1,6),[p]); r.output_ids.clear()
        with self.assertRaisesRegex(ValueError,'OUTPUT_PREFIX_CHANGED'): self.bridge(torch.zeros(1,6),[p])
        self.bridge.release(r)
        r.output_ids=[2]
        with self.assertRaisesRegex(RuntimeError,'MASK_ACCEPT_FAILED'): self.bridge(torch.zeros(1,6),[p])

    def test_cleanup_and_nonfinite_logits(self):
        r=Request(); p=self.params(r)
        self.bridge(torch.zeros(1,6),[p]); session=r._native_schema_mask['session']
        self.bridge.release(r)
        self.assertEqual(self.bridge.client.command(op='inspect',id=session)['status'],'error')
        r=Request(); self.bridge(torch.zeros(1,6),[self.params(r)])
        session=r._native_schema_mask['session']; del r; gc.collect()
        self.assertEqual(self.bridge.client.command(op='inspect',id=session)['status'],'error')
        r=Request()
        with self.assertRaisesRegex(ValueError,'NO_FINITE_ALLOWED_LOGIT'):
            self.bridge(torch.full((1,6),-float('inf')),[self.params(r)])

    def test_mixed_profiles_and_budget_identity(self):
        a=Request(); b=Request(); pa=self.params(a); pb=self.params(b,'string',4,mask_max_value_bytes=3)
        out=self.bridge(torch.zeros(2,6),[pa,pb])
        self.assertEqual(torch.isfinite(out[1]).nonzero().flatten().tolist(),[3])
        b.output_ids=[3,4]
        out=self.bridge(torch.zeros(1,6),[pb])
        self.assertEqual(torch.isfinite(out).nonzero().tolist(),[[0,3]])
        with self.assertRaisesRegex(ValueError,'MASK_CONFIGURATION_CHANGED'):
            self.bridge(torch.zeros(1,6),[self.params(a,budget=3)])
