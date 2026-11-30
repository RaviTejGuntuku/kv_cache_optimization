"""Exact diagnostic masks do not change accepted logits or sampler decisions."""
import base64
import hashlib
import unittest
import zlib

import numpy as np
import torch
from implementation.resident_experiment import MeasuredMask


class Engine:
    def __init__(self):self.accepted=[]
    def mask(self, logits):logits[[1,3,7]]=float('-inf')
    def accept(self, token):self.accepted.append(token)


class MeasuredMaskTraceTests(unittest.TestCase):
    def test_exact_mask_roundtrip_and_selected_token(self):
        native=Engine();engine=MeasuredMask(native,{8},0.)
        logits=torch.tensor([1.,9.,2.,3.,4.,5.,6.,7.,8.])
        expected=logits.clone();native.mask(expected)
        engine.mask(logits)
        self.assertTrue(torch.equal(logits,expected))
        engine.accept(int(logits.argmax()))
        row=engine.steps[0]
        self.assertEqual(row['argmax_token'],1)
        self.assertEqual(row['token'],8)
        self.assertTrue(row['argmax_blocked']);self.assertTrue(row['eos_allowed'])
        packed=zlib.decompress(base64.b64decode(row['mask_bits_zlib_base64']))
        recovered=np.unpackbits(np.frombuffer(packed,dtype=np.uint8),bitorder='little')[:row['mask_vocab_size']]
        self.assertEqual(recovered.tolist(),torch.isfinite(expected).int().tolist())
        self.assertEqual(hashlib.sha256(packed).hexdigest(),row['mask_packed_sha256'])
        self.assertEqual(native.accepted,[8])
        self.assertEqual(engine.metrics['distribution'],'raw_logit_softmax_for_greedy')

    def test_each_sample_labels_its_own_mask(self):
        engine=MeasuredMask(Engine(),{8},.6)
        for token in (2,4):
            engine.mask(torch.arange(9,dtype=torch.float32));engine.accept(token)
        self.assertEqual([r['token'] for r in engine.steps],[2,4])


if __name__=='__main__':unittest.main()
