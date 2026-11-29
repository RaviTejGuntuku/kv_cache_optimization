"""Long source strings remain reachable through prepared and disk-loaded masks."""
import json
from pathlib import Path
import tempfile
import unittest
import torch
from implementation.prepared_schema import PreparedSchema
from implementation.tests.test_sequential_holes import Tokenizer


class SourceValueSession:
    def __init__(self, tokenizer, value):
        self.tokenizer = tokenizer
        self.ids, self.calls, self.counters = [], [], {}
        self.context = 1000000
        self.config = {'temperature': 1.0}
        self.tokens = list(json.dumps(value).encode()) + [256]

    def generate(self, ids, budget, *, phase, engine):
        output = []
        for token in self.tokens:
            scores = torch.zeros(257)
            engine.mask(scores)
            if not torch.isfinite(scores[token]):
                raise ValueError('SOURCE_VALUE_OUTSIDE_EXECUTION_CAPACITY')
            engine.accept(token)
            output.append(token)
        if len(output) > budget:
            raise AssertionError('Certified completion budget shorter than accepted answer')
        call = dict(input_ids=list(ids), output_ids=output, phase=phase, finish_reason='eos')
        self.calls.append(call)
        self.ids = list(ids) + output[:-1]
        return call


class ExtractionCapacityTests(unittest.TestCase):
    def test_long_value_preserved_cold_and_loaded(self):
        value = ','.join(['TLS_RSA_WITH_AES_128_GCM_SHA256'] * 20)
        self.assertGreater(len(json.dumps(value).encode()), 256)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); vocab=root/'vocab.json'
            vocab.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+['EOS'],eos_id=256)))
            tokenizer=Tokenizer(); schema={'type':'string'}
            with PreparedSchema.prepare(schema,vocab,tokenizer,257,
                    completion_policy={'max_value_bytes':4096},measure_mass=False) as prepared:
                result=prepared.generate(SourceValueSession(tokenizer,value),'Copy the supplied value',value)
                self.assertEqual(result['result']['status'],'success',result['result'])
                self.assertEqual(result['result']['value'],value)
                path=root/'artifact.json';prepared.save(path)
            with PreparedSchema.load(path,vocab,tokenizer,257,
                    completion_policy={'max_value_bytes':4096}) as loaded:
                self.assertEqual(loaded.policy['max_value_bytes'],4096)
                result=loaded.generate(SourceValueSession(tokenizer,value),'Copy the supplied value',value)
                self.assertEqual(result['result']['value'],value)
            with PreparedSchema.prepare(schema,vocab,tokenizer,257,
                    completion_policy={'max_value_bytes':256},measure_mass=False) as old:
                with self.assertRaisesRegex(ValueError,'SOURCE_VALUE_OUTSIDE_EXECUTION_CAPACITY'):
                    old.generate(SourceValueSession(tokenizer,value),'Copy the supplied value',value)


if __name__=='__main__': unittest.main()
