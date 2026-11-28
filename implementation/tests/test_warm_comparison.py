"""Exercise the real repetition/lease/report path with a tiny CPU decoder."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import torch
from implementation import live_comparison as live


class Tokenizer:
    eos_token_id=0
    backend_tokenizer=SimpleNamespace(to_str=lambda:'test-tokenizer')
    def apply_chat_template(self,messages,**kwargs):return messages[0]['content']
    def encode(self,text,**kwargs):return [2]
    def decode(self,ids,**kwargs):return '1' if ids else ''


class Model:
    device='cpu'
    config=SimpleNamespace(vocab_size=3)
    def to(self,*args):return self
    def eval(self):return self
    def __call__(self,input_ids,past_key_values,use_cache):
        step=past_key_values or 0
        return SimpleNamespace(logits=torch.tensor([[[0.,3.,1.]]] if not step else [[[4.,0.,0.]]]),past_key_values=step+1)


class Mask:
    def __init__(self,*args):self.warnings=[];self.resets=0;self.consumed=0
    def reset(self):self.resets+=1;self.consumed=0
    def __call__(self,scores,generated):self.consumed=len(generated);return scores


class WarmComparison(unittest.TestCase):
    def test_repetitions_lease_reset_and_preserve_every_result(self):
        task=dict(id='case',schema={'type':'integer','const':1},schema_sha256='test',
                  input={'prompt_or_description':'Return one.'},target_outcome='valid_task_completion',reference=1)
        built=[]
        def make(*args):
            mask=Mask();built.append(mask);return mask
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=root/'manifest';manifest.write_text('{}')
            for name in ['compiler','schema-runtime','mask-server']:(root/name).write_text('test-binary')
            output=root/'result.json'
            argv=['compare','--manifest',str(manifest),'--output',str(output),'--systems','plain','xgrammar','llguidance',
                  '--repeats','2','--baseline-cache','shared','--conformance-only']
            with patch('sys.argv',argv),patch('implementation.task_manifest.load_manifest',return_value={'tasks':[task]}), \
                 patch('transformers.AutoTokenizer.from_pretrained',return_value=Tokenizer()), \
                 patch('transformers.AutoModelForCausalLM.from_pretrained',return_value=Model()), \
                 patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.get_device_name',return_value='CPU test'), \
                 patch('torch.cuda.get_device_properties',return_value=SimpleNamespace(total_memory=0)), \
                 patch.object(live,'COMPILER',root/'compiler'),patch.object(live,'RUNTIME',root/'schema-runtime'), \
                 patch.object(live,'make_baseline_mask',side_effect=make),patch.object(live,'semantic_score',return_value={}), \
                 patch.object(live.importlib.metadata,'version',return_value='test'):
                live.main()
            report=json.loads(output.read_text())
        self.assertEqual(len(report['results']),6)
        self.assertEqual([r['repetition'] for r in report['results']],[0,1]*3)
        self.assertTrue(all(r['schema_valid'] for r in report['results']))
        self.assertEqual(len(built),2)
        self.assertEqual([m.resets for m in built],[1,1])
        self.assertEqual(report['results'][-1]['baseline_cache_after']['hits'],2)
        self.assertEqual(report['results'][-1]['baseline_cache_after']['active'],0)

    def test_reset_rejects_backend_failure(self):
        mask=object.__new__(live.BaselineMask)
        mask.engine='llguidance';mask.consumed=3
        mask.matcher=SimpleNamespace(reset=lambda:False,is_error=lambda:False)
        with self.assertRaisesRegex(RuntimeError,'MASK_RESET_FAILED'):mask.reset()
        self.assertEqual(mask.consumed,3)
