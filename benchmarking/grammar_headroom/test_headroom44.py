import json
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from jsonschema.validators import validator_for
from .run_headroom44 import load_inputs, plan
from .structured_generation_session import Session


class Headroom44Tests(unittest.TestCase):
    def test_grid_is_single_pass_and_shards_keep_modes_together(self):
        tasks, _ = load_inputs()
        cells = plan(tasks,'full')
        self.assertEqual(len(cells),528)
        self.assertEqual(len({c['attempt_id'] for c in cells}),528)
        self.assertEqual({c['phase'] for c in cells},{'primary'})
        self.assertEqual({c['system'] for c in cells},{'unconstrained','xgrammar','llguidance'})
        self.assertEqual(len({c['model'] for c in cells}),4)
        self.assertEqual(len(plan(tasks,'pilot')),42)
        for task in tasks:
            for model in {c['model'] for c in cells}:
                own=[c for c in cells if c['task_id']==task['task_id'] and c['model']==model]
                self.assertEqual(len(own),3)

    def test_controls_preserve_source_assertions_and_witnesses(self):
        tasks, inputs = load_inputs()
        for task in tasks:
            original, backend, _ = inputs[task['task_id']]
            oracle=validator_for(original)(original)
            translated=validator_for(original)(backend)
            examples=json.loads(Path(task['examples_path']).read_text())
            for value in examples['valid']:
                self.assertTrue(oracle.is_valid(value),task['task_id'])
                self.assertTrue(translated.is_valid(value),task['task_id'])
            for negative in examples['invalid']:
                self.assertEqual(oracle.is_valid(negative['instance']),
                                 translated.is_valid(negative['instance']),task['task_id'])

    def test_prefill_decode_and_first_token_measured_in_same_generation(self):
        model=SimpleNamespace(device=torch.device('cpu'),config=SimpleNamespace(max_position_embeddings=100),
             generation_config=SimpleNamespace(to_dict=lambda:dict(eos_token_id=2)))
        tokenizer=SimpleNamespace(decode=lambda ids,**kw:repr(ids))
        session=Session(model,tokenizer,'Qwen/Qwen3-8B',time.monotonic()+10,instrument=True,
                        progress=lambda *a,**k:None)
        def prefix(ids):
            session.ids=list(ids)
            session.logits=torch.tensor([0.,1.,0.])
        def forward(ids):session.ids.extend(ids)
        session.prefix=prefix
        session.forward=forward
        with patch('benchmarking.grammar_headroom.structured_generation_session.sample',side_effect=[1,2]):
            call=session.generate([10],20,phase='final')
        self.assertEqual(call['output_ids'],[1,2])
        self.assertEqual(call['finish_reason'],'eos')
        self.assertGreaterEqual(call['time_to_first_token_seconds'],call['prefill_wall_seconds'])
        self.assertGreaterEqual(call['decode_wall_seconds'],0)
        self.assertEqual(session.measured_components()['gpu_event_pairs'],0)


if __name__=='__main__':unittest.main()
