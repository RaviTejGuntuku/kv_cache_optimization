"""Local contract checks; these do not claim MI355X hardware validation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import xgrammar
from .. import run_headroom44 as original
from . import run
from .request import write
from .session import XGrammarEngine


class LocalContracts(unittest.TestCase):
    def test_frozen_inputs_and_grid_equal_existing_study(self):
        tasks, inputs = run.load_inputs()
        self.assertEqual((tasks, inputs), original.load_inputs())
        for phase, expected in [('full',528), ('pilot',42)]:
            cells = run.plan(tasks, phase)
            self.assertEqual(cells, original.plan(tasks, phase))
            self.assertEqual(len(cells), expected)
            shards = [[] for _ in range(8)]
            for c in cells:
                i = next(i for i,t in enumerate(tasks) if t['task_id']==c['task_id'])
                j = next(i for i,(m,_) in enumerate(run.MODEL_REGISTRY) if m==c['model'])
                shards[(i*len(run.MODEL_REGISTRY)+j)%8].append(c)
            self.assertEqual(len({c['attempt_id'] for s in shards for c in s}), expected)
            if phase == 'full': self.assertEqual([len(s) for s in shards], [66]*8)
            owners = {}
            for i,s in enumerate(shards):
                for c in s:
                    key = c['model'],c['task_id']
                    self.assertEqual(owners.setdefault(key,i),i)

    def test_immutable_json_and_atomic_collision(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'raw'/'final.json'
            write(path, {'first':1})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError): write(path, {'second':2})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(json.loads(before), {'first':1})
            self.assertEqual(list(path.parent.glob('.pending-*')), [])

    def test_copied_engine_uses_upstream_portable_mask(self):
        engine = XGrammarEngine.__new__(XGrammarEngine)
        engine.bits = torch.tensor([[-2147483648, 1]],dtype=torch.int32)
        class Matcher:
            def fill_next_token_bitmask(self, bits): pass
        engine.matcher = Matcher()
        logits = torch.zeros(33)
        apply = xgrammar.apply_token_bitmask_inplace
        calls = []
        def local_apply(logits, bits, **kwargs):
            calls.append(kwargs['backend'])
            # Native upstream CPU tensor implementation is a local mask oracle;
            # actual torch_compile HIP backend is checked by on-node smoke.py.
            apply(logits, bits, backend='torch_native')
        with patch.object(xgrammar, 'apply_token_bitmask_inplace', side_effect=local_apply):
            engine.mask(logits)
        self.assertEqual(calls, ['torch_compile'])
        self.assertEqual(torch.isfinite(logits).nonzero().flatten().tolist(), [31,32])


if __name__ == '__main__': unittest.main()
