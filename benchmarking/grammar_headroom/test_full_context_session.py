import gzip
import json
from pathlib import Path
import tempfile
import unittest
from benchmarking.grammar_headroom.full_context_session import pilot_gate
from benchmarking.grammar_headroom.journal import Journal


class PilotGateTests(unittest.TestCase):
    def fixture(self,root):
        for model in ('qwen14','mistral24'):
            block=root/('pilot_'+model);block.mkdir()
            (block/'smoke.json').write_text(json.dumps({'native_equivalence':True}))
            for i in range(3):
                c=dict(task_id=str(i),policy='full_kv',retention=1,constraint_engine='none')
                attempt=Journal(block/'attempts').start(c)
                with gzip.open(attempt.directory/'steps.jsonl.gz','wt') as f:f.write(json.dumps({'evictions':[]})+'\n')
                attempt.finish([1],'complete',trace_file='steps.jsonl.gz')

    def test_gate_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);self.assertTrue(pilot_gate(root)['passed'])
            p=next(root.glob('*/attempts/*/final.json'));p.write_text('{}')
            with self.assertRaises(ValueError):pilot_gate(root)

    def test_eviction_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            with gzip.open(next(root.glob('*/attempts/*/steps.jsonl.gz')),'wt') as f:f.write(json.dumps({'evictions':[{'action':'evict'}]})+'\n')
            with self.assertRaises(ValueError):pilot_gate(root)
