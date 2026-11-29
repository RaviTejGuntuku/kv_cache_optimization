import json
from pathlib import Path
import tempfile
import unittest

from .structured_generation_merge import merge


class MergeTests(unittest.TestCase):
    def test_requires_complete_disjoint_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            cells=[dict(attempt_id=str(i)*24) for i in [1,2]]
            workers=[]
            for i,cell in enumerate(cells):
                worker=root/str(i)
                record=worker/'raw'/cell['attempt_id']/'final.json'
                record.parent.mkdir(parents=True)
                record.write_text('{}')
                manifest=dict(experiment='structured_generation_headroom', phase='pilot',
                    purpose='study',cohort_cells=cells,planned_cells=[cell],platform='vista',
                    budgets={},packages={},code_hashes={},workers=2,worker_index=i,
                    started_at=1,finished_at=2)
                (worker/'run_manifest.json').write_text(json.dumps(manifest))
                workers.append(worker)
            merged=merge(root/'merged',workers)
            self.assertEqual(merged['planned_cells'],cells)
            self.assertEqual(len(list((root/'merged/raw').glob('*/final.json'))),2)
            with self.assertRaises(ValueError):
                merge(root/'missing',workers[:1])


if __name__=='__main__':
    unittest.main()
