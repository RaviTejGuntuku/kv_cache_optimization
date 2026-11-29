import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from . import test_schema_stress_results as fixture_module
from .analyze_schema_stress import validate
from .schema_stress_protocol import worker_grid, grid
from .schema_stress_merge import merge
from .schema_stress_parallel import batch_size

SPEC=Path('experiments/specs/20261108__schema_stress_24')


class ParallelSchemaTests(unittest.TestCase):
    def test_full_tasks_are_disjoint_complete_and_keep_all_conditions_together(self):
        tasks=json.loads((SPEC/'tasks.json').read_text())
        shards=[worker_grid(tasks,'full',i,4) for i in range(4)]
        self.assertEqual([len(s) for s in shards],[96]*4)
        ids=[c['attempt_id'] for s in shards for c in s]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(set(ids),{c['attempt_id'] for c in grid(tasks,'full')})
        for t in tasks:
            counts=[sum(c['task']==t for c in s) for s in shards]
            self.assertEqual(sorted(counts),[0,0,0,16])
        with self.assertRaises(ValueError):
            worker_grid(tasks,'full',0,4,['nonexistent'])

    def test_merge_checks_complete_disjoint_pilot_and_preserves_raw_bytes(self):
        tasks=json.loads((SPEC/'tasks.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'fixture'
            fixture_module.SchemaStressResultsTests().fixture(source,SPEC)
            original=json.loads((source/'run_manifest.json').read_text())
            inputs=[]
            for i in range(4):
                worker=root/f'worker-{i}';(worker/'raw').mkdir(parents=True)
                m=copy.deepcopy(original)
                cells=worker_grid(tasks,'pilot',i,4)
                m.update(spec_root=str(SPEC),planned_cells=cells,worker_index=i,workers=4,
                         code_hashes={'schema_stress_model.py':'frozen','schema_stress_parallel.py':str(i)},
                         batch_task_ids=[t['task_id'] for t in tasks])
                (worker/'run_manifest.json').write_text(json.dumps(m))
                for cell in cells:
                    aid=cell['attempt_id']
                    shutil.copytree(source/'raw'/aid,worker/'raw'/aid)
                inputs.append(worker)
            for bad in [inputs[:3],inputs+[inputs[0]]]:
                with self.assertRaisesRegex(ValueError,'Overlapping, missing'):
                    merge(bad,root/'bad')
            path=inputs[-1]/'run_manifest.json';saved=path.read_text();m=json.loads(saved)
            m['code_hashes']['schema_stress_model.py']='changed';path.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,'protocol mismatch'):
                merge(inputs,root/'bad')
            path.write_text(saved)
            out=root/'combined';merge(inputs,out)
            self.assertTrue(validate(out)['passed'])
            for p in (source/'raw').glob('*/final.json'):
                self.assertEqual(p.read_bytes(),(out/'raw'/p.parent.name/'final.json').read_bytes())
            count,minutes=batch_size(out,24)
            self.assertEqual(count,24)
            self.assertLessEqual(minutes,120)


if __name__=='__main__':
    unittest.main()
