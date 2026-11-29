import csv
import json
from pathlib import Path
import tempfile
import unittest
from . import three_mode_hardware_report as hardware


def row(gpu, task, phase, seconds, mode='xgrammar', status='valid', seed=0):
    return dict(gpu=gpu, node=gpu+'-node', model='Qwen/Qwen3-8B', revision='fixed', task_id=task,
        phase=phase, system=mode, seed=seed, status=status, attempt_id='-'.join(map(str,(gpu,task,phase,mode,seed))),
        timings=dict(T_request=seconds,T_setup=min(1,seconds),T_reason=min(2,max(0,seconds-1)),T_final=min(4,max(0,seconds-3))),
        work=dict(reasoning_generated=20,final_generated=40))


class HardwareReportTests(unittest.TestCase):
    def test_schema_bar_parts_preserve_request_time_and_outcome(self):
        value=row('H100','benchmark-stress-38','primary',10,status='incomplete')
        self.assertEqual(hardware.request_parts(value),[1,2,4,3])
        self.assertEqual(sum(hardware.request_parts(value)),10)
        self.assertEqual(hardware.status_marker(value),'B')
        self.assertEqual(hardware.status_marker(dict(value,status='unsupported_schema')),'R')
        self.assertEqual(hardware.status_marker(dict(value,status='schema_error')),'!')
        self.assertEqual(hardware.status_marker(dict(value,status='valid')),'')
        self.assertEqual(sorted(['benchmark-stress-10','benchmark-stress-2'],key=hardware.schema_sort),
                         ['benchmark-stress-2','benchmark-stress-10'])
        value['timings']['T_request']=1
        with self.assertRaisesRegex(ValueError,'components'):
            hardware.request_parts(value)

    def test_matched_pairs_do_not_pool_hardware_or_unmatched_cold(self):
        rows=[row('H100','A','pilot',10),row('H100','A','warm',5),row('H100','B','pilot',1000),
            row('H200','A','pilot',100),row('H200','A','warm',25),
            row('H100','C','pilot',999,status='unsupported_schema'),row('H100','C','warm',1),
            row('H100','A','warm',1,seed=1)]
        groups={group['gpu']:group for group in hardware.summarize(rows,'pilot') if group['mode']=='xgrammar'}
        self.assertEqual(groups['H100']['all_generated_cold_median_seconds'],505)
        self.assertEqual(groups['H100']['cold_component_totals_seconds']['request'],1010)
        self.assertAlmostEqual(sum(groups['H100']['cold_component_percentages'].values()),100)
        self.assertEqual(groups['H100']['matched_n'],1)
        self.assertEqual(groups['H100']['matched_cold_median_seconds'],10)
        self.assertEqual(groups['H100']['matched_warm_median_seconds'],5)
        self.assertEqual(groups['H200']['matched_cold_median_seconds'],100)
        self.assertEqual(groups['H200']['matched_warm_median_seconds'],25)
        self.assertEqual(hardware.rates(rows[0])['final_model_tokens_per_second'],10)

    def test_duplicate_attempt_pair_key_is_not_silently_selected(self):
        original=row('H100','A','pilot',10)
        with self.assertRaisesRegex(ValueError,'Duplicate cold'):
            hardware.summarize([original,dict(original,attempt_id='retry')],'pilot')

    def make_run(self, root):
        (root/'analysis').mkdir()
        (root/'analysis/validation.json').write_text('{"passed":true}')
        (root/'run_manifest.json').write_text('{"phase":"pilot"}')
        rows=[]
        for gpu in ('H100','H200'):
            for mode in hardware.MODES:
                rows.append(row(gpu,'A','pilot',10,mode))
                if gpu=='H200':rows.append(row(gpu,'A','warm',5,mode))
        for value in rows:
            path=root/'raw'/value['attempt_id'];path.mkdir(parents=True)
            (path/'final.json').write_text(json.dumps(value))
        (root/'artifact_inventory.json').write_text(json.dumps({'files':hardware._inventory(root)}))
        return rows

    def test_report_writes_separate_hardware_outputs_and_detects_raw_tamper(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);rows=self.make_run(root)
            result=hardware.report(root)
            self.assertEqual(len(result['groups']),6)
            self.assertTrue(all(group['matched_n']==0 for group in result['groups'] if group['gpu']=='H100'))
            self.assertTrue(all(group['matched_n']==1 for group in result['groups'] if group['gpu']=='H200'))
            with (root/'analysis/hardware_attempts.csv').open() as stream:
                exported=list(csv.DictReader(stream))
            self.assertEqual(len(exported),len(rows))
            self.assertEqual({value['gpu'] for value in exported},{'H100','H200'})
            self.assertTrue((root/'analysis/hardware_timing.png').read_bytes().startswith(b'\x89PNG'))
            self.assertTrue((root/'analysis/hardware_timing.pdf').read_bytes().startswith(b'%PDF'))
            self.assertTrue((root/'analysis/schema_timing_primary.png').read_bytes().startswith(b'\x89PNG'))
            self.assertTrue((root/'analysis/schema_timing_warm.pdf').read_bytes().startswith(b'%PDF'))
            (next((root/'raw').glob('*/final.json'))).write_text('{}')
            with self.assertRaisesRegex(ValueError,'inventory'):
                hardware.load_verified(root)

    def test_failed_validation_blocks_any_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);self.make_run(root)
            (root/'analysis/validation.json').write_text('{"passed":false}')
            with self.assertRaisesRegex(ValueError,'passed Mac'):
                hardware.report(root)
            self.assertFalse((root/'analysis/hardware_attempts.csv').exists())


if __name__=='__main__':unittest.main()
