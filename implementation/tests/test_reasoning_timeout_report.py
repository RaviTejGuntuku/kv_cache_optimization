import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('timeout_report',Path(__file__).resolve().parents[2]/'experiments/analysis/reasoning_timeout_report.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


class TimeoutReportTests(unittest.TestCase):
    def test_complete_censored_pending_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=root/'old';new=root/'new'
            for p in (old,new):(p/'attempts').mkdir(parents=True)
            (old/'manifest.json').write_text('{}')
            selection=[]
            for i in range(3):
                path=old/'attempts'/f'cell{i}.json'
                path.write_text(json.dumps(dict(status='generation_deadline',reasoning=True,calls=[{'phase':'reasoning','input_text':'exact prompt','text':'answer','input_ids':[1],'output_ids':[2]}],schema={'type':'string'},generation_seconds=120)))
                selection.append(dict(cell_id=f'cell{i}',task_id=f'T{i}',system='ours',mask_mode=2,original_attempt_file=path.name,original_attempt_sha256=report.sha(path),original_generation_cap_seconds=120))
            (new/'manifest.json').write_text(json.dumps(dict(selection=selection,original_manifest_sha256=report.sha(old/'manifest.json'))))
            valid=[dict(seconds=t,observed=True,valid_completion_by_threshold=t>=300,outcome='valid_completion' if t>=300 else 'still_running') for t in report.THRESHOLDS]
            censor=[dict(seconds=t,observed=t<=300,valid_completion_by_threshold=False,outcome='still_running' if t<=300 else 'unobserved') for t in report.THRESHOLDS]
            for i,(status,observations) in enumerate([('valid_completion',valid),('operational_censor',censor)]):
                (new/'attempts'/f'cell{i}.json').write_text(json.dumps(dict(status=status,original_attempt=selection[i],threshold_observations=observations,generation_seconds=250 if i==0 else 400)))
            result=report.generate_report(old,new,root/'report',graphs=False)
            self.assertEqual(result['statuses'],{'valid_completion':1,'operational_censor':1,'pending':1})
            self.assertEqual(result['finalized'],2)
            self.assertEqual(result['thresholds'][2]['counts'],{'valid_completion':1,'unobserved':2})
            self.assertEqual(result['thresholds'][0]['counts'],{'still_running':2,'unobserved':1})
            detail=json.loads((root/'report'/result['rows'][0]['detail']).read_text())
            self.assertEqual(detail['original']['calls'][0]['input_text'],'exact prompt')
            self.assertNotIn('input_ids',detail['original']['calls'][0])
            self.assertIsNone(result['rows'][2]['extended_generation_seconds'])
            path=old/'attempts'/'cell0.json';path.write_text('{}')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                report.generate_report(old,new,root/'report',graphs=False)
