import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch, Mock
from . import runpod_three_mode_pipeline as p


def seal(root):
    rows=p._inventory(root)
    (root/'artifact_inventory.json').write_text(json.dumps({'files':rows}))
    (root/'SHA256SUMS').write_text(''.join(r['sha256']+'  '+r['path']+'\n' for r in rows))


class ThreeModePipelineTests(unittest.TestCase):
    def pipeline(self, root, expired=False, counts=(1,1)):
        return p.Pipeline({'deadline':time.time()+(-1 if expired else 7200),'pods':[
            {'pod_id':str(i),'env':'guard-'+str(i),'host':'host'+str(i),'port':22,
             'gpu_count':count,'setup_ready':True} for i,count in enumerate(counts)]},root)

    def test_verified_sources_merge_without_provenance_in_raw_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);sources=[];cells=[{'attempt_id':str(i)} for i in range(2)]
            for i in range(2):
                s=root/('worker-'+str(i));sources.append(s)
                raw=s/'raw'/str(i);raw.mkdir(parents=True);(raw/'final.json').write_text(json.dumps(cells[i]))
                manifest=dict(experiment='test',phase='pilot',purpose='study',cohort_cells=cells,
                    platform='runpod',budgets={},packages={},code_hashes={},workers=2,worker_index=i,
                    planned_cells=[cells[i]],started_at=1,finished_at=2)
                (s/'run_manifest.json').write_text(json.dumps(manifest));seal(s)
            merged=root/'merged';p.verified_merge(merged,sources)
            self.assertEqual(len(list((merged/'raw').glob('*/final.json'))),2)
            self.assertEqual(len(list((merged/'analysis/provenance').glob('*/artifact_inventory.json'))),2)
            self.assertTrue(all(not r['path'].startswith('analysis/') for r in p._inventory(merged)))
            (sources[0]/'raw/0/final.json').write_text('corruption')
            with patch.object(p,'merge') as merger:
                with self.assertRaisesRegex(RuntimeError,'inventory mismatch'):p.verified_merge(root/'bad',sources)
                merger.assert_not_called()

    def test_hardware_specific_projection_and_three_worker_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);records=[]
            for gpu,cold,warm in [('H100',10,None),('H200',20,5)]:
                for system in p.SYSTEMS:
                    records.append(dict(gpu=gpu,system=system,phase='pilot',timings={'T_request':cold}))
                    if warm:records.append(dict(gpu=gpu,system=system,phase='warm',timings={'T_request':warm}))
            for i,row in enumerate(records):
                path=root/'raw'/str(i);path.mkdir(parents=True);(path/'final.json').write_text(json.dumps(row))
            (root/'run_manifest.json').write_text(json.dumps({'worker_manifests':[
                {'worker_index':0,'hardware':{'gpu':'H100'}},{'worker_index':1,'hardware':{'gpu':'H200'}}]}))
            estimate,details=p.forecast(root,2)
            self.assertEqual(details['per_worker_seconds'],[1164,1380]);self.assertEqual(estimate,1380)
            pipe=self.pipeline(root,counts=(1,2));self.assertEqual(pipe.workers,3)
            self.assertIn('WORKER_INDEX=2',pipe.invocation(pipe.pods[1],'pilot','run',2,1))
            self.assertIn('LOCAL_GPU=1',pipe.invocation(pipe.pods[1],'pilot','run',2,1))

    def test_both_guards_stop_even_if_connection_or_first_stop_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipe=self.pipeline(Path(tmp),expired=True);stopped=[]
            def call(args,**kwargs):
                if '--stop' in args:
                    stopped.append((args[3],kwargs['env'].get('RUNPOD_DEADLINE_STOP')))
                    if args[3]=='guard-0':raise RuntimeError('first stop failed')
                return ''
            with patch.object(pipe,'call',side_effect=call),patch.object(pipe,'connect',side_effect=RuntimeError('connect failed')), \
                 patch.object(p.signal,'signal'),patch.object(p.signal,'setitimer'),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'Guard stop failed'):pipe.run()
            self.assertCountEqual(stopped,[('guard-0','1'),('guard-1','1')])

    def test_forecast_failure_never_launches_full_and_stops_both(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pilot=root/'pilot';pilot.mkdir();(pilot/'run_manifest.json').write_text('{}')
            pipe=self.pipeline(root);phases=[]
            def stage(phase):phases.append(phase);return pilot
            with patch.object(pipe,'connect'),patch.object(pipe,'setup',return_value='same'), \
                 patch.object(pipe,'stage',side_effect=stage),patch.object(pipe,'frozen'), \
                 patch.object(pipe,'stop',return_value=None) as stop,patch.object(p,'forecast',return_value=(999999,{})), \
                 patch.object(p.signal,'signal'),patch.object(p.signal,'setitimer'),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'projection exceeds'):pipe.run()
                self.assertEqual(stop.call_count,2)
            self.assertEqual(phases,['pilot'])

    def test_fresh_pod_log_directory_precedes_background_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipe=self.pipeline(Path(tmp))
            with patch.object(pipe,'remote',side_effect=RuntimeError('capture only')) as remote:
                with self.assertRaisesRegex(RuntimeError,'capture only'):pipe.stage('pilot')
            text=remote.call_args[0][1]
            self.assertLess(text.index('mkdir -p /workspace/structured-generation-logs'),text.index('nohup'))

    def test_ready_first_pod_launches_while_second_setup_is_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipe=self.pipeline(Path(tmp));first=Mock();first.result.return_value='same'
            second=Mock();pipe.ready=[first,second]
            with patch.object(pipe,'remote',return_value='123') as remote,contextlib.redirect_stdout(io.StringIO()):
                def still_setting_up():
                    self.assertEqual(remote.call_count,1)
                    self.assertIn('WORKER_INDEX=0',remote.call_args[0][1])
                    raise RuntimeError('second setup pending')
                second.result.side_effect=still_setting_up
                with self.assertRaisesRegex(RuntimeError,'second setup pending'):pipe.stage('pilot')

    def test_per_pod_setup_ready_does_not_race_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipe=self.pipeline(Path(tmp));pipe.pods[1]['setup_ready']=False;commands=[]
            with patch.object(pipe,'remote',side_effect=lambda pod,text:commands.append((pod['pod_id'],text)) or 'packages'):
                pipe.setup(pipe.pods[0]);pipe.setup(pipe.pods[1])
            self.assertEqual(sum('SETUP_ONLY=1' in text for _,text in commands),1)
            self.assertEqual(next(pod for pod,text in commands if 'SETUP_ONLY=1' in text),'1')


if __name__=='__main__':unittest.main()
