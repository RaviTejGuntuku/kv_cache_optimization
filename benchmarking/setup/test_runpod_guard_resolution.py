"""Exercise the maintained guard's actual selector without RunPod API calls."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class PodResolutionTests(unittest.TestCase):
    def test_manual_stop_cannot_overlap_scheduled_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory)/'our-study.lock'
            lock.mkdir()
            env = dict(PATH=os.environ['PATH'], HOME=directory, RUNPOD_API_KEY='test',
                       RUNPOD_SSH_KEY='test', RUNPOD_STATE_DIR=directory, RUNPOD_POD_NAME='our-study')
            result = subprocess.run(['bash', 'scripts/runpod_idle_guard.sh', '--stop'],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn('Another guard is running', result.stderr)
            self.assertTrue(lock.is_dir())
            self.assertFalse((Path(directory)/'our-study.state').exists())

    def test_manual_stop_holds_lock_until_state_saved(self):
        script = Path('scripts/runpod_idle_guard.sh').read_text()
        body = script.split('  stop)\n', 1)[1].split('    ;;', 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory)/'stop.lock'
            harness = 'LOCK_DIR="$1"; stop_session() { test -d "$LOCK_DIR"; };\n' + body
            result = subprocess.run(['bash', '-e', '-c', harness, 'bash', str(lock)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(lock.exists())

    def select(self, payload):
        script=Path('scripts/runpod_idle_guard.sh').read_text()
        marker='python3 - "$RUNPOD_POD_NAME" "$json_file" <<\'PY\'\n'
        code=script.split(marker,1)[1].split('\nPY\n',1)[0]
        with tempfile.NamedTemporaryFile(mode='w',suffix='.json') as file:
            json.dump(payload,file);file.flush()
            return subprocess.run([sys.executable,'-c',code,'our-study',file.name],text=True,capture_output=True)

    def test_single_unrelated_pod_is_never_selected(self):
        result=self.select([dict(id='other',name='other-study',desiredStatus='RUNNING')])
        self.assertEqual(result.returncode,3)
        self.assertNotIn('id=other',result.stdout)

    def test_unique_named_pod_is_selected_among_other_work(self):
        result=self.select([dict(id='other',name='other-study',desiredStatus='RUNNING'),
                            dict(id='ours',name='our-study',desiredStatus='EXITED')])
        self.assertEqual(result.returncode,0)
        self.assertIn('id=ours',result.stdout)

    def test_duplicate_named_pods_remain_ambiguous(self):
        result=self.select([dict(id=str(i),name='our-study',desiredStatus='RUNNING') for i in range(2)])
        self.assertEqual(result.returncode,4)

    def test_explicit_pod_lookup_can_survive_a_rename(self):
        result=self.select(dict(id='ours',name='renamed',desiredStatus='RUNNING'))
        self.assertEqual(result.returncode,0)
        self.assertIn('id=ours',result.stdout)

    def test_v2_direct_ssh_and_cost(self):
        result=self.select({"pods": [{"id":"ours", "name":"our-study",
            "status":"RUNNING", "ssh":{"direct":{"host":"192.0.2.1","port":32100}},
            "cost":0.89, "gpu":{"id":"NVIDIA GeForce RTX 4090"}}]})
        self.assertEqual(result.returncode,0)
        for value in ["public_ip=192.0.2.1", "ssh_port=32100", "cost_per_hr=0.89"]:
            self.assertIn(value,result.stdout)

    def test_v2_pagination_includes_later_pages(self):
        script=Path('scripts/runpod_idle_guard.sh').read_text()
        helper=script.split('list_pods() {',1)[1].split('\nresolve_pod() {',1)[0]
        stub = '''api_request() {
          case "$2" in
            pods) echo '{"pods":[{"id":"a"}],"pagination":{"hasNextPage":true,"nextCursor":"a/b"}}';;
            'pods?cursor=a%2Fb') echo '{"pods":[{"id":"b"}],"pagination":{"hasNextPage":false}}';;
            *) return 1;;
          esac
        }
        '''
        result=subprocess.run(['bash','-c',stub+'list_pods() {'+helper+'\nlist_pods'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),[{"id":"a"},{"id":"b"}])

    def test_stop_uses_v2_action_body(self):
        script=Path('scripts/runpod_idle_guard.sh').read_text()
        body=script.split('stop_pod() {',1)[1].split('\n}\n',1)[0]
        with tempfile.NamedTemporaryFile() as capture:
            harness='RUNPOD_POD_ID=ours; DRY_RUN=0; log() { :; }; api_request() { printf "%s\\n" "$@" > '+capture.name+'; }; stop_pod() {'+body+'\n}; stop_pod'
            result=subprocess.run(['bash','-c',harness],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(Path(capture.name).read_text().splitlines(),['POST','pods/ours/action','{"action":"stop"}'])


if __name__=='__main__':
    unittest.main()
