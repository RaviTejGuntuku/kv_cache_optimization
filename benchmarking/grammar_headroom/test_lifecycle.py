import os
from pathlib import Path
import subprocess
import tempfile
import unittest

class LifecycleTests(unittest.TestCase):
    def test_create_gpu_count_is_explicit(self):
        import json
        definitions=Path('scripts/runpod_idle_guard.sh').read_text().split('\ncase "$MODE" in')[0]
        with tempfile.TemporaryDirectory() as tmp:
            for count in ['1','2','0']:
                env={**os.environ,'RUNPOD_API_KEY':'test-unused','RUNPOD_SSH_KEY':'test-unused',
                     'RUNPOD_STATE_DIR':tmp,'RUNPOD_CREATE_GPU_COUNT':count}
                result=subprocess.run(['bash','-c',definitions+'\ncreate_payload'],env=env,text=True,capture_output=True)
                if count=='0':self.assertNotEqual(result.returncode,0)
                else:self.assertEqual(json.loads(result.stdout)['gpuCount'],int(count))

    def test_stop_preserves_unsynced_disk(self):
        definitions=Path('scripts/runpod_idle_guard.sh').read_text().split('\ncase "$MODE" in')[0]
        for deadline,sync in [(0,0),(0,1),(1,1)]:
            with tempfile.TemporaryDirectory() as tmp:
                env={**os.environ,'RUNPOD_API_KEY':'test-unused','RUNPOD_SSH_KEY':'test-unused','RUNPOD_STATE_DIR':tmp,'RUNPOD_DEADLINE_STOP':str(deadline)}
                tail=f'''\nload_state() {{ :; }}
resolve_pod() {{ RUNPOD_POD_ID=test; RUNPOD_SSH_HOST=test; RUNPOD_SSH_PORT=22; }}
sync_remote_to_local() {{ return {sync}; }}
stop_pod() {{ echo STOP_CALLED; }}
save_state() {{ echo "STOPPED_AT=${{STOPPED_AT:-}}"; }}
stop_session
'''
                r=subprocess.run(['bash','-c',definitions+tail],env=env,text=True,capture_output=True)
                self.assertEqual(r.returncode,0,r.stderr);self.assertIn('STOP_CALLED',r.stdout)
                line=[s for s in r.stdout.splitlines() if s.startswith('STOPPED_AT=')][0]
                self.assertEqual(line=='STOPPED_AT=',bool(deadline or sync))

if __name__=='__main__':unittest.main()
