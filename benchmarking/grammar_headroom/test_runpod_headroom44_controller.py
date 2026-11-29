from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch, Mock
from .runpod_headroom44_pipeline import Pipeline


class RunPodControllerTests(unittest.TestCase):
    def test_four_gpu_session_reads_approved_rate_and_deadline(self):
        with tempfile.TemporaryDirectory() as temporary:
            home=Path(temporary);state=home/'.runpod_idle_guard';state.mkdir()
            deadline=int(time.time()+1000)
            (state/'testpod.state').write_text(f'SESSION_STOP_AT={deadline}\n')
            p=Pipeline(4,23.92,'B200');p.ledger=home/'events.jsonl'
            p.call=Mock(side_effect=[
                'RUNPOD_POD_ID=pod-test\nRUNPOD_POD_COST_PER_HR=23.92\nRUNPOD_SSH_PORT=1234\nRUNPOD_SSH_HOST=example.invalid',
                '/tmp/test-key\ntestpod\n10800'])
            with patch('pathlib.Path.home',return_value=home):p.connect()
            self.assertEqual(p.deadline,deadline)
            self.assertEqual(p.gpus,4)
            self.assertIn('RUNPOD_MAX_SESSION_SECONDS',p.call.call_args_list[1].args[0][2])

    def test_price_above_approved_cap_is_rejected(self):
        p=Pipeline(4,23.92,'B200')
        p.call=Mock(return_value='RUNPOD_POD_ID=test\nRUNPOD_POD_COST_PER_HR=24.0')
        with self.assertRaisesRegex(RuntimeError,'approved session rate'):p.connect()

    def test_failed_sync_stop_falls_back_to_immediate_billing_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Pipeline();p.ledger=Path(temporary)/'events.jsonl';p.deadline=time.time()+1000
            p.call=Mock(side_effect=[RuntimeError('sync unavailable'),''])
            p.stop(True)
            self.assertEqual(p.call.call_count,2)
            self.assertEqual(p.call.call_args.kwargs['env']['RUNPOD_DEADLINE_STOP'],'1')


if __name__=='__main__':unittest.main()
