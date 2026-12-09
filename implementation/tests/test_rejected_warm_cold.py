import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from implementation.gpu import rejected_warm_cold as run


class RejectedWarmColdTests(unittest.TestCase):
    def test_warm_reuses_artifact_and_each_call_gets_fresh_session(self):
        artifact=Mock()
        ev=SimpleNamespace(vocabulary='vocab',tokenizer=Mock(),model=SimpleNamespace(config=SimpleNamespace(vocab_size=10)),
            backend=Mock(),session_type=object,seconds_remaining=lambda:300,model_id='model',revision='pin')
        task={'id':'t','schema':{'type':'string'}}
        row={'status':'valid_completion','schema_valid':True,'calls':[{'input_ids':[1],'output_ids':[2]}]}
        with tempfile.TemporaryDirectory() as directory, \
                patch('torch.cuda.synchronize'), \
                patch.object(run.shared,'prepare',return_value=(artifact,{'status':'prepared','preparation_seconds':2})) as prepare, \
                patch.object(run.resident,'evaluate',side_effect=[dict(row),dict(row)]) as evaluate, \
                patch.object(run,'finish'), \
                patch.object(run,'semantic_result',return_value=({'passed':True},None)):
            rows=run.measure(ev,task,None,Path(directory))
        self.assertEqual(prepare.call_count,1)
        self.assertEqual(evaluate.call_count,2)
        self.assertTrue(all(c.args[2] is artifact for c in evaluate.call_args_list))
        self.assertEqual([r['timing']['schema_preparation_seconds'] for r in rows],[2,0])
        self.assertTrue(all(c.kwargs['decoding']=='greedy' for c in evaluate.call_args_list))
        artifact.close.assert_called_once()
