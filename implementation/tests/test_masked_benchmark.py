from types import SimpleNamespace
import unittest
from implementation.run_masked_benchmark import run_scores


class ByteTokenizer:
    def encode(self,text,add_special_tokens=False):
        return SimpleNamespace(ids=list(text.encode('utf-8')))


class MaskedBenchmark(unittest.TestCase):
    def test_original_scores_through_persistent_masks(self):
        result=run_scores(ByteTokenizer(),[bytes([i]) for i in range(256)]+[b''],256)
        self.assertTrue(result['task']['schema_valid'])
        self.assertEqual(len(result['native_mask_sessions']),12)
        self.assertEqual(result['compiled_profile_count'],4)
        self.assertEqual(result['task']['result']['value'][2]['userId'],'user_003')
        self.assertNotIn('role',result['task']['result']['value'][2])
        for hole in result['native_mask_sessions']:
            self.assertEqual(hole['tokens'][-1],256)
            self.assertGreaterEqual(hole['remaining_tokens'],0)
