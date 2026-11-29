from __future__ import annotations

import unittest

from benchmarking.headroom_empirical.adapters import _extract_request_metrics
from benchmarking.runners.run_online_prefetch_workload import (
    materialize_runtime_prompts,
    percentile,
)


class Output:
    metrics = None
    num_cached_tokens = 16
    kv_transfer_params = {
        "headroom_queue_metrics_version": 2,
        "headroom_scheduler_arrival_time": 10.0,
        "headroom_scheduler_queued_ts": 10.1,
        "headroom_scheduler_scheduled_ts": 10.4,
    }


class OnlinePrefetchWorkloadTest(unittest.TestCase):
    def test_extracts_patched_queue_metrics(self) -> None:
        metrics = _extract_request_metrics(Output())
        self.assertEqual(metrics["num_cached_tokens"], 16)
        self.assertAlmostEqual(
            metrics["measurement_metadata"]["queue_residence_ms"], 300.0
        )
        self.assertEqual(
            metrics["measurement_metadata"]["headroom_queue_metrics_version"], 2
        )

    def test_nearest_rank_percentile(self) -> None:
        self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0], 0.5), 2.0)
        self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0], 0.9), 4.0)

    def test_materializes_declared_segment_lengths(self) -> None:
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return [ord(char) for char in text]

        requests = [
            {
                "segments": [
                    {"token_start": 0, "token_end": 16, "text": "shared"},
                    {"token_start": 16, "token_end": 32, "text": "tail"},
                ]
            }
        ]
        materialize_runtime_prompts(
            requests, tokenizer=Tokenizer(), system="lmcache_exact"
        )
        self.assertEqual(len(requests[0]["_runtime_prompt"]["prompt_token_ids"]), 32)

    def test_cacheblend_places_reusable_segment_after_unique_prefix(self) -> None:
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return [ord(char) for char in text]

        requests = [
            {
                "segments": [
                    {
                        "token_start": 0,
                        "token_end": 2,
                        "text": "RR",
                        "cache_candidate": True,
                    },
                    {
                        "token_start": 2,
                        "token_end": 4,
                        "text": "UU",
                        "cache_candidate": False,
                    },
                ]
            }
        ]
        materialize_runtime_prompts(
            requests, tokenizer=Tokenizer(), system="lmcache_cacheblend"
        )
        tokens = requests[0]["_runtime_prompt"]["prompt_token_ids"]
        self.assertEqual("".join(chr(token) for token in tokens), "UU # # RR")


if __name__ == "__main__":
    unittest.main()
