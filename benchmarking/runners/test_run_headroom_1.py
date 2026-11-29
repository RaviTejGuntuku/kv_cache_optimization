from __future__ import annotations

import time
import unittest

from benchmarking.headroom_empirical.adapters import lmcache_materialized_tokens
from benchmarking.headroom_studies.headroom_1 import turn_shapes
from benchmarking.runners.run_headroom_1 import (
    _cohort_measurement,
    _run_sequence,
    _token_digest,
    _validate_turn_runtime,
)


def _metric(admitted: float, first: float, last: float) -> dict:
    return {
        "measurement_metadata": {
            "scheduler_scheduled_ts": admitted,
            "headroom_scheduler_first_token_ts": first,
            "headroom_scheduler_last_token_ts": last,
        }
    }


class HeadroomOneRunnerTest(unittest.TestCase):
    def test_runtime_cache_invariants_fail_immediately(self) -> None:
        base = {
            "turn": 2,
            "prompt_tokens": 64,
            "output_tokens": 64,
            "reusable_tokens": 32,
            "num_cached_tokens": 16,
            "dram_hit_tokens": 16,
            "hbm_hit_tokens": 0,
        }
        _validate_turn_runtime(rows=[base], condition="lmcache")
        with self.assertRaisesRegex(RuntimeError, "complete reusable history"):
            _validate_turn_runtime(
                rows=[{**base, "dram_hit_tokens": 0}], condition="lmcache"
            )

    def test_cohort_boundaries_use_first_admission_and_last_completion(self) -> None:
        row = _cohort_measurement(
            metrics=[_metric(11.0, 14.0, 20.0), _metric(12.0, 15.0, 22.0)],
            release_ts=10.0,
            condition="lmcache",
            batch_size=2,
            repetition=1,
            shape=turn_shapes((64,))[0],
        )
        self.assertEqual(row["end_to_end_prefill_makespan_ms"], 5000.0)
        self.assertEqual(row["engine_prefill_makespan_ms"], 4000.0)
        self.assertEqual(row["whole_batch_decode_ms"], 7000.0)

    def test_token_digest_is_stable_and_order_sensitive(self) -> None:
        self.assertEqual(_token_digest([1, 2, 3]), _token_digest([1, 2, 3]))
        self.assertNotEqual(_token_digest([1, 2, 3]), _token_digest([3, 2, 1]))

    def test_materialized_tokens_come_from_connector_records(self) -> None:
        self.assertEqual(
            lmcache_materialized_tokens(
                {
                    "measurement_metadata": {
                        "lmcache_headroom_timing_records": [
                            {"oracle_hbm_materialized_tokens": 32},
                            {"oracle_hbm_materialized_tokens": 16},
                        ]
                    }
                }
            ),
            48,
        )

    def test_measured_repetitions_replay_identical_prompts(self) -> None:
        class Tokenizer:
            vocab_size = 20000
            all_special_ids: list[int] = []

        class Adapter:
            def get_tokenizer(self):
                return Tokenizer()

            def measure_batch(self, prompts, *, max_tokens, ignore_eos, seed):
                now = time.monotonic()
                return [
                    {
                        "output_token_ids": [7] * max_tokens,
                        "num_cached_tokens": max(
                            0, len(prompt["prompt_token_ids"]) - 16
                        ),
                        "lmcache_retrieved_tokens": 0,
                        "wall_time_ms": 1.0,
                        "measurement_metadata": {
                            "scheduler_scheduled_ts": now,
                            "headroom_scheduler_first_token_ts": now + 0.001,
                            "headroom_scheduler_last_token_ts": now + 0.002,
                            "lmcache_headroom_timing_records": [
                                {
                                    "oracle_hbm_materialized_tokens": max(
                                        0, len(prompt["prompt_token_ids"]) - 16
                                    )
                                }
                            ],
                        },
                    }
                    for prompt in prompts
                ]

        first, _ = _run_sequence(
            adapter=Adapter(),
            condition="lmcache",
            batch_size=1,
            repetition=1,
            prefill_schedule=(16, 32),
            seed=3,
            measured=True,
        )
        second, _ = _run_sequence(
            adapter=Adapter(),
            condition="lmcache",
            batch_size=1,
            repetition=2,
            prefill_schedule=(16, 32),
            seed=3,
            measured=True,
        )
        self.assertEqual(
            [row["prompt_token_sha256"] for row in first],
            [row["prompt_token_sha256"] for row in second],
        )
        self.assertEqual([row["prompt_tokens"] for row in first], [16, 32])
        self.assertEqual([row["output_tokens"] for row in first], [16, 32])
        self.assertEqual([row["new_input_tokens"] for row in first], [16, 0])


if __name__ == "__main__":
    unittest.main()
