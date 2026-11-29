from __future__ import annotations

import unittest

from benchmarking.runners.run_headroom_2_extension import (
    _full_k_grid,
    _make_inputs,
    _maximum_shared_k,
    _paired_row,
    _parse_k_values,
    _pilot_k_grid,
    _validate_arm,
    _validate_pair,
    _validation_report,
)


class HeadroomTwoExtensionRunnerTest(unittest.TestCase):
    def test_shared_grid_reserves_one_active_reused_block(self) -> None:
        maximum = _maximum_shared_k(49152, 32768)
        self.assertEqual(maximum, 2047)
        self.assertEqual(_full_k_grid(maximum)[-2:], (1024, 2047))
        self.assertEqual(_pilot_k_grid(maximum), (1, 32, 2047))
        self.assertEqual(
            _parse_k_values("1,4,7", pilot=True, maximum_k=maximum), (1, 4, 7)
        )
        with self.assertRaisesRegex(ValueError, "configured request limits"):
            _parse_k_values("1,2048", pilot=True, maximum_k=maximum)

    def test_workload_shapes_match_regime_semantics(self) -> None:
        fresh_prefix, fresh = _make_inputs(
            k=2,
            regime="fresh",
            sample_index=4,
            seed=7,
            vocab_size=32768,
            forbidden=set(),
        )
        reused_prefix, reused = _make_inputs(
            k=2,
            regime="reused",
            sample_index=4,
            seed=7,
            vocab_size=32768,
            forbidden=set(),
        )
        self.assertIsNone(fresh_prefix)
        self.assertEqual(len(fresh[0]["prompt_token_ids"]), 32)
        self.assertEqual(len(reused_prefix[0]), 32)
        self.assertEqual(len(reused[0]["prompt_token_ids"]), 48)
        self.assertEqual(reused[0]["prompt_token_ids"][:32], reused_prefix[0])

    def test_arm_invariants_are_exact(self) -> None:
        common = {
            "overlap_window_ms": 2.0,
            "lmcache_retrieved_tokens": 0,
            "request_started_monotonic_ns": 10,
            "request_finished_monotonic_ns": 20,
        }
        fresh = {
            **common,
            "mode": "control",
            "active_query_tokens": 32,
            "num_cached_tokens": 0,
        }
        reused = {
            **common,
            "mode": "control",
            "active_query_tokens": 16,
            "num_cached_tokens": 32,
        }
        _validate_arm(fresh, regime="fresh", k=2, mode="control")
        _validate_arm(reused, regime="reused", k=2, mode="control")
        with self.assertRaisesRegex(RuntimeError, "exactly 32 cached"):
            _validate_arm({**reused, "num_cached_tokens": 16}, regime="reused", k=2, mode="control")

    def test_pair_metrics_recompute_from_raw_control_and_treatment(self) -> None:
        control = {
            "prompt_sha256": "same",
            "active_query_tokens": 16,
            "num_cached_tokens": 64,
            "lmcache_retrieved_tokens": 0,
            "request_started_monotonic_ns": 1,
            "request_finished_monotonic_ns": 2,
            "overlap_window_ms": 2.0,
        }
        treatment = {
            "prompt_sha256": "same",
            "active_query_tokens": 16,
            "num_cached_tokens": 64,
            "lmcache_retrieved_tokens": 0,
            "overlap_window_ms": 2.02,
            "copy_from_window_start_ms": 1.5,
            "deadline_met": True,
        }
        row = _paired_row(
            control=control,
            treatment=treatment,
            regime="reused",
            k=4,
            repetition=0,
            order="control_then_treatment",
        )
        self.assertEqual(row["prefetch_slack_ms"], 0.5)
        self.assertEqual(row["exposed_dma_stall_ms"], 0.0)
        self.assertEqual(row["hidden_time_fraction"], 1.0)
        self.assertAlmostEqual(row["compute_inflation_percent"], 1.0)
        _validate_pair(row)

    def test_machine_validation_catches_exact_cache_shapes(self) -> None:
        compute = []
        h2d = []
        for regime, active, cached in (("fresh", 16, 0), ("reused", 16, 16)):
            compute.append(
                {
                    "regime": regime,
                    "mode": "control",
                    "k_blocks": 1,
                    "num_cached_tokens": cached,
                    "lmcache_retrieved_tokens": 0,
                    "active_query_tokens": active,
                    "request_started_monotonic_ns": 1,
                    "request_finished_monotonic_ns": 2,
                }
            )
            h2d.append(
                {
                    "regime": regime,
                    "activity": "model_active",
                    "k_blocks": 1,
                    "bytes": 32768,
                    "copy_valid": True,
                    "num_cached_tokens": cached,
                    "lmcache_retrieved_tokens": 0,
                    "active_query_tokens": active,
                    "request_started_monotonic_ns": 3,
                    "request_finished_monotonic_ns": 4,
                    "control_request_started_monotonic_ns": 1,
                    "control_request_finished_monotonic_ns": 2,
                    "copy_ms": 0.5,
                    "control_prompt_sha256": "same",
                    "treatment_prompt_sha256": "same",
                    "control_active_query_tokens": active,
                    "control_num_cached_tokens": cached,
                    "control_lmcache_retrieved_tokens": 0,
                    "control_compute_window_ms": 2.0,
                    "treatment_compute_window_ms": 2.0,
                    "h2d_completion_from_window_start_ms": 1.0,
                    "prefetch_slack_ms": 1.0,
                    "exposed_dma_stall_ms": 0.0,
                    "hidden_time_fraction": 1.0,
                    "compute_inflation": 0.0,
                    "compute_inflation_percent": 0.0,
                    "deadline_met": True,
                }
            )
        h2d.append(
            {
                "regime": "idle",
                "activity": "idle",
                "k_blocks": 1,
                "bytes": 32768,
                "copy_valid": True,
                "request_started_monotonic_ns": 1,
                "request_finished_monotonic_ns": 2,
            }
        )
        self.assertTrue(_validation_report(compute, h2d, (1,))["passed"])


if __name__ == "__main__":
    unittest.main()
