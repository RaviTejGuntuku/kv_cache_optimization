from __future__ import annotations

import unittest

from benchmarking.runners.run_headroom_2 import (
    _distribution,
    _prompt_sha256,
    _target_prompts,
    _validate,
    _validate_compute_record,
    _validate_dma_record,
)


class HeadroomTwoRunnerTest(unittest.TestCase):
    def test_prompt_digest_is_stable_and_order_sensitive(self) -> None:
        prompts = [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [3, 4]}]
        self.assertEqual(_prompt_sha256(prompts), _prompt_sha256(prompts))
        self.assertNotEqual(
            _prompt_sha256(prompts), _prompt_sha256(list(reversed(prompts)))
        )

    def test_runtime_records_fail_before_end_of_sweep(self) -> None:
        compute = {
            "mode": "control",
            "overlap_window_ms": 1.0,
            "active_query_tokens": 512,
            "num_cached_tokens": 496,
            "lmcache_retrieved_tokens": 0,
        }
        self.assertEqual(
            _validate_compute_record(compute, required_reusable_tokens=496), 512
        )
        with self.assertRaisesRegex(RuntimeError, "compute window"):
            _validate_compute_record(
                {**compute, "overlap_window_ms": 0.0}, required_reusable_tokens=496
            )
        dma = {
            "activity": "model_active",
            "mode": "dma",
            "direction": "h2d",
            "blocks": 1,
            "bytes": 32768,
            "copy_valid": True,
            "copy_ms": 1.0,
            "overlap_window_ms": 1.0,
            "deadline_met": True,
            "lmcache_retrieved_tokens": 496,
            "active_query_tokens": 512,
            "control_active_query_tokens": 512,
            "control_prompt_sha256": "same",
            "treatment_prompt_sha256": "same",
        }
        _validate_dma_record(
            dma,
            direction="h2d",
            blocks=1,
            required_reusable_tokens=496,
            expected_active_query_tokens=512,
        )
        with self.assertRaisesRegex(RuntimeError, "scheduler chunk shape"):
            _validate_dma_record(
                {**dma, "active_query_tokens": 256},
                direction="h2d",
                blocks=1,
                required_reusable_tokens=496,
                expected_active_query_tokens=512,
            )
        with self.assertRaisesRegex(RuntimeError, "paired prompts differ"):
            _validate_dma_record(
                {**dma, "treatment_prompt_sha256": "different"},
                direction="h2d",
                blocks=1,
                required_reusable_tokens=496,
                expected_active_query_tokens=512,
            )

    def test_target_shape_preserves_reusable_prefix(self) -> None:
        prefixes = [[10] * 32, [11] * 32]
        prompts = _target_prompts(
            reusable_prefixes=prefixes,
            active_tokens_per_conversation=32,
            sample_index=5000,
            seed=7,
            vocab_size=8192,
            forbidden=set(),
        )
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[0]["prompt_token_ids"][:32], prefixes[0])
        self.assertEqual(len(prompts[0]["prompt_token_ids"]), 64)
        self.assertEqual(
            prompts[0]["__kv_transfer_params"], {"lmcache.skip_save": "true"}
        )

    def test_distribution_retains_requested_statistics(self) -> None:
        stats = _distribution([1.0, 2.0, 3.0])
        self.assertEqual(stats["count"], 3)
        self.assertEqual(stats["median"], 2.0)
        self.assertEqual(stats["mean"], 2.0)

    def test_validation_recomputes_slowdown(self) -> None:
        compute = [
            {
                "mode": "control",
                "overlap_window_ms": 1.0,
                "active_query_tokens": 512,
                "num_cached_tokens": 512,
                "lmcache_retrieved_tokens": 0,
            }
        ]
        common = {
            "blocks": 1,
            "bytes": 32768,
            "copy_valid": True,
        }
        dma = [
            {**common, "activity": "idle"},
            {
                **common,
                "activity": "model_active",
                "control_model_ms": 10.0,
                "treatment_model_ms": 11.0,
                "absolute_slowdown_ms": 1.0,
                "slowdown_percent": 10.0,
                "active_query_tokens": 512,
                "control_active_query_tokens": 512,
                "lmcache_retrieved_tokens": 512,
                "control_prompt_sha256": "same",
                "treatment_prompt_sha256": "same",
            },
        ]
        result = _validate(
            compute_rows=compute,
            dma_rows=dma,
            reusable_blocks=32,
            active_blocks=32,
            expected_k=(1,),
        )
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
