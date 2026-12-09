from __future__ import annotations

import unittest

from benchmarking.asap_prefetch.workload import (
    big_small_big_k_values,
    build_point,
    build_study_plan,
    fresh_blocks,
    fresh_tokens,
    monotonic_k_values,
    validate_point,
)


class WorkloadTest(unittest.TestCase):
    def test_monotonic_ladder_uses_powers_of_two_and_aligned_terminal(self) -> None:
        self.assertEqual(
            monotonic_k_values(700), [16, 32, 64, 128, 256, 512, 688]
        )

    def test_fresh_blocks_are_derived_from_k(self) -> None:
        self.assertEqual(
            [fresh_blocks(value) for value in (16, 32, 64, 128, 256, 512, 1024)],
            [16, 32, 64, 128, 256, 512, 1024],
        )
        self.assertEqual(fresh_tokens(256), 4096)

    def test_big_small_big_preserves_order_and_repeats_large_points(self) -> None:
        self.assertEqual(big_small_big_k_values(100, pilot=True), [96, 16, 96])
        self.assertEqual(
            big_small_big_k_values(700),
            [688, 16, 688, 64, 688, 256, 688],
        )

    def test_point_has_no_intra_batch_sharing_and_distance_b(self) -> None:
        point = build_point(
            sweep="monotonic", batch_size=4, reusable_blocks=32, repetition=0
        )
        validate_point(point)
        for seed, reuse in zip(point.requests[:4], point.requests[4:]):
            self.assertEqual(reuse.request_ordinal - seed.request_ordinal, 4)
            self.assertEqual(seed.reusable_object_id, reuse.reusable_object_id)

    def test_plan_uses_compact_request_descriptors(self) -> None:
        plan = build_study_plan(
            sweeps=["monotonic"], batch_sizes=[1, 4], maximum_k=32, repetitions=2
        )
        self.assertEqual(plan["schema_version"], "asap_prefetch_workload.v3")
        self.assertEqual(len(plan["points"]), 2 * 2 * 2)


if __name__ == "__main__":
    unittest.main()
