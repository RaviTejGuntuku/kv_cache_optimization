from __future__ import annotations

import unittest

from benchmarking.analysis_scripts.analyze_headroom_2 import (
    _bandwidth_knees,
    _compute_window_summary,
    _dma_summary,
)


class HeadroomTwoAnalysisTest(unittest.TestCase):
    def test_compute_window_summary(self) -> None:
        rows = [
            {
                "total_reusable_blocks": 10,
                "overlap_window_ms": value,
                "overlap_us_per_reusable_block": value * 100.0,
                "required_blocks_per_second": 10_000.0 / value,
            }
            for value in (1.0, 2.0, 3.0)
        ]
        summary = _compute_window_summary(rows)
        self.assertEqual(summary["samples"], 3)
        self.assertEqual(summary["workload_blocks"], 10)
        self.assertEqual(summary["compute_window_ms_mean"], 2.0)
        self.assertEqual(summary["compute_window_us_per_block_median"], 200.0)
        self.assertNotIn("effective_layer_compute_blocks_per_second_mean", summary)

    def test_summary_and_bandwidth_knee(self) -> None:
        rows = []
        for direction in ("h2d", "d2h"):
            for activity in ("idle", "model_active"):
                for blocks, bandwidth in ((1, 1.0), (2, 9.0), (4, 10.0)):
                    row = {
                        "direction": direction,
                        "activity": activity,
                        "blocks": blocks,
                        "bytes": blocks * 32768,
                        "copy_ms": 1.0,
                        "effective_gib_per_s": bandwidth,
                        "blocks_per_second": float(blocks),
                    }
                    if activity == "model_active":
                        row.update(
                            {
                                "control_model_ms": 10.0,
                                "treatment_model_ms": 11.0,
                                "overlap_window_ms": 11.0,
                                "copy_from_window_start_ms": 0.5,
                                "absolute_slowdown_ms": 1.0,
                                "slowdown_percent": 10.0,
                                "deadline_met": True,
                            }
                        )
                    rows.append(row)
        summary = _dma_summary(rows)
        self.assertEqual(len(summary), 12)
        self.assertEqual(_bandwidth_knees(summary), {"h2d": 2, "d2h": 2})
        active = next(row for row in summary if row["activity"] == "model_active")
        self.assertEqual(active["overlap_window_ms_median"], 11.0)
        self.assertEqual(active["copy_from_window_start_ms_median"], 0.5)


if __name__ == "__main__":
    unittest.main()
