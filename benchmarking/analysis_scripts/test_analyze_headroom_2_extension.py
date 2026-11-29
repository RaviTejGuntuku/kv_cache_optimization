from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarking.analysis_scripts.analyze_headroom_2_extension import (
    _long_summary,
    _plot_feasibility,
    _plot_time,
    _policy_rows,
    _prefetch_limits,
    _wilson_interval,
)


class HeadroomTwoExtensionAnalysisTest(unittest.TestCase):
    def test_wilson_interval_for_all_successes_is_not_zero_width(self) -> None:
        low, high = _wilson_interval(30, 30)
        self.assertAlmostEqual(high, 1.0)
        self.assertGreater(low, 0.88)
        self.assertLess(low, 0.89)

    def test_summaries_and_policy_limits(self) -> None:
        compute = [
            {"regime": regime, "k_blocks": k, "overlap_window_ms": float(k + 1)}
            for regime in ("fresh", "reused")
            for k in (1, 2)
        ]
        h2d = []
        for k in (1, 2):
            h2d.append(
                {
                    "activity": "idle",
                    "regime": "idle",
                    "k_blocks": k,
                    "copy_ms": float(k),
                }
            )
            for regime in ("fresh", "reused"):
                h2d.append(
                    {
                        "activity": "model_active",
                        "regime": regime,
                        "k_blocks": k,
                        "bytes": k * 32768,
                        "deadline_met": k == 1,
                        "control_compute_window_ms": 2.0,
                        "h2d_completion_from_window_start_ms": float(k),
                        "prefetch_slack_ms": 2.0 - k,
                        "exposed_dma_stall_ms": max(0.0, k - 2.0),
                        "hidden_time_fraction": min(1.0, 2.0 / k),
                        "compute_inflation_percent": 1.0,
                    }
                )
        summary = _long_summary(compute, h2d)
        self.assertEqual(len(summary), 10)
        policy = _policy_rows(h2d)
        self.assertEqual(len(policy), 4)
        self.assertIn("deadline_success_ci95_low", policy[0])
        self.assertIn("deadline_success_ci95_high", policy[0])
        self.assertEqual(
            _prefetch_limits(policy),
            {
                "fresh": {"typical_k": 1, "conservative_k": 1},
                "reused": {"typical_k": 1, "conservative_k": 1},
            },
        )
        with TemporaryDirectory() as directory:
            time_plot = Path(directory) / "time.png"
            feasibility_plot = Path(directory) / "feasibility.png"
            limits = _prefetch_limits(policy)
            _plot_time(summary, time_plot)
            _plot_feasibility(policy, limits, feasibility_plot)
            self.assertGreater(time_plot.stat().st_size, 1_000)
            self.assertGreater(feasibility_plot.stat().st_size, 1_000)


if __name__ == "__main__":
    unittest.main()
