from __future__ import annotations

import unittest

from benchmarking.analysis_scripts.analyze_jit_prefetch_study import (
    paired_gaps,
    summarize_trials,
)


class AnalyzeJITPrefetchStudyTest(unittest.TestCase):
    def test_summary_and_paired_gaps_use_backend_fresh_work(self) -> None:
        rows = []
        values = {
            "hbm_oracle": (10.0, 256),
            "instrumented_sglang_hicache": (20.0, 256),
            "jit_sglang_hicache": (15.0, 512),
        }
        for server, (latency, computed) in values.items():
            rows.append(
                {
                    "server": server,
                    "sweep": "monotonic",
                    "B": 1,
                    "K": 16,
                    "sequence_position": None,
                    "repetition": 0,
                    "prefill_ms": latency,
                    "computed_tokens": computed,
                    "reused_tokens": 512 - computed,
                    "logical_tokens": 512,
                    "reusable_tokens": 256,
                    "preloaded_fraction": (512 - computed) / 256,
                    "fully_preloaded_requests": int(computed == 256),
                    "fresh_tokens_per_s": computed / (latency / 1000),
                    "logical_tokens_per_s": 512 / (latency / 1000),
                }
            )

        summary = summarize_trials(rows)
        jit = next(row for row in summary if row["server"] == "jit_sglang_hicache")
        self.assertEqual(jit["computed_tokens_p50"], 512)
        gaps = paired_gaps(rows)
        self.assertAlmostEqual(gaps[0]["jit_latency_improvement_ms"], 5.0)
        self.assertAlmostEqual(gaps[0]["jit_oracle_gap_ms"], 5.0)


if __name__ == "__main__":
    unittest.main()
