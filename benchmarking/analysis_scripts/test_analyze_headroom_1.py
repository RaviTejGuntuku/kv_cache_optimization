from __future__ import annotations

import unittest

from benchmarking.analysis_scripts.analyze_headroom_1 import (
    _oracle_noise_checks,
    _summary_rows,
    _validate_identical_transcripts,
    _validate_reuse_coverage,
    _validate_structural_equivalence,
)


def _cohort(condition: str, prefill: float) -> dict:
    return {
        "condition": condition,
        "batch_size": 4,
        "turn": 2,
        "repetition": 1,
        "reusable_blocks_per_conversation": 8,
        "end_to_end_prefill_makespan_ms": prefill,
        "engine_prefill_makespan_ms": prefill - 5.0,
        "whole_batch_decode_ms": 300.0,
        "output_tokens": 100,
    }


class HeadroomOneAnalysisTest(unittest.TestCase):
    def test_transcript_mismatch_is_diagnostic(self) -> None:
        base = {
            "measured": True,
            "batch_size": 4,
            "turn": 2,
            "repetition": 1,
            "conversation_id": "conversation_00",
            "prompt_token_sha256": "prompt",
            "output_token_sha256": "output",
        }
        self.assertTrue(
            _validate_identical_transcripts(
                [{**base, "condition": "lmcache"}, {**base, "condition": "hbm_oracle"}]
            )["passed"]
        )
        mismatch = _validate_identical_transcripts(
                [
                    {**base, "condition": "lmcache"},
                    {**base, "condition": "hbm_oracle", "output_token_sha256": "different"},
                ]
        )
        self.assertFalse(mismatch["passed"])
        self.assertFalse(mismatch["required"])

    def test_structural_equivalence_allows_different_output_tokens(self) -> None:
        base = {
            "measured": True,
            "batch_size": 1,
            "turn": 2,
            "repetition": 1,
            "conversation_id": "conversation_00",
            "first_kv_block": list(range(16)),
            "prompt_tokens": 96,
            "output_tokens": 96,
            "new_input_tokens": 32,
            "reusable_tokens": 64,
            "reusable_blocks": 4,
        }
        rows = [
            {**base, "condition": "lmcache", "output_token_sha256": "left"},
            {**base, "condition": "hbm_oracle", "output_token_sha256": "right"},
        ]
        self.assertTrue(_validate_structural_equivalence(rows)["passed"])

    def test_reuse_coverage_requires_complete_history(self) -> None:
        base = {
            "measured": True,
            "batch_size": 1,
            "turn": 2,
            "repetition": 1,
            "conversation_id": "conversation_00",
            "reusable_tokens": 64,
            "num_cached_tokens": 48,
            "dram_hit_tokens": 0,
            "hbm_hit_tokens": 0,
        }
        complete = [
            {
                **base,
                "condition": "lmcache",
                "lmcache_headroom_timing_records": [
                    {"oracle_hbm_materialized_tokens": 48}
                ],
            },
            {**base, "condition": "hbm_oracle", "hbm_hit_tokens": 48},
        ]
        incomplete = [
            {
                **complete[0],
                "lmcache_headroom_timing_records": [
                    {"oracle_hbm_materialized_tokens": 32}
                ],
            },
            complete[1],
        ]
        self.assertTrue(_validate_reuse_coverage(complete)["passed"])
        self.assertFalse(_validate_reuse_coverage(incomplete)["passed"])

    def test_headroom_and_prefill_share(self) -> None:
        pair = (_cohort("lmcache", 100.0), _cohort("hbm_oracle", 60.0))
        requests = [
            {
                "measured": True,
                "condition": condition,
                "batch_size": 4,
                "turn": 2,
                "batch_release_ts": 10.0,
                "headroom_scheduler_first_token_ts": first_token,
                "headroom_scheduler_last_token_ts": last_token,
            }
            for condition, first_token, last_token in (
                ("lmcache", 10.1, 10.5),
                ("lmcache", 10.2, 10.7),
                ("hbm_oracle", 10.05, 10.4),
                ("hbm_oracle", 10.07, 10.5),
            )
        ]
        row = _summary_rows([pair], requests)[0]
        self.assertAlmostEqual(row["prefill_share"], 0.25)
        self.assertAlmostEqual(row["oracle_headroom_ms_median"], 40.0)
        self.assertAlmostEqual(row["oracle_headroom_percent"], 40.0)
        self.assertAlmostEqual(row["lmcache_per_request_prefill_ms_mean"], 150.0)
        self.assertAlmostEqual(row["hbm_oracle_per_request_prefill_ms_mean"], 60.0)
        self.assertAlmostEqual(row["lmcache_per_request_decode_ms_mean"], 450.0)
        self.assertAlmostEqual(row["hbm_oracle_per_request_decode_ms_mean"], 390.0)
        self.assertAlmostEqual(row["lmcache_request_fulfillment_ms_mean"], 600.0)
        self.assertAlmostEqual(row["hbm_oracle_request_fulfillment_ms_mean"], 450.0)
        self.assertAlmostEqual(row["oracle_request_time_savings_ms"], 150.0)
        self.assertAlmostEqual(row["oracle_request_time_savings_percent"], 25.0)
        self.assertAlmostEqual(row["lmcache_output_throughput_toks_per_s_median"], 1000.0)
        self.assertAlmostEqual(
            row["hbm_oracle_output_throughput_toks_per_s_median"], 4000.0 / 360.0 * 100.0
        )
        self.assertAlmostEqual(row["oracle_output_throughput_gain_percent"], 100.0 / 9.0)
        self.assertTrue(_oracle_noise_checks([pair])[0]["passed"])

    def test_oracle_must_win_every_reuse_pair(self) -> None:
        winning_pair = (_cohort("lmcache", 100.0), _cohort("hbm_oracle", 60.0))
        inverted_pair = (
            {**_cohort("lmcache", 100.0), "repetition": 2},
            {**_cohort("hbm_oracle", 110.0), "repetition": 2},
        )
        check = _oracle_noise_checks([winning_pair, inverted_pair])[0]
        self.assertEqual(check["name"], "oracle_strictly_outperforms_lmcache")
        self.assertFalse(check["passed"])
        self.assertEqual(check["tolerance_ms"], 0.0)

    def test_turn_one_also_requires_oracle_dominance(self) -> None:
        lmcache = {**_cohort("lmcache", 100.0), "turn": 1}
        slower_oracle = {**_cohort("hbm_oracle", 102.0), "turn": 1}
        faster_oracle = {**_cohort("hbm_oracle", 98.0), "turn": 1}
        failed = _oracle_noise_checks([(lmcache, slower_oracle)])[0]
        passed = _oracle_noise_checks([(lmcache, faster_oracle)])[0]
        self.assertEqual(failed["name"], "oracle_strictly_outperforms_lmcache")
        self.assertFalse(failed["passed"])
        self.assertTrue(passed["passed"])


if __name__ == "__main__":
    unittest.main()
