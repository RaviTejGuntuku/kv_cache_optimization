import argparse
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarking.asap_prefetch.contract import (
    CONTRACT_ID, MATCHED_SETTINGS, validate_runtime_settings,
)
from benchmarking.asap_prefetch.workload import SERVERS
from benchmarking.runners.run_asap_prefetch_study import prepare_point, run_transition_sequence


class MatchedHiCacheContractTest(unittest.TestCase):
    def test_only_two_arms(self):
        self.assertEqual(SERVERS, ("hbm_oracle", "instrumented_sglang_hicache"))

    def test_resolved_settings_required_not_just_equal_defaults(self):
        validate_runtime_settings(dict(MATCHED_SETTINGS))
        validate_runtime_settings({"internal_states": [dict(MATCHED_SETTINGS)]})
        for field, value in MATCHED_SETTINGS.items():
            for replacement in (None, "different"):
                with self.subTest(field=field, replacement=replacement):
                    observed = {**MATCHED_SETTINGS, field: replacement}
                    with self.assertRaises(ValueError):
                        validate_runtime_settings(observed)

    @patch.dict(os.environ, {"ASAP_COMPARISON_CONTRACT": CONTRACT_ID})
    @patch("benchmarking.runners.run_asap_prefetch_study.evict_device_cache")
    @patch("benchmarking.runners.run_asap_prefetch_study.post_json")
    @patch("benchmarking.runners.run_asap_prefetch_study.flush_cache")
    def test_seed_inputs_identical_only_device_residency_differs(self, flush, post, evict):
        seeds = []
        for server in SERVERS:
            args = argparse.Namespace(
                base_url="http://example.invalid", timeout=10, server=server,
                sweep="monotonic", batch_size=4, demotion_method="device_evict",
            )
            post.reset_mock()
            prepare_point(args, 16, [0, 1])
            seeds.append([call.args[1]["input_ids"] for call in post.call_args_list])
        self.assertEqual(seeds[0], seeds[1])
        self.assertEqual(flush.call_count, 2)
        self.assertEqual(evict.call_args_list[0].kwargs, {"retain_device": True})
        self.assertEqual(evict.call_args_list[1].kwargs, {})

    def test_launcher_pins_common_backend_and_cache_flags(self):
        script = (Path(__file__).resolve().parents[2] / "scripts" /
                  "execute_asap_prefetch_study_on_allocated_vista.sh").read_text()
        for flag in ("--attention-backend fa3", "--prefill-attention-backend fa3",
                     "--decode-attention-backend flashinfer", "--enable-hierarchical-cache"):
            self.assertEqual(script.count(flag), 1)
        self.assertNotIn("--enable-lmcache", script)
        self.assertNotIn('if [[ "$server" ==', script)

    def test_runpod_uses_expanded_sweep_for_pilot_and_full(self):
        script = (Path(__file__).resolve().parents[2] / "scripts" /
                  "run_asap_prefetch_main_on_runpod.sh").read_text()
        self.assertIn("BATCH_SIZES='1 4 16 32'", script)
        self.assertIn("FOUR_HOUR_PROFILE=0", script)
        self.assertIn('FULL_PROJECTION_KEY="B_1_4_16_32_short_transition"', script)
        self.assertIn('0) FULL_PROJECTION_KEY="B_1_4_16_32_full_transition"', script)
        self.assertIn('SHORT_TRANSITION="$SHORT_TRANSITION"', script)
        self.assertIn('report.get("batch_sizes") != [1, 4, 16, 32]', script)

    @patch.dict(os.environ, {"ASAP_COMPARISON_CONTRACT": CONTRACT_ID})
    @patch("benchmarking.runners.run_asap_prefetch_study.trace_offset", return_value=0)
    @patch("benchmarking.runners.run_asap_prefetch_study.check_runtime_measurement")
    @patch("benchmarking.runners.run_asap_prefetch_study.trace_path")
    @patch("benchmarking.runners.run_asap_prefetch_study.wait_for_layer_zero")
    @patch("benchmarking.runners.run_asap_prefetch_study.evict_device_cache", return_value=0)
    @patch("benchmarking.runners.run_asap_prefetch_study.flush_cache")
    def test_transition_prepares_and_queues_both_arms_identically(self, *mocks):
        runs = []
        for server in SERVERS:
            calls = []

            def post(url, payload, timeout):
                calls.append(payload)
                k = int(payload["rid"][0].split("|k=")[1].split("|")[0])
                tier = "device" if server == "hbm_oracle" else "host"
                return [{"meta_info": {"cached_tokens_details": {tier: k * 16}}}], 10

            args = argparse.Namespace(
                base_url="http://example.invalid", timeout=10, server=server,
                sweep="big_small_big", batch_size=1, demotion_method="device_evict",
            )
            with patch("benchmarking.runners.run_asap_prefetch_study.post_json", post):
                rows = run_transition_sequence(args, [64, 16, 64], [0])
            self.assertEqual([r["has_lookahead_predecessor"] for r in rows], [False, True, True])
            self.assertTrue(all("phase=seed" in p["rid"][0] for p in calls[:3]))
            self.assertTrue(all("phase=reuse" in p["rid"][0] for p in calls[3:]))
            runs.append([p["input_ids"] for p in calls])
        self.assertEqual(runs[0], runs[1])


if __name__ == "__main__":
    unittest.main()
