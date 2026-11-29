import argparse
import json
import math
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from benchmarking.runners.run_asap_prefetch_study import (
    MAX_NEW_TOKENS,
    PAGE_SIZE,
    fabricate_tokens,
    evict_device_cache,
    four_hour_k_values,
    host_limited_maximum_k,
    host_seed_token_budget,
    maximum_k_for_prompt_budget,
    measure_group,
    pack_measurement_groups,
    point_payload,
    prepare_point,
    response_digest,
    response_semantics,
    wait_for_layer_zero,
    validate_cache_source,
)


class AsapPrefetchRunnerTest(unittest.TestCase):
    @patch("benchmarking.runners.run_asap_prefetch_study.post_json")
    def test_measure_group_submits_all_fcfs_cohorts_together(self, post_json):
        post_json.return_value = (
            [
                {
                    "text": "x",
                    "output_ids": [1],
                    "meta_info": {
                        "e2e_latency": 0.01 + lane / 1000,
                        "cached_tokens_details": {"host": 256},
                    },
                }
                for lane in range(4)
            ],
            20.0,
        )
        args = argparse.Namespace(
            base_url="http://example.invalid",
            timeout=10,
            server="jit_sglang_hicache",
            sweep="monotonic",
            batch_size=2,
            demotion_method="device_evict",
        )

        rows = measure_group(args, 16, [0, 1], pressure_tokens=512)

        payload = post_json.call_args.args[1]
        self.assertEqual(len(payload["rid"]), 4)
        self.assertEqual(len(rows), 2)
        self.assertFalse(rows[0]["has_lookahead_predecessor"])
        self.assertTrue(rows[1]["has_lookahead_predecessor"])

    def test_four_hour_profile_preserves_log_spaced_pressure_anchors(self):
        self.assertEqual(four_hour_k_values(512), [16, 64, 256, 512])
        self.assertEqual(four_hour_k_values(128), [16, 64, 128])

    @patch("benchmarking.runners.run_asap_prefetch_study.time.sleep")
    @patch("benchmarking.runners.run_asap_prefetch_study.urllib.request.urlopen")
    def test_device_eviction_waits_for_scheduler_idle(self, urlopen, sleep):
        class Response:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps(self.payload).encode()

        urlopen.side_effect = [
            Response(
                {
                    "success": False,
                    "message": "Device KV eviction requires an idle scheduler.",
                }
            ),
            Response({"success": True, "num_tokens_evicted": 4096}),
        ]

        self.assertEqual(evict_device_cache("http://example.invalid", 10), 4096)
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(0.05)

    @patch("benchmarking.runners.run_asap_prefetch_study.time.sleep")
    @patch("benchmarking.runners.run_asap_prefetch_study.urllib.request.urlopen")
    def test_trace_finalization_waits_for_idle_without_evicting(self, urlopen, sleep):
        response = urlopen.return_value.__enter__.return_value
        response.read.side_effect = [
            json.dumps({"success": False, "message": "Device KV eviction requires an idle scheduler."}).encode(),
            json.dumps({"success": True, "num_tokens_evicted": 0}).encode(),
        ]
        self.assertEqual(evict_device_cache("http://example.invalid", 120,
                         retain_device=True, finalize_trace=True), 0)
        self.assertEqual(urlopen.call_count, 2)
        for call in urlopen.call_args_list:
            self.assertEqual(call.args[0].full_url,
                             "http://example.invalid/asap_evict_device_cache?retain_device=true&finalize_trace=true")
        sleep.assert_called_once_with(0.05)

    @patch("benchmarking.runners.run_asap_prefetch_study.time.monotonic", side_effect=[0, 121])
    @patch("benchmarking.runners.run_asap_prefetch_study.urllib.request.urlopen")
    def test_trace_finalization_times_out_when_scheduler_stays_busy(self, urlopen, clock):
        urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"success": False, "message": "Device KV eviction requires an idle scheduler."}).encode()
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            evict_device_cache("http://example.invalid", 120, retain_device=True, finalize_trace=True)

    @patch("benchmarking.runners.run_asap_prefetch_study.urllib.request.urlopen")
    def test_trace_finalization_does_not_retry_other_errors(self, urlopen):
        urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"success": False, "message": "trace failure"}).encode()
        with self.assertRaisesRegex(RuntimeError, "trace failure"):
            evict_device_cache("http://example.invalid", 120, retain_device=True, finalize_trace=True)
        self.assertEqual(urlopen.call_count, 1)

    def test_host_seed_budget_reserves_capacity_for_demotion_pressure(self):
        server_info = {
            "max_total_num_tokens": 1_002_912,
            "internal_states": [{"memory_usage": {"kvcache": 53.56}}],
        }
        budget = host_seed_token_budget(
            server_info,
            host_cache_gb=80,
            demotion_tokens=math.ceil(1.10 * 1_002_912),
        )
        self.assertGreater(budget, 200_000)
        self.assertLess(budget, 300_000)

    def test_measurement_groups_do_not_exceed_preparation_cohort(self):
        groups = [[-1], [0, 1], [2, 3]]
        self.assertEqual(
            pack_measurement_groups(groups, 2),
            [[[-1]], [[0, 1]], [[2, 3]]],
        )

    def test_transition_and_monotonic_use_same_host_limited_terminal_k(self):
        budget = 245_000
        monotonic = host_limited_maximum_k(
            budget,
            sweep="monotonic",
            preparation_cohort_size=2,
            batch_size=4,
        )
        transition = host_limited_maximum_k(
            budget,
            sweep="big_small_big",
            preparation_cohort_size=2,
            batch_size=4,
        )
        self.assertEqual(monotonic, transition)

    def test_terminal_k_reserves_generated_token(self):
        max_context = 32768
        terminal_k = maximum_k_for_prompt_budget(max_context)
        self.assertEqual(terminal_k, 1008)
        payload = point_payload(
            server="hbm_oracle",
            sweep="monotonic",
            batch_size=1,
            k=terminal_k,
            repetition=0,
            phase="reuse",
        )
        self.assertLessEqual(
            len(payload["input_ids"][0]) + MAX_NEW_TOKENS, max_context
        )

    def test_large_batch_prefill_cap_preserves_power_of_two_ladder(self):
        cap = 131_072
        self.assertEqual(
            maximum_k_for_prompt_budget(cap // 16 + MAX_NEW_TOKENS), 256
        )
        self.assertEqual(
            maximum_k_for_prompt_budget(cap // 32 + MAX_NEW_TOKENS), 128
        )

    def test_seed_and_reuse_share_exact_k_block_prefix(self):
        common = dict(
            server="hbm_oracle",
            sweep="monotonic",
            batch_size=2,
            k=32,
            repetition=0,
        )
        seed = point_payload(**common, phase="seed")
        reuse = point_payload(**common, phase="reuse")
        for seed_tokens, reuse_tokens in zip(seed["input_ids"], reuse["input_ids"]):
            self.assertEqual(seed_tokens[: 32 * PAGE_SIZE], reuse_tokens[: 32 * PAGE_SIZE])
            self.assertNotEqual(seed_tokens[32 * PAGE_SIZE :], reuse_tokens[32 * PAGE_SIZE :])
            self.assertNotEqual(
                seed_tokens[32 * PAGE_SIZE], reuse_tokens[32 * PAGE_SIZE]
            )

    def test_lanes_are_disjoint(self):
        payload = point_payload(
            server="instrumented_sglang_hicache",
            sweep="monotonic",
            batch_size=4,
            k=16,
            repetition=1,
            phase="seed",
        )
        self.assertEqual(len({tuple(row) for row in payload["input_ids"]}), 4)

    def test_token_fabrication_is_deterministic(self):
        self.assertEqual(fabricate_tokens("x", 50), fabricate_tokens("x", 50))
        self.assertNotEqual(fabricate_tokens("x", 50), fabricate_tokens("y", 50))

    def test_response_digest_ignores_cache_accounting(self):
        left = {"text": "x", "meta_info": {"cached_tokens_details": {"device": 2}}}
        right = {"text": "x", "meta_info": {"cached_tokens_details": {"host": 2}}}
        self.assertEqual(response_digest(left), response_digest(right))

    def test_response_semantics_retains_mismatch_diagnostics(self):
        response = {
            "text": "x",
            "output_ids": [42],
            "meta_info": {"finish_reason": {"type": "length", "length": 1}},
        }
        self.assertEqual(
            response_semantics(response),
            [
                {
                    "text": "x",
                    "token_ids": [42],
                    "finish_reason": {"type": "length", "length": 1},
                }
            ],
        )

    def test_layer_zero_wait_requires_the_exact_cohort(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace = Path(temp_dir) / "events.jsonl"
            trace.write_text(
                json.dumps(
                    {
                        "event": "layer_compute",
                        "layer": 0,
                        "request_ids": ["wrong"],
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "event": "layer_compute",
                        "layer": 0,
                        "request_ids": ["expected-1", "expected-0"],
                    }
                )
                + "\n"
            )
            wait_for_layer_zero(
                trace,
                ["expected-0", "expected-1"],
                offset=0,
                timeout=0.1,
            )

    def test_cache_source_validation(self):
        response = [
            {"meta_info": {"cached_tokens_details": {"device": 0, "host": 32}}}
        ]
        self.assertEqual(
            validate_cache_source(
                response,
                server="instrumented_sglang_hicache",
                expected_tokens=32,
                batch_size=1,
            )[0]["host_tokens"],
            32,
        )
        with self.assertRaises(RuntimeError):
            validate_cache_source(
                response,
                server="hbm_oracle",
                expected_tokens=32,
                batch_size=1,
            )
        with self.assertRaises(RuntimeError):
            validate_cache_source(
                [{"meta_info": {"cached_tokens_details": {"device": 48}}}],
                server="hbm_oracle",
                expected_tokens=32,
                batch_size=1,
            )

    def test_lmcache_uses_stock_256_token_retrieval_granularity(self):
        below_chunk = [{"meta_info": {"cached_tokens_details": {}}}]
        self.assertEqual(
            validate_cache_source(
                below_chunk,
                server="lmcache",
                expected_tokens=32,
                batch_size=1,
            )[0]["expected_retrievable_tokens"],
            0,
        )
        chunked = [
            {"meta_info": {"cached_tokens_details": {"device": 0, "host": 512}}}
        ]
        self.assertEqual(
            validate_cache_source(
                chunked,
                server="lmcache",
                expected_tokens=544,
                batch_size=1,
            )[0]["expected_retrievable_tokens"],
            512,
        )
        materialized = [
            {"meta_info": {"cached_tokens_details": {"device": 512, "host": 0}}}
        ]
        self.assertEqual(
            validate_cache_source(
                materialized,
                server="lmcache",
                expected_tokens=512,
                batch_size=1,
            )[0]["device_tokens"],
            512,
        )

    def test_jit_accepts_prefetched_device_residency(self):
        response = [
            {"meta_info": {"cached_tokens_details": {"device": 256, "host": 0}}}
        ]
        source = validate_cache_source(
            response,
            server="jit_sglang_hicache",
            expected_tokens=256,
            batch_size=1,
        )[0]
        self.assertEqual(source["device_tokens"], 256)

    def test_jit_accepts_partial_preload_for_recomputation(self):
        response = [
            {"meta_info": {"cached_tokens_details": {"device": 128, "host": 0}}}
        ]
        source = validate_cache_source(
            response,
            server="jit_sglang_hicache",
            expected_tokens=256,
            batch_size=1,
        )[0]
        self.assertEqual(source["device_tokens"], 128)

    def test_jit_rejects_excess_cache_tokens(self):
        response = [
            {"meta_info": {"cached_tokens_details": {"device": 272, "host": 0}}}
        ]
        with self.assertRaises(RuntimeError):
            validate_cache_source(
                response,
                server="jit_sglang_hicache",
                expected_tokens=256,
                batch_size=1,
            )

    @patch("benchmarking.runners.run_asap_prefetch_study.apply_pressure")
    @patch("benchmarking.runners.run_asap_prefetch_study.post_json")
    @patch("benchmarking.runners.run_asap_prefetch_study.flush_cache")
    def test_prepare_point_seeds_all_repetitions_then_pressures_once(
        self, flush_cache, post_json, apply_pressure
    ):
        apply_pressure.return_value = 1234
        args = argparse.Namespace(
            base_url="http://example.invalid",
            timeout=10,
            server="instrumented_sglang_hicache",
            sweep="monotonic",
            batch_size=4,
            demotion_tokens=1000,
            max_context=32768,
            pressure_batch_size=4,
            demotion_method="pressure",
        )
        repetitions = [-2, -1, 0, 1, 2]

        moved = prepare_point(args, 32, repetitions)

        self.assertEqual(moved, 1234)
        flush_cache.assert_called_once()
        self.assertEqual(post_json.call_count, len(repetitions))
        apply_pressure.assert_called_once()

    @patch("benchmarking.runners.run_asap_prefetch_study.evict_device_cache")
    @patch("benchmarking.runners.run_asap_prefetch_study.post_json")
    @patch("benchmarking.runners.run_asap_prefetch_study.flush_cache")
    def test_prepare_point_can_demote_without_pressure_compute(
        self, flush_cache, post_json, evict_device_cache
    ):
        evict_device_cache.return_value = 2048
        args = argparse.Namespace(
            base_url="http://example.invalid",
            timeout=10,
            server="lmcache",
            sweep="monotonic",
            batch_size=4,
            demotion_tokens=0,
            demotion_method="device_evict",
            max_context=32768,
            pressure_batch_size=4,
        )

        moved = prepare_point(args, 32, [0, 1])

        self.assertEqual(moved, 2048)
        flush_cache.assert_called_once()
        self.assertEqual(post_json.call_count, 2)
        evict_device_cache.assert_called_once_with(args.base_url, args.timeout)


if __name__ == "__main__":
    unittest.main()
