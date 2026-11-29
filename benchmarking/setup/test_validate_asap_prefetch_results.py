from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarking.asap_prefetch.workload import SERVERS
from benchmarking.setup.validate_asap_prefetch_results import validate


class ValidateAsapPrefetchResultsTest(unittest.TestCase):
    def write_server_info(self, run: Path, *, batch_size: int) -> None:
        (run / "monotonic").mkdir(exist_ok=True)
        (run / "monotonic" / "server_info.json").write_text(
            json.dumps(
                {
                    "model_path": "Qwen/Qwen2.5-7B-Instruct",
                    "dtype": "bfloat16",
                    "kv_cache_dtype": "auto",
                    "attention_backend": "fa3",
                    "prefill_attention_backend": "fa3",
                    "decode_attention_backend": "flashinfer",
                    "page_size": 16,
                    "schedule_policy": "fcfs",
                    "mem_fraction_static": 0.72,
                    "context_length": 32768,
                    "chunked_prefill_size": 524288,
                    "max_prefill_tokens": 524288,
                    "disable_piecewise_cuda_graph": True,
                    "random_seed": 0,
                    "max_running_requests": batch_size,
                }
            )
        )

    def test_complete_paired_fixture_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for server in SERVERS:
                run = root / f"{server}__b1"
                run.mkdir()
                self.write_server_info(run, batch_size=1)
                common = {
                    "server": server,
                    "sweep": "monotonic",
                    "B": 1,
                    "K": 32,
                    "F": 32,
                    "repetition": 0,
                    "phase": "reuse",
                }
                client = {
                    **common,
                    "retained": True,
                    "client_batch_ms": 10,
                    "has_lookahead_predecessor": True,
                    "response_sha256": "same",
                    "logical_tokens": 1024,
                    "K_cache_hit_tokens": 512,
                    "F_computed_tokens": 512,
                    "reusable_prefix_sha256": ["unique"],
                    "no_intra_batch_sharing": True,
                    "cache_sources": [
                        {
                            "device_tokens": 512 if server == "hbm_oracle" else 0,
                            "host_tokens": 0 if server == "hbm_oracle" else 512,
                        }
                    ],
                }
                events = [
                    {**common, "event": "layer_compute", "layer": 0, "timestamp_ns": 1, "end_timestamp_ns": 2, "duration_ms": 0.001},
                    {**common, "event": "prefill_admitted", "clock": "cpu_monotonic", "timestamp_ns": 1, "timing_scope": "scheduler_admission"},
                    {
                        **common,
                        "event": "prefill_forward",
                        "clock": "cuda",
                        "timestamp_ns": 1,
                        "end_timestamp_ns": 2,
                        "duration_ms": 0.001,
                        "timing_scope": "embedding_through_logits",
                    },
                ]
                if server != "hbm_oracle":
                    events.extend(
                        [
                            {
                                **common,
                                "event": "h2d_transfer",
                                "backend": "lmcache" if server == "lmcache" else "hicache",
                                "layer": 0,
                                "transfer_id": 1,
                                "timestamp_ns": 1,
                                "end_timestamp_ns": 2,
                                "duration_ms": 0.001,
                                "bytes": 100,
                            },
                            {
                                **common,
                                "event": "kv_arrival_stall",
                                "backend": "lmcache" if server == "lmcache" else "hicache",
                                "layer": 0,
                                "transfer_id": 1,
                                "timestamp_ns": 2,
                                "end_timestamp_ns": 2,
                                "duration_ms": 0.0,
                                "required_bytes": 100,
                            },
                            {
                                **common,
                                "event": "controller_submit",
                                "backend": "lmcache" if server == "lmcache" else "hicache",
                            },
                            {
                                **common,
                                "event": "read_buffer_delta",
                                "backend": "lmcache" if server == "lmcache" else "hicache",
                                "delta_bytes": 100,
                            },
                            {
                                **common,
                                "event": "read_buffer_delta",
                                "backend": "lmcache" if server == "lmcache" else "hicache",
                                "delta_bytes": -100,
                            },
                        ]
                    )
                (run / "client_measurements.jsonl").write_text(json.dumps(client) + "\n")
                (run / "server_events.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in events)
                )
            report = validate(
                root, max_full_seconds=14_400, observed_wall_seconds=60
            )
            self.assertTrue(report["valid"], report["failures"])

            hicache_events = (
                root / "instrumented_sglang_hicache__b1" / "server_events.jsonl"
            )
            original_events = hicache_events.read_text()
            rows = [json.loads(line) for line in original_events.splitlines()]
            next(
                row for row in rows if row["event"] == "kv_arrival_stall"
            ).pop("required_bytes")
            hicache_events.write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
            report = validate(root, max_full_seconds=14_400, observed_wall_seconds=60)
            self.assertTrue(
                any(
                    failure["invariant"] == "kv_demand_required_bytes"
                    for failure in report["failures"]
                )
            )

            rows = [
                json.loads(line)
                for line in original_events.splitlines()
                if json.loads(line)["event"] != "prefill_forward"
            ]
            hicache_events.write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
            report = validate(root, max_full_seconds=14_400, observed_wall_seconds=60)
            self.assertTrue(
                any(
                    failure["invariant"] in {
                        "required_events", "exact_prefill_interval"
                    }
                    for failure in report["failures"]
                )
            )

            hicache_events.write_text(original_events)
            server_info = (
                root
                / "instrumented_sglang_hicache__b1"
                / "monotonic"
                / "server_info.json"
            )
            info = json.loads(server_info.read_text())
            info["prefill_attention_backend"] = "different"
            server_info.write_text(json.dumps(info))
            report = validate(root, max_full_seconds=14_400, observed_wall_seconds=60)
            self.assertTrue(
                any(
                    failure["invariant"] == "matched_server_configuration"
                    for failure in report["failures"]
                )
            )

    def test_merged_measurement_cohorts_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for server in SERVERS:
                run = root / f"{server}__b1"
                run.mkdir()
                self.write_server_info(run, batch_size=1)
                clients = []
                for repetition in (0, 1):
                    clients.append(
                        {
                            "server": server,
                            "sweep": "monotonic",
                            "B": 1,
                            "K": 32,
                            "F": 32,
                            "repetition": repetition,
                            "phase": "reuse",
                            "retained": True,
                            "client_batch_ms": 10,
                            "has_lookahead_predecessor": True,
                            "response_sha256": "same",
                            "logical_tokens": 1024,
                            "K_cache_hit_tokens": 512,
                            "F_computed_tokens": 512,
                            "reusable_prefix_sha256": [f"unique-{repetition}"],
                            "no_intra_batch_sharing": True,
                            "cache_sources": [
                                {
                                    "device_tokens": 512
                                    if server == "hbm_oracle"
                                    else 0,
                                    "host_tokens": 0
                                    if server == "hbm_oracle"
                                    else 512,
                                }
                            ],
                        }
                    )
                request_ids = [
                    f"asap|server={server}|sweep=monotonic|b=1|k=32|rep={repetition}"
                    f"|lane=0|phase=reuse|ordinal={repetition}"
                    for repetition in (0, 1)
                ]
                events = [
                    {
                        "server": server,
                        "sweep": "monotonic",
                        "phase": "reuse",
                        "event": "layer_compute",
                        "layer": 0,
                        "request_ids": request_ids,
                    }
                ]
                for repetition in (0, 1):
                    events.append(
                        {
                            "server": server,
                            "sweep": "monotonic",
                            "B": 1,
                            "K": 32,
                            "F": 32,
                            "repetition": repetition,
                            "phase": "reuse",
                            "event": "prefill_admitted",
                            "clock": "cpu_monotonic",
                            "timestamp_ns": 10 + repetition * 2,
                            "timing_scope": "scheduler_admission",
                        }
                    )
                    events.append(
                        {
                            "server": server,
                            "sweep": "monotonic",
                            "B": 1,
                            "K": 32,
                            "F": 32,
                            "repetition": repetition,
                            "phase": "reuse",
                            "event": "prefill_forward",
                            "clock": "cuda",
                            "timestamp_ns": 10 + repetition * 2,
                            "end_timestamp_ns": 11 + repetition * 2,
                            "duration_ms": 0.001,
                            "timing_scope": "embedding_through_logits",
                        }
                    )
                if server != "hbm_oracle":
                    backend = "lmcache" if server == "lmcache" else "hicache"
                    for repetition in (0, 1):
                        common = {
                            "server": server,
                            "sweep": "monotonic",
                            "B": 1,
                            "K": 32,
                            "F": 32,
                            "repetition": repetition,
                            "phase": "reuse",
                            "backend": backend,
                        }
                        events.extend(
                            {
                                **common,
                                "event": name,
                                **(
                                    {
                                        "required_bytes": 100,
                                        "layer": 0,
                                        "transfer_id": repetition,
                                        "timestamp_ns": 11 + repetition * 2,
                                        "end_timestamp_ns": 11 + repetition * 2,
                                        "duration_ms": 0.0,
                                    }
                                    if name == "kv_arrival_stall"
                                    else (
                                        {
                                            "layer": 0,
                                            "transfer_id": repetition,
                                            "timestamp_ns": 10 + repetition * 2,
                                            "end_timestamp_ns": 11 + repetition * 2,
                                            "duration_ms": 0.001,
                                            "bytes": 100,
                                        }
                                        if name == "h2d_transfer"
                                        else {}
                                    )
                                ),
                            }
                            for name in (
                                "h2d_transfer",
                                "kv_arrival_stall",
                                "controller_submit",
                            )
                        )
                        events.extend(
                            [
                                {
                                    **common,
                                    "event": "read_buffer_delta",
                                    "delta_bytes": 100,
                                },
                                {
                                    **common,
                                    "event": "read_buffer_delta",
                                    "delta_bytes": -100,
                                },
                            ]
                        )
                (run / "client_measurements.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in clients)
                )
                (run / "server_events.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in events)
                )

            report = validate(root, max_full_seconds=14_400, observed_wall_seconds=60)
            self.assertFalse(report["valid"])
            self.assertTrue(
                any(
                    failure["invariant"] == "homogeneous_layer0_batch"
                    for failure in report["failures"]
                ),
                report["failures"],
            )

    def test_diagnostic_can_report_projection_without_enforcing_it(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            report = validate(
                Path(temp_dir),
                max_full_seconds=1,
                observed_wall_seconds=60,
                enforce_full_projection=False,
            )
            self.assertFalse(report["valid"])
            self.assertFalse(report["full_projection_enforced"])
            self.assertFalse(
                any(
                    failure["invariant"] == "full_runtime_projection"
                    for failure in report["failures"]
                )
            )
            self.assertTrue(
                any(
                    warning["invariant"] == "full_runtime_projection"
                    for warning in report["warnings"]
                )
            )

    def test_batched_buffer_conservation_uses_unsplit_events(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for server in SERVERS:
                run = root / f"{server}__b4"
                run.mkdir()
                self.write_server_info(run, batch_size=4)
                common = {
                    "server": server,
                    "sweep": "monotonic",
                    "B": 4,
                    "K": 32,
                    "F": 32,
                    "repetition": 0,
                    "phase": "reuse",
                }
                client = {
                    **common,
                    "retained": True,
                    "client_batch_ms": 10,
                    "has_lookahead_predecessor": True,
                    "response_sha256": "same",
                    "logical_tokens": 4096,
                    "K_cache_hit_tokens": 2048,
                    "F_computed_tokens": 2048,
                    "reusable_prefix_sha256": (
                        ["a", "a", "c", "d"]
                        if server == "instrumented_sglang_hicache"
                        else ["a", "b", "c", "d"]
                    ),
                    "no_intra_batch_sharing": server != "instrumented_sglang_hicache",
                    "cache_sources": [
                        {
                            "device_tokens": 512 if server == "hbm_oracle" else 0,
                            "host_tokens": 0 if server == "hbm_oracle" else 512,
                        }
                    ] * 4,
                }
                events = [
                    {**common, "event": "layer_compute", "layer": 0, "timestamp_ns": 1, "end_timestamp_ns": 2, "duration_ms": 0.001},
                    {**common, "event": "prefill_admitted", "clock": "cpu_monotonic", "timestamp_ns": 1, "timing_scope": "scheduler_admission"},
                    {
                        **common,
                        "event": "prefill_forward",
                        "clock": "cuda",
                        "timestamp_ns": 1,
                        "end_timestamp_ns": 2,
                        "duration_ms": 0.001,
                        "timing_scope": "embedding_through_logits",
                    },
                ]
                if server != "hbm_oracle":
                    backend = "lmcache" if server == "lmcache" else "hicache"
                    contexts = [
                        {
                            "server": server,
                            "sweep": "monotonic",
                            "b": 4,
                            "k": 32,
                            "rep": 0,
                            "phase": "reuse",
                            "lane": lane,
                        }
                        for lane in range(4)
                    ]
                    events.extend(
                        [
                            {
                                **common,
                                "event": name,
                                "backend": backend,
                                **(
                                    {
                                        "required_bytes": 400,
                                        "layer": 0,
                                        "transfer_id": 1,
                                        "timestamp_ns": 2,
                                        "end_timestamp_ns": 2,
                                        "duration_ms": 0.0,
                                    }
                                    if name == "kv_arrival_stall"
                                    else (
                                        {
                                            "layer": 0,
                                            "transfer_id": 1,
                                            "timestamp_ns": 1,
                                            "end_timestamp_ns": 2,
                                            "duration_ms": 0.001,
                                            "bytes": 400,
                                        }
                                        if name == "h2d_transfer"
                                        else {}
                                    )
                                ),
                            }
                            for name in (
                                "h2d_transfer", "kv_arrival_stall", "controller_submit"
                            )
                        ]
                    )
                    events.extend(
                        [
                            {
                                "event": "read_buffer_delta",
                                "backend": backend,
                                "contexts": [{**contexts[lane]}],
                                "delta_bytes": 100,
                            }
                            for lane in range(4)
                        ]
                    )
                    events.append(
                        {
                            "event": "read_buffer_delta",
                            "backend": backend,
                            "contexts": contexts,
                            "delta_bytes": -400,
                        }
                    )
                (run / "client_measurements.jsonl").write_text(json.dumps(client) + "\n")
                (run / "server_events.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in events)
                )
            report = validate(root, max_full_seconds=14_400, observed_wall_seconds=60)
            self.assertTrue(report["valid"], report["failures"])
            self.assertEqual(len(report["sharing_diagnostics"]), 1)
            self.assertEqual(report["sharing_diagnostics"][0]["duplicate_prefixes"], 1)


if __name__ == "__main__":
    unittest.main()
