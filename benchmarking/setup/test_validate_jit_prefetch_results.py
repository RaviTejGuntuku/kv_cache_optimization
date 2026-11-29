from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarking.setup.validate_jit_prefetch_results import JIT_SERVERS, validate


class ValidateJITPrefetchResultsTest(unittest.TestCase):
    def _write_fixture(self, root: Path) -> None:
        calibration = root / "calibration"
        calibration.mkdir()
        (calibration / "jit_profile.json").write_text("{}\n")
        (calibration / "runtime_config.json").write_text("{}\n")
        for server in JIT_SERVERS:
            run = root / "evaluation" / "raw" / f"{server}__b1"
            point = run / "monotonic"
            point.mkdir(parents=True)
            server_info = {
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
                "max_running_requests": 1,
            }
            (point / "server_info.json").write_text(json.dumps(server_info))
            request_id = (
                f"asap|server={server}|sweep=monotonic|b=1|k=16|f=16|"
                "rep=0|lane=0|phase=reuse|ordinal=0"
            )
            client = {
                "server": server,
                "sweep": "monotonic",
                "B": 1,
                "K": 16,
                "F": 16,
                "repetition": 0,
                "retained": True,
                "request_ids": [request_id],
                "response_sha256": "same",
                "cache_sources": [
                    {
                        "device_tokens": 256 if server == "hbm_oracle" else 0,
                        "host_tokens": 0 if server == "hbm_oracle" else 256,
                    }
                ],
            }
            (point / "client_measurements.jsonl").write_text(json.dumps(client) + "\n")
            common = {
                "server": server,
                "sweep": "monotonic",
                "B": 1,
                "K": 16,
                "F": 16,
                "repetition": 0,
                "phase": "reuse",
                "request_ids": [request_id],
            }
            computed = 512 if server == "jit_sglang_hicache" else 256
            events = [
                {
                    **common,
                    "phase": "seed",
                    "request_ids": [request_id.replace("phase=reuse", "phase=seed")],
                    "event": "prefill_workload",
                    "timestamp_ns": 0,
                    "logical_tokens_per_request": [512],
                    "computed_tokens_per_request": [512],
                    "reused_tokens_per_request": [0],
                },
                {**common, "event": "layer_compute", "layer": 0, "timestamp_ns": 2, "end_timestamp_ns": 3},
                {**common, "event": "prefill_admitted", "timestamp_ns": 1},
                {
                    **common,
                    "event": "prefill_workload",
                    "timestamp_ns": 1,
                    "logical_tokens_per_request": [512],
                    "computed_tokens_per_request": [computed],
                    "reused_tokens_per_request": [512 - computed],
                },
                {**common, "event": "prefill_forward", "timestamp_ns": 2, "end_timestamp_ns": 3},
            ]
            if server == "instrumented_sglang_hicache":
                events.extend(
                    [
                        {**common, "event": "h2d_transfer", "timestamp_ns": 1, "end_timestamp_ns": 2},
                        {**common, "event": "kv_arrival_stall", "timestamp_ns": 2},
                        {**common, "event": "controller_submit", "timestamp_ns": 1},
                        {**common, "event": "read_buffer_delta", "timestamp_ns": 1, "state": "RESERVED", "delta_bytes": 100},
                        {**common, "event": "read_buffer_delta", "timestamp_ns": 2, "state": "RESERVED", "delta_bytes": -100},
                    ]
                )
            elif server == "jit_sglang_hicache":
                events.extend(
                    [
                        {**common, "event": "jit_prefetch_dispatch", "timestamp_ns": 1},
                        {**common, "event": "jit_need_observation", "timestamp_ns": 2},
                        {
                            **common,
                            "event": "jit_prefetch_complete",
                            "timestamp_ns": 2,
                            "requested_tokens": 16,
                            "published_tokens": 0,
                            "orphaned": True,
                        },
                        {
                            "event": "jit_eviction_decision",
                            "timestamp_ns": 1,
                            "active_candidates_skipped": 1,
                            "active_candidates_evicted": 0,
                        },
                    ]
                )
            (run / "server_events.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in events)
            )

    def test_complete_fixture_passes_and_uses_actual_jit_recomputation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            report = validate(root, mode="pilot", observed_wall_seconds=60)
            self.assertTrue(report["valid"], report["failures"])
            jit_key = next(
                key
                for key in report["actual_work_by_trial"]
                if key.startswith("jit_sglang_hicache|")
            )
            self.assertEqual(
                report["actual_work_by_trial"][jit_key]["computed_tokens"], 512
            )

    def test_active_node_eviction_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            trace = (
                root
                / "evaluation"
                / "raw"
                / "jit_sglang_hicache__b1"
                / "server_events.jsonl"
            )
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
            next(
                row for row in rows if row["event"] == "jit_eviction_decision"
            )["active_candidates_evicted"] = 1
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
            report = validate(root, mode="pilot", observed_wall_seconds=60)
            self.assertTrue(
                any(
                    failure["invariant"] == "no_active_nodes_evicted"
                    for failure in report["failures"]
                )
            )

    def test_partial_jit_preload_is_valid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            client_path = (
                root
                / "evaluation"
                / "raw"
                / "jit_sglang_hicache__b1"
                / "monotonic"
                / "client_measurements.jsonl"
            )
            client = json.loads(client_path.read_text())
            client["cache_sources"] = [
                {"device_tokens": 128, "host_tokens": 0}
            ]
            client_path.write_text(json.dumps(client) + "\n")

            report = validate(root, mode="pilot", observed_wall_seconds=60)

            self.assertTrue(report["valid"], report["failures"])


if __name__ == "__main__":
    unittest.main()
