import json
import tempfile
import unittest
from pathlib import Path

from benchmarking.asap_prefetch.contract import CONTRACT_ID, MATCHED_SETTINGS
from benchmarking.asap_prefetch.workload import SERVERS
from benchmarking.setup.validate_asap_prefetch_results import validate


class PairedMeasurementsTest(unittest.TestCase):
    def fixture(self, root, *, oracle_ms=8, missing=False, wrong_kernel=False, missing_finalization=False):
        for server in SERVERS:
            directory = root / f"{server}__b1" / "monotonic"
            directory.mkdir(parents=True)
            (directory / "server_info.json").write_text(json.dumps(MATCHED_SETTINGS))
            (directory / "run_manifest.json").write_text(json.dumps({
                "comparison_contract": CONTRACT_ID, "server": server, "B": 1,
                "sweep": "monotonic", "K_values": [16], "repetitions": 5,
                "status": "complete"}))
            clients, events = [], []
            for rep in range(4 if missing and server == "hbm_oracle" else 5):
                base = rep * 100_000_000
                common = {"server": server, "sweep": "monotonic", "B": 1, "K": 16,
                          "F": 16, "repetition": rep, "phase": "reuse", "lane": 0}
                rid = f"asap|server={server}|sweep=monotonic|b=1|k=16|f=16|rep={rep}|phase=reuse|lane=0"
                common["request_ids"] = [rid]
                clients.append({**common, "retained": True, "logical_tokens": 512,
                                "K_cache_hit_tokens": 256, "F_computed_tokens": 256,
                                "response_sha256": "same", "has_lookahead_predecessor": True,
                                "no_intra_batch_sharing": True, "reusable_prefix_sha256": ["unique"],
                                "cache_sources": [{"device_tokens": 256 if server == "hbm_oracle" else 0,
                                                   "host_tokens": 0 if server == "hbm_oracle" else 256}]})
                end = base + int((oracle_ms if server == "hbm_oracle" else 10) * 1e6)
                def event(name, timestamp, **fields):
                    events.append({**common, "event": name, "timestamp_ns": base + timestamp,
                                   "clock": "cuda", **fields})
                event("prefill_admitted", 0, clock="cpu_monotonic", timing_scope="scheduler_admission")
                event("prefill_completed", end - base, clock="cpu_monotonic",
                      timing_scope="host_observed_cuda_completion", batch_size=1,
                      extend_num_tokens=256, num_layers=1,
                      attention_backend_class="sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend",
                      attention_backend_version=2 if wrong_kernel else 3)
                event("prefill_forward", 0, end_timestamp_ns=end, duration_ms=(end-base)/1e6,
                      timing_scope="embedding_through_logits")
                event("layer_compute", 2_000_000, end_timestamp_ns=base+7_000_000,
                      duration_ms=5, layer=0)
                if server != "hbm_oracle":
                    event("controller_submit", 0, clock="cpu_monotonic")
                    event("h2d_transfer", 0, end_timestamp_ns=base+1_000_000,
                          duration_ms=1, layer=0, transfer_id=1, bytes=100)
                    event("kv_arrival_stall", 2_000_000, end_timestamp_ns=base+2_000_000,
                          duration_ms=0, layer=0, transfer_id=1, required_bytes=100)
                    for timestamp, state, delta in [(0, "RESERVED", 100), (1, "RESERVED", -100),
                            (1, "IN_FLIGHT_H2D", 100), (1_000_000, "IN_FLIGHT_H2D", -100),
                            (1_000_000, "READY_NOT_CONSUMED", 100), (2_000_000, "READY_NOT_CONSUMED", -100)]:
                        event("read_buffer_delta", timestamp, state=state, delta_bytes=delta)
            if not missing_finalization:
                events.append({"event": "trace_finalized", "pending_cuda_events": 0})
            for name, rows in [("client_measurements", clients), ("server_events", events)]:
                (directory / f"{name}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))

    def test_contract_and_mutations(self):
        for options, expected_failure in [({}, None), ({"oracle_ms": 20}, "oracle_performance_bound"),
                                          ({"missing": True}, "complete_declared_matrix"),
                                          ({"wrong_kernel": True}, "same_clock_prefill_latency"),
                                          ({"missing_finalization": True}, "trace_finalized_before_shutdown")]:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.fixture(root, **options)
                report = validate(root, max_full_seconds=10000, observed_wall_seconds=1,
                                  enforce_full_projection=False)
                if expected_failure:
                    self.assertIn(expected_failure, {f["invariant"] for f in report["failures"]})
                    self.assertFalse(report["valid"])
                else:
                    self.assertTrue(report["valid"], report["failures"])
