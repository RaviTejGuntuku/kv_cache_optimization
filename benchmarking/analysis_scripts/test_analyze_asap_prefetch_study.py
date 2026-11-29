import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarking.analysis_scripts.analyze_asap_prefetch_study import (
    subtract_intervals,
    trial_rows,
    transition_gap_plot,
)
from benchmarking.asap_prefetch.raw import expand_event_contexts
from benchmarking.asap_prefetch.workload import SERVERS


class AnalyzeAsapPrefetchStudyTest(unittest.TestCase):
    def test_transition_gap_plot_preserves_repeated_k_positions(self):
        rows = [
            {"sweep": "big_small_big", "server": "instrumented_sglang_hicache",
             "B": 1, "K": k, "sequence_position": position,
             "oracle_prefill_latency_gap_pct_median": gap,
             "oracle_prefill_latency_gap_pct_min": gap - 1,
             "oracle_prefill_latency_gap_pct_max": gap + 1}
            for position, k, gap in [(2, 128, 8), (0, 128, 4), (1, 16, 60)]
        ]
        from unittest.mock import patch
        import matplotlib.axes
        original = matplotlib.axes.Axes.plot
        captured = []

        def capture(axis, x, y, *args, **kwargs):
            captured.append((list(x), list(y)))
            return original(axis, x, y, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "gap.png"
            with patch.object(matplotlib.axes.Axes, "plot", capture):
                transition_gap_plot(rows, output)
            self.assertGreater(output.stat().st_size, 0)
        self.assertEqual(captured, [([0, 1, 2], [4, 60, 8])])

    def test_useful_compute_excludes_embedded_kv_waits(self):
        self.assertEqual(
            subtract_intervals([(0, 10)], [(2, 4), (6, 9)]),
            [(0, 2), (4, 6), (9, 10)],
        )

    def test_overlap_is_aggregated_over_useful_compute(self):
        client = {
            "server": "instrumented_sglang_hicache",
            "sweep": "monotonic",
            "B": 1,
            "K": 16,
            "F": 16,
            "repetition": 0,
            "retained": True,
            "client_batch_ms": 12.0,
            "logical_tokens": 512,
            "K_cache_hit_tokens": 256,
            "F_computed_tokens": 256,
        }
        common = {
            "server": client["server"],
            "sweep": client["sweep"],
            "B": 1,
            "K": 16,
            "repetition": 0,
            "phase": "reuse",
            "layer": 0,
        }
        events = [
            {**common, "event": "prefill_completed", "timestamp_ns": 10_000_000,
             "clock": "cpu_monotonic", "timing_scope": "host_observed_cuda_completion"},
            {
                **common,
                "event": "prefill_admitted",
                "timestamp_ns": -2_000_000,
                "clock": "cpu_monotonic",
                "timing_scope": "scheduler_admission",
            },
            {
                **common,
                "event": "prefill_forward",
                "timestamp_ns": 0,
                "end_timestamp_ns": 10_000_000,
                "duration_ms": 10.0,
            },
            {
                **common,
                "event": "h2d_transfer",
                "timestamp_ns": 0,
                "end_timestamp_ns": 10_000_000,
                "duration_ms": 10.0,
                "bytes": 100,
                "transfer_id": 1,
            },
            {
                **common,
                "event": "layer_compute",
                "timestamp_ns": 2_000_000,
                "end_timestamp_ns": 8_000_000,
                "duration_ms": 6.0,
            },
            {
                **common,
                "event": "kv_arrival_stall",
                "timestamp_ns": 8_000_000,
                "end_timestamp_ns": 10_000_000,
                "duration_ms": 2.0,
                "transfer_id": 1,
                "required_bytes": 100,
            },
        ]

        [trial] = trial_rows([client], events)

        self.assertEqual(trial["hidden_fetch_ms"], 6.0)
        self.assertEqual(trial["hidden_fetch_fraction"], 0.6)
        self.assertEqual(trial["deadline_success"], 0.0)
        self.assertEqual(trial["prefill_ms"], 12.0)
        self.assertEqual(trial["model_prefill_ms"], 10.0)
        self.assertAlmostEqual(trial["computed_prefill_tokens_per_s"], 256_000 / 12)
        self.assertEqual(trial["missing_blocks_at_demand_mean"], 16.0)
        self.assertEqual(trial["missing_tokens_at_demand_mean"], 256.0)

        [boundary] = trial_rows(
            [{**client, "has_lookahead_predecessor": False}], events
        )
        self.assertEqual(boundary["deadline_count"], 0)
        self.assertEqual(boundary["cross_request_stall_ms"], 0)
        self.assertEqual(boundary["boundary_layer0_stall_ms"], 2.0)
        self.assertEqual(boundary["stall_ms"], 2.0)

    def test_shared_batch_durations_are_counted_once(self):
        client = {
            "server": "instrumented_sglang_hicache",
            "sweep": "monotonic",
            "B": 4,
            "K": 2,
            "repetition": 0,
            "retained": True,
            "client_batch_ms": 10.0,
            "logical_tokens": 256,
            "K_cache_hit_tokens": 128,
            "F_computed_tokens": 128,
        }
        contexts = [
            {
                "server": client["server"],
                "sweep": client["sweep"],
                "b": client["B"],
                "k": client["K"],
                "rep": client["repetition"],
                "phase": "reuse",
                "lane": lane,
            }
            for lane in range(4)
        ]
        events = expand_event_contexts(
            {
                "event": "prefill_forward",
                "timestamp_ns": 0,
                "end_timestamp_ns": 10_000_000,
                "duration_ms": 10.0,
                "contexts": contexts,
            }
        )
        events.extend(
            expand_event_contexts(
                {"event": "prefill_completed", "timestamp_ns": 10_000_000,
                 "clock": "cpu_monotonic", "timing_scope": "host_observed_cuda_completion",
                 "contexts": contexts}
            )
        )
        events.extend(
            expand_event_contexts(
                {
                    "event": "prefill_admitted",
                    "timestamp_ns": 0,
                    "clock": "cpu_monotonic",
                    "timing_scope": "scheduler_admission",
                    "contexts": contexts,
                }
            )
        )
        for event, duration_ms in (("h2d_transfer", 2.0), ("kv_arrival_stall", 0.5)):
            extra = (
                {"required_bytes": 400}
                if event == "kv_arrival_stall"
                else {}
            )
            events.extend(
                expand_event_contexts(
                    {
                        "event": event,
                        "layer": 0,
                        "transfer_id": 1,
                        "timestamp_ns": 0 if event == "h2d_transfer" else 1_500_000,
                        "end_timestamp_ns": 2_000_000,
                        "duration_ms": duration_ms,
                        "bytes": 400,
                        "contexts": contexts,
                        **extra,
                    }
                )
            )

        [trial] = trial_rows([client], events)

        self.assertEqual(trial["fetch_ms"], 2.0)
        self.assertEqual(trial["stall_ms"], 0.5)
        self.assertEqual(trial["cross_request_stall_ms"], 0.5)
        self.assertEqual(trial["h2d_bytes"], 400)
        self.assertEqual(trial["useful_h2d_bytes"], 400)
        self.assertEqual(trial["unused_prefetch_bytes"], 0)
        self.assertEqual(trial["prefill_ms"], 10.0)
        self.assertEqual(trial["computed_prefill_tokens_per_s"], 12_800.0)

    def test_synthetic_fixture_produces_complete_figure_set(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "raw"
            output = Path(temp_dir) / "analysis"
            for server_index, server in enumerate(SERVERS):
                run = root / server
                run.mkdir(parents=True)
                clients = []
                events = []
                for repetition in range(3):
                    clients.append(
                        {
                            "server": server,
                            "sweep": "monotonic",
                            "B": 1,
                            "K": 2,
                            "repetition": repetition,
                            "retained": True,
                            "client_batch_ms": 10 + server_index + repetition / 10,
                            "logical_tokens": 64,
                            "K_cache_hit_tokens": 32,
                            "F_computed_tokens": 32,
                        }
                    )
                    base = 1_000_000_000 + repetition * 100_000_000
                    common = {
                        "server": server,
                        "sweep": "monotonic",
                        "B": 1,
                        "K": 2,
                        "repetition": repetition,
                        "phase": "reuse",
                    }
                    events.extend(
                        [
                            {**common, "event": "prefill_admitted", "timestamp_ns": base, "clock": "cpu_monotonic", "timing_scope": "scheduler_admission"},
                            {**common, "event": "prefill_completed", "timestamp_ns": base + 10_000_000, "clock": "cpu_monotonic", "timing_scope": "host_observed_cuda_completion"},
                            {**common, "event": "prefill_forward", "timestamp_ns": base, "end_timestamp_ns": base + 10_000_000, "duration_ms": 10.0, "clock": "cuda"},
                            {**common, "event": "read_buffer_delta", "state": "RESERVED", "delta_bytes": 100, "timestamp_ns": base},
                            {**common, "event": "read_buffer_delta", "state": "RESERVED", "delta_bytes": -100, "timestamp_ns": base + 1_000_000},
                            {**common, "event": "read_buffer_delta", "state": "IN_FLIGHT_H2D", "delta_bytes": 100, "timestamp_ns": base + 1_000_000},
                            {**common, "event": "read_buffer_delta", "state": "IN_FLIGHT_H2D", "delta_bytes": -100, "timestamp_ns": base + 2_000_000},
                            {**common, "event": "read_buffer_delta", "state": "READY_NOT_CONSUMED", "delta_bytes": 100, "timestamp_ns": base + 2_000_000},
                            {**common, "event": "read_buffer_delta", "state": "READY_NOT_CONSUMED", "delta_bytes": -100, "timestamp_ns": base + 3_000_000},
                            {**common, "event": "write_buffer_delta", "state": "IN_FLIGHT_D2H", "delta_bytes": 80, "timestamp_ns": base},
                            {**common, "event": "write_buffer_delta", "state": "IN_FLIGHT_D2H", "delta_bytes": -80, "timestamp_ns": base + 500_000},
                            {**common, "event": "layer_compute", "layer": 0, "timestamp_ns": base, "duration_ms": 2.0},
                            {**common, "event": "h2d_transfer", "layer": 0, "transfer_id": repetition, "timestamp_ns": base, "end_timestamp_ns": base + 1_000_000, "duration_ms": 1.0, "bytes": 100},
                            {**common, "event": "kv_arrival_stall", "layer": 0, "transfer_id": repetition, "timestamp_ns": base + 1_000_000, "end_timestamp_ns": base + 1_200_000, "duration_ms": 0.2, "required_bytes": 100},
                            {**common, "event": "controller_submit", "timestamp_ns": base, "duration_ms": 0.05},
                        ]
                    )
                (run / "client_measurements.jsonl").write_text("".join(json.dumps(row) + "\n" for row in clients))
                (run / "server_events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))

            script = Path(__file__).with_name("analyze_asap_prefetch_study.py")
            subprocess.run(
                [sys.executable, str(script), str(root), "--output", str(output)],
                check=True,
                cwd=Path(__file__).parents[2],
            )
            validation = json.loads((output / "validation.json").read_text())
            self.assertTrue(validation["valid"])
            expected = {
                "request_layer_deadlines.csv",
                "monotonic_interleaving.png",
                "monotonic_latency_throughput.png",
                "monotonic_oracle_gap.png",
                "monotonic_critical_path_stall.png",
                "monotonic_read_pressure.png",
                "monotonic_compute_fetch.png",
                "monotonic_traffic.png",
                "monotonic_traffic_churn.png",
                "monotonic_overhead.png",
                "monotonic_h2d_bandwidth.png",
                "monotonic_deadline_success.png",
                "monotonic_b1_numerical_summary.png",
                "monotonic_transfer_size_distribution.png",
                "monotonic_layer_heatmap.png",
                "monotonic_representative_timeline.png",
                "monotonic_read_occupancy_timeline.png",
                "monotonic_write_pressure.png",
                "monotonic_write_occupancy_timeline.png",
            }
            self.assertTrue(expected.issubset({path.name for path in output.iterdir()}))


if __name__ == "__main__":
    unittest.main()
