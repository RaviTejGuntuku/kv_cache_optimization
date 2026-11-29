#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.asap_prefetch.accounting import (
    READ_STATES,
    causally_order_read_events,
    integrate_read_occupancy,
    integrate_write_occupancy,
    summarize,
)
from benchmarking.asap_prefetch.raw import load_raw
from benchmarking.asap_prefetch.measurement import prefill_latency_ms
from benchmarking.asap_prefetch.workload import SERVERS, fresh_blocks


COLORS = {
    "hbm_oracle": "#202020",
    "instrumented_sglang_hicache": "#4C78A8",
    "lmcache": "#E45756",
}
LABELS = {
    "hbm_oracle": "HBM Oracle",
    "instrumented_sglang_hicache": "SGLang HiCache",
    "lmcache": "LMCache",
}


def event_duration_ms(row: dict) -> float:
    """Return a shared event's contribution to one batch-level trial."""
    return float(row["duration_ms"]) * float(row.get("_duration_weight", 1.0))


def key(row: dict) -> tuple[str, str, int, int, int, int | None]:
    return (
        str(row["server"]),
        str(row["sweep"]),
        int(row["B"]),
        int(row["K"]),
        int(row["repetition"]),
        (
            int(row["sequence_position"])
            if row.get("sequence_position") is not None
            else None
        ),
    )


def merged_intervals(rows: list[dict]) -> list[tuple[int, int]]:
    intervals = sorted(
        (int(row["timestamp_ns"]), int(row["end_timestamp_ns"]))
        for row in rows
        if "timestamp_ns" in row and "end_timestamp_ns" in row
    )
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def interval_overlap_ns(
    start: int, end: int, intervals: list[tuple[int, int]]
) -> int:
    return sum(
        max(0, min(end, right) - max(start, left))
        for left, right in intervals
    )


def subtract_intervals(
    intervals: list[tuple[int, int]], exclusions: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Remove wait intervals from traced layer intervals."""
    result: list[tuple[int, int]] = []
    for start, end in merged_intervals(
        [{"timestamp_ns": left, "end_timestamp_ns": right} for left, right in intervals]
    ):
        cursor = start
        for left, right in exclusions:
            if right <= cursor or left >= end:
                continue
            if left > cursor:
                result.append((cursor, min(left, end)))
            cursor = max(cursor, right)
            if cursor >= end:
                break
        if cursor < end:
            result.append((cursor, end))
    return result


def request_layer_deadline_rows(
    clients: list[dict], events: list[dict]
) -> list[dict]:
    retained = {key(row): row for row in clients if row.get("retained", True)}
    h2d_ready: dict[tuple, int] = {}
    for row in events:
        if row.get("event") != "h2d_transfer" or "end_timestamp_ns" not in row:
            continue
        identity = (
            key(row),
            int(row.get("lane", -1)),
            int(row.get("layer", -1)),
            int(row.get("transfer_id", -1)),
        )
        h2d_ready[identity] = max(
            h2d_ready.get(identity, 0), int(row["end_timestamp_ns"])
        )
    output = []
    for row in events:
        if row.get("event") != "kv_arrival_stall" or key(row) not in retained:
            continue
        lane = int(row.get("lane", -1))
        layer = int(row.get("layer", -1))
        identity = (key(row), lane, layer, int(row.get("transfer_id", -1)))
        demand_ns = int(row["timestamp_ns"])
        ready_ns = h2d_ready.get(identity, demand_ns)
        slack_ms = (demand_ns - ready_ns) / 1_000_000
        required_bytes = int(row.get("required_bytes", row.get("bytes", 0)))
        if required_bytes <= 0:
            raise ValueError("kv_arrival_stall is missing positive required_bytes")
        if identity not in h2d_ready:
            raise ValueError("kv_arrival_stall has no matching H2D completion")
        missing_bytes = 0 if ready_ns <= demand_ns else required_bytes
        missing_fraction = missing_bytes / required_bytes if required_bytes else 0.0
        client = retained[key(row)]
        deadline_eligible = layer > 0 or bool(
            client.get("has_lookahead_predecessor", True)
        )
        missing_blocks = float(client["K"]) * missing_fraction
        on_time = ready_ns <= demand_ns and missing_blocks == 0
        output.append(
            {
                "server": row["server"],
                "sweep": row["sweep"],
                "B": int(row["B"]),
                "K": int(row["K"]),
                "F": int(client.get("F", fresh_blocks(int(row["K"])))),
                "repetition": int(row["repetition"]),
                "sequence_position": row.get("sequence_position"),
                "lane": lane,
                "layer": layer,
                "deadline_class": "cross_request" if layer == 0 else "next_layer",
                "deadline_eligible": deadline_eligible,
                "slack_ms": slack_ms,
                "on_time": on_time,
                "missing_blocks": missing_blocks,
                "missing_bytes": missing_bytes,
                "missing_tokens": missing_blocks * 16,
                "stall_ms": event_duration_ms(row),
            }
        )
    return output


def trial_rows(clients: list[dict], events: list[dict]) -> list[dict]:
    retained_keys = {key(row) for row in clients if row.get("retained", True)}
    useful_compute_by_process: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for process in {
        (str(row["server"]), int(row["B"]))
        for row in events
        if all(
            field in row for field in ("server", "sweep", "B", "K", "repetition")
        )
        and key(row) in retained_keys
    }:
        process_events = [
            row
            for row in events
            if all(
                field in row
                for field in ("server", "sweep", "B", "K", "repetition")
            )
            and key(row) in retained_keys
            and (str(row["server"]), int(row["B"])) == process
        ]
        compute_intervals = merged_intervals(
            [row for row in process_events if row.get("event") == "layer_compute"]
        )
        stall_intervals = merged_intervals(
            [row for row in process_events if row.get("event") == "kv_arrival_stall"]
        )
        useful_compute_by_process[process] = subtract_intervals(
            compute_intervals, stall_intervals
        )

    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for event in events:
        if all(field in event for field in ("server", "sweep", "B", "K", "repetition")):
            grouped[key(event)].append(event)
    output = []
    for client in clients:
        if not client.get("retained", True):
            continue
        trial_events = grouped.get(key(client), [])
        intervals = [row for row in trial_events if "duration_ms" in row]
        by_name: dict[str, list[dict]] = defaultdict(list)
        for row in intervals:
            by_name[str(row["event"])].append(row)
        occupancy_events = [
            row
            for row in trial_events
            if row.get("event") == "read_buffer_delta"
            and row.get("state") in {"RESERVED", "IN_FLIGHT_H2D", "READY_NOT_CONSUMED"}
        ]
        occupancy = {
            "reservation_byte_ms": 0.0,
            "early_resident_byte_ms": 0.0,
            "mean_reserved_bytes": 0.0,
            "p95_reserved_bytes": 0.0,
            "peak_reserved_bytes": 0.0,
            "final_reserved_bytes": 0.0,
            **{f"{state.lower()}_mean_bytes": 0.0 for state in READ_STATES},
            **{f"{state.lower()}_peak_bytes": 0.0 for state in READ_STATES},
        }
        if occupancy_events:
            start = min(int(row["timestamp_ns"]) for row in occupancy_events)
            end = max(int(row["timestamp_ns"]) for row in occupancy_events)
            occupancy = integrate_read_occupancy(
                occupancy_events, interval_start_ns=start, interval_end_ns=end
            )
        write_events = [
            row for row in trial_events
            if row.get("event") == "write_buffer_delta"
            and row.get("state") == "IN_FLIGHT_D2H"
        ]
        write_occupancy = {
            "write_buffer_byte_ms": 0.0,
            "mean_write_buffer_bytes": 0.0,
            "p95_write_buffer_bytes": 0.0,
            "peak_write_buffer_bytes": 0.0,
            "final_write_buffer_bytes": 0.0,
        }
        if write_events:
            write_start = min(int(row["timestamp_ns"]) for row in write_events)
            write_end = max(int(row["timestamp_ns"]) for row in write_events)
            write_occupancy = integrate_write_occupancy(
                write_events,
                interval_start_ns=write_start,
                interval_end_ns=write_end,
            )
        h2d = by_name.get("h2d_transfer", [])
        d2h = by_name.get("d2h_transfer", [])
        compute = by_name.get("layer_compute", [])
        stall = by_name.get("kv_arrival_stall", [])
        has_predecessor = bool(client.get("has_lookahead_predecessor", True))
        deadline_stall = [
            row
            for row in stall
            if int(row.get("layer", -1)) > 0 or has_predecessor
        ]
        cross_request_stall = [
            row
            for row in stall
            if int(row.get("layer", -1)) == 0 and has_predecessor
        ]
        boundary_layer0_stall = [
            row
            for row in stall
            if int(row.get("layer", -1)) == 0 and not has_predecessor
        ]
        next_layer_stall = [row for row in stall if int(row.get("layer", -1)) > 0]
        controller = by_name.get("controller_submit", [])
        prefill = by_name.get("prefill_forward", [])
        admitted = [
            row
            for row in trial_events
            if row.get("event") == "prefill_admitted"
        ]
        if not prefill:
            raise ValueError(f"missing prefill_forward event for trial {key(client)}")
        prefill_identities = {
            (int(row["timestamp_ns"]), int(row["end_timestamp_ns"]))
            for row in prefill
        }
        if len(prefill_identities) != 1:
            raise ValueError(
                f"expected one prefill_forward interval for trial {key(client)}"
            )
        admission_timestamps = {int(row["timestamp_ns"]) for row in admitted}
        if len(admission_timestamps) != 1:
            raise ValueError(
                f"expected one prefill_admitted timestamp for trial {key(client)}"
            )
        prefill_ms = prefill_latency_ms(trial_events)
        if prefill_ms <= 0:
            raise ValueError(f"non-positive admission-to-prefill latency for {key(client)}")
        model_prefill_ms = sum(event_duration_ms(row) for row in prefill)
        useful_compute_intervals = useful_compute_by_process.get(
            (str(client["server"]), int(client["B"])), []
        )
        hidden_fetch_ns = sum(
            interval_overlap_ns(
                int(row["timestamp_ns"]),
                int(row["end_timestamp_ns"]),
                useful_compute_intervals,
            )
            * float(row.get("_duration_weight", 1.0))
            for row in h2d
            if "timestamp_ns" in row and "end_timestamp_ns" in row
        )
        transfer_ends = {
            (int(row.get("transfer_id", -1)), int(row.get("layer", -1))): int(
                row["end_timestamp_ns"]
            )
            for row in h2d
            if "end_timestamp_ns" in row
        }
        slacks_ms = []
        for row in deadline_stall:
            transfer_key = (
                int(row.get("transfer_id", -1)),
                int(row.get("layer", -1)),
            )
            if transfer_key in transfer_ends:
                slacks_ms.append(
                    (int(row["timestamp_ns"]) - transfer_ends[transfer_key])
                    / 1_000_000
                )
        fetch_ms = sum(event_duration_ms(row) for row in h2d)
        hidden_fetch_ms = hidden_fetch_ns / 1_000_000
        layer_total_ms = sum(event_duration_ms(row) for row in compute)
        stall_total_ms = sum(event_duration_ms(row) for row in stall)
        h2d_bytes = sum(int(row.get("bytes", 0)) for row in h2d)
        physical_h2d: dict[tuple, dict] = {}
        for row in h2d:
            transfer_identity = (
                row.get("transfer_id"),
                row.get("layer"),
                row.get("timestamp_ns"),
            )
            physical = physical_h2d.setdefault(
                transfer_identity, {"bytes": 0, "node_ids": set()}
            )
            physical["bytes"] += int(row.get("bytes", 0))
            physical["node_ids"].update(int(value) for value in row.get("node_ids") or [])
        transfer_size_stats = summarize(
            physical["bytes"] for physical in physical_h2d.values()
        )
        seen_node_layers: set[tuple[int, int]] = set()
        reload_bytes = 0
        reload_count = 0
        for identity, physical in physical_h2d.items():
            layer = int(identity[1] if identity[1] is not None else -1)
            repeated_nodes = 0
            for node_id in physical["node_ids"]:
                node_layer = (node_id, layer)
                if node_layer in seen_node_layers:
                    reload_count += 1
                    repeated_nodes += 1
                else:
                    seen_node_layers.add(node_layer)
            if physical["node_ids"]:
                reload_bytes += round(
                    int(physical["bytes"])
                    * repeated_nodes
                    / len(physical["node_ids"])
                )
        deadline_count = len(slacks_ms)
        deadline_success_count = sum(slack >= 0 for slack in slacks_ms)
        missing_blocks = []
        missing_bytes_at_demand = []
        for row in deadline_stall:
            required_bytes = int(row.get("required_bytes", row.get("bytes", 0)))
            transfer_key = (
                int(row.get("transfer_id", -1)),
                int(row.get("layer", -1)),
            )
            if required_bytes <= 0:
                raise ValueError("kv_arrival_stall is missing positive required_bytes")
            if transfer_key not in transfer_ends:
                raise ValueError("kv_arrival_stall has no matching H2D completion")
            demand_ns = int(row["timestamp_ns"])
            missing_bytes = (
                0 if transfer_ends[transfer_key] <= demand_ns else required_bytes
            )
            missing_bytes_at_demand.append(missing_bytes)
            missing_blocks.append(
                float(client["K"])
                * (missing_bytes / required_bytes if required_bytes else 0.0)
            )
        useful_h2d_bytes = sum(
            int(row["required_bytes"])
            for row in stall
        )
        deferred = [row for row in trial_events if row.get("event") == "prefetch_deferred"]
        queue_depths = [
            float(row.get("load_queue_depth", row.get("queue_depth")))
            for row in trial_events
            if row.get("load_queue_depth", row.get("queue_depth")) is not None
        ]
        output.append(
            {
                **client,
                "prefill_ms": prefill_ms,
                "model_prefill_ms": model_prefill_ms,
                "logical_prefill_tokens_per_s": (
                    float(client["logical_tokens"]) * 1000 / prefill_ms
                ),
                "reused_prefill_tokens_per_s": (
                    float(client["K_cache_hit_tokens"]) * 1000 / prefill_ms
                ),
                "computed_prefill_tokens_per_s": (
                    float(client["F_computed_tokens"]) * 1000 / prefill_ms
                ),
                "layer_total_ms": layer_total_ms,
                "compute_ms": max(0.0, layer_total_ms - stall_total_ms),
                "fetch_ms": fetch_ms,
                "hidden_fetch_ms": hidden_fetch_ms,
                "hidden_fetch_fraction": (
                    hidden_fetch_ms / fetch_ms if fetch_ms else 0.0
                ),
                "exposed_fetch_fraction": (
                    1 - hidden_fetch_ms / fetch_ms if fetch_ms else 0.0
                ),
                "stall_ms": stall_total_ms,
                "cross_request_stall_ms": sum(
                    event_duration_ms(row) for row in cross_request_stall
                ),
                "boundary_layer0_stall_ms": sum(
                    event_duration_ms(row) for row in boundary_layer0_stall
                ),
                "next_layer_stall_ms": sum(
                    event_duration_ms(row) for row in next_layer_stall
                ),
                "controller_ms": sum(event_duration_ms(row) for row in controller),
                "h2d_bytes": h2d_bytes,
                "d2h_bytes": sum(int(row.get("bytes", 0)) for row in d2h),
                "useful_h2d_bytes": useful_h2d_bytes,
                "unused_prefetch_bytes": max(0.0, h2d_bytes - useful_h2d_bytes),
                "prefetch_slack_ms": min(slacks_ms, default=0.0),
                "deadline_success": (
                    deadline_success_count / deadline_count if deadline_count else 1.0
                ),
                "deadline_successes": deadline_success_count,
                "deadline_count": deadline_count,
                "missing_blocks_at_demand_mean": (
                    sum(missing_blocks) / deadline_count if deadline_count else 0.0
                ),
                "missing_tokens_at_demand_mean": (
                    16 * sum(missing_blocks) / deadline_count if deadline_count else 0.0
                ),
                "missing_bytes_at_demand_mean": (
                    sum(missing_bytes_at_demand) / deadline_count
                    if deadline_count
                    else 0.0
                ),
                "h2d_transfer_size_p50_bytes": transfer_size_stats["median"] or 0.0,
                "h2d_transfer_size_p95_bytes": transfer_size_stats["p95"] or 0.0,
                "h2d_transfer_size_max_bytes": transfer_size_stats["max"] or 0.0,
                "capacity_deferrals": len(deferred),
                "max_transfer_queue_depth": max(queue_depths, default=0.0),
                "reload_count": reload_count,
                "reload_bytes": reload_bytes,
                "effective_h2d_gbps": (
                    h2d_bytes / fetch_ms / 1_000_000 if fetch_ms else 0.0
                ),
                **occupancy,
                **write_occupancy,
            }
        )
    return output


def summarize_trials(trials: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, int, int, int | None], list[dict]] = defaultdict(list)
    for row in trials:
        grouped[
            (
                row["server"], row["sweep"], int(row["B"]), int(row["K"]),
                int(row["sequence_position"])
                if row.get("sequence_position") is not None else None,
            )
        ].append(row)
    metrics = (
        "client_batch_ms",
        "prefill_ms",
        "model_prefill_ms",
        "logical_prefill_tokens_per_s",
        "reused_prefill_tokens_per_s",
        "computed_prefill_tokens_per_s",
        "compute_ms",
        "layer_total_ms",
        "fetch_ms",
        "hidden_fetch_ms",
        "hidden_fetch_fraction",
        "exposed_fetch_fraction",
        "stall_ms",
        "cross_request_stall_ms",
        "boundary_layer0_stall_ms",
        "next_layer_stall_ms",
        "controller_ms",
        "h2d_bytes",
        "d2h_bytes",
        "useful_h2d_bytes",
        "unused_prefetch_bytes",
        "reservation_byte_ms",
        "early_resident_byte_ms",
        "mean_reserved_bytes",
        "p95_reserved_bytes",
        "peak_reserved_bytes",
        "final_reserved_bytes",
        *(f"{state.lower()}_mean_bytes" for state in READ_STATES),
        *(f"{state.lower()}_peak_bytes" for state in READ_STATES),
        "write_buffer_byte_ms",
        "mean_write_buffer_bytes",
        "p95_write_buffer_bytes",
        "peak_write_buffer_bytes",
        "final_write_buffer_bytes",
        "prefetch_slack_ms",
        "deadline_success",
        "deadline_successes",
        "deadline_count",
        "missing_blocks_at_demand_mean",
        "missing_tokens_at_demand_mean",
        "missing_bytes_at_demand_mean",
        "h2d_transfer_size_p50_bytes",
        "h2d_transfer_size_p95_bytes",
        "h2d_transfer_size_max_bytes",
        "capacity_deferrals",
        "max_transfer_queue_depth",
        "reload_count",
        "reload_bytes",
        "effective_h2d_gbps",
    )
    output = []
    for (server, sweep, batch_size, k_value, position), rows in sorted(
        grouped.items(), key=lambda item: tuple(-1 if value is None else value for value in item[0])
    ):
        summary = {"server": server, "sweep": sweep, "B": batch_size, "K": k_value}
        if position is not None:
            summary["sequence_position"] = position
            summary["transition"] = rows[0].get("transition")
        for metric in metrics:
            stats = summarize(row[metric] for row in rows)
            for stat, value in stats.items():
                summary[f"{metric}_{stat}"] = value
        total_deadlines = sum(int(row["deadline_count"]) for row in rows)
        total_successes = sum(int(row["deadline_successes"]) for row in rows)
        summary["deadline_demand_count"] = total_deadlines
        summary["deadline_success_demand_count"] = total_successes
        summary["deadline_success_mean"] = (
            total_successes / total_deadlines if total_deadlines else None
        )
        output.append(summary)
    trials_by_point = {
        (
            row["server"], row["sweep"], int(row["B"]), int(row["K"]),
            row.get("sequence_position"), int(row["repetition"]),
        ): row
        for row in trials
    }
    for row in output:
        paired = []
        for trial in trials:
            if (
                trial["server"] != row["server"]
                or trial["sweep"] != row["sweep"]
                or int(trial["B"]) != int(row["B"])
                or int(trial["K"]) != int(row["K"])
                or trial.get("sequence_position") != row.get("sequence_position")
            ):
                continue
            oracle_trial = trials_by_point.get(
                (
                    "hbm_oracle", trial["sweep"], int(trial["B"]),
                    int(trial["K"]), trial.get("sequence_position"),
                    int(trial["repetition"]),
                )
            )
            if oracle_trial:
                paired.append((trial, oracle_trial))
        paired_metrics = {
            "oracle_prefill_latency_gap_ms": [
                item[0]["prefill_ms"] - item[1]["prefill_ms"] for item in paired
            ],
            "oracle_prefill_latency_gap_pct": [
                100 * (item[0]["prefill_ms"] / item[1]["prefill_ms"] - 1)
                for item in paired
            ],
            "oracle_throughput_gap_pct": [
                100
                * (
                    item[0]["logical_prefill_tokens_per_s"]
                    / item[1]["logical_prefill_tokens_per_s"]
                    - 1
                )
                for item in paired
            ],
        }
        for metric, values in paired_metrics.items():
            for stat, value in summarize(values).items():
                row[f"{metric}_{stat}"] = value
        latency = row["prefill_ms_median"] or 0
        row["stall_pct"] = 100 * row["stall_ms_median"] / latency if latency else 0
        row["traffic_amplification"] = (
            (row["h2d_bytes_mean"] + row["d2h_bytes_mean"])
            / row["useful_h2d_bytes_mean"]
            if row["useful_h2d_bytes_mean"]
            else 0
        )
        samples = int(row["deadline_demand_count"])
        successes = int(row["deadline_success_demand_count"])
        if samples:
            z = 1.96
            proportion = successes / samples
            denominator = 1 + z * z / samples
            center = (proportion + z * z / (2 * samples)) / denominator
            radius = (
                z
                * math.sqrt(
                    proportion * (1 - proportion) / samples
                    + z * z / (4 * samples * samples)
                )
                / denominator
            )
            row["deadline_success_wilson_low"] = center - radius
            row["deadline_success_wilson_high"] = center + radius
        else:
            row["deadline_success_wilson_low"] = None
            row["deadline_success_wilson_high"] = None
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({field for row in rows for field in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def facet_lines(
    rows: list[dict], *, sweep: str, metrics: list[tuple[str, str]], output: Path,
    title: str,
) -> None:
    selected = [row for row in rows if row["sweep"] == sweep]
    batch_sizes = sorted({int(row["B"]) for row in selected})
    fig, axes = plt.subplots(
        len(batch_sizes), len(metrics),
        figsize=(6 * len(metrics), 3.4 * len(batch_sizes)), squeeze=False,
    )
    for row_index, batch_size in enumerate(batch_sizes):
        for column, (metric, ylabel) in enumerate(metrics):
            axis = axes[row_index][column]
            for server in SERVERS:
                points = sorted(
                    [row for row in selected if row["B"] == batch_size and row["server"] == server],
                    key=lambda row: row["K"],
                )
                if not points:
                    continue
                values = [row.get(metric) for row in points]
                if all(value is None for value in values):
                    continue
                axis.plot(
                    [row["K"] for row in points], values, marker="o",
                    color=COLORS[server], label=LABELS[server],
                )
            axis.set_xscale("log", base=2)
            axis.set_xlabel("Reusable KV blocks per request (K)")
            axis.set_ylabel(ylabel)
            axis.set_title(f"B = {batch_size}")
            axis.grid(alpha=0.25)
            if row_index == 0 and column == len(metrics) - 1:
                axis.legend()
    fig.suptitle(f"{title} — {sweep.capitalize()} K sweep", y=1.002)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def transfer_size_distribution_plot(
    events: list[dict], sweep: str, output: Path
) -> None:
    selected = [
        row
        for row in events
        if row.get("sweep") == sweep
        and row.get("event") in {"h2d_transfer", "d2h_transfer"}
        and int(row.get("bytes", 0)) > 0
    ]
    if not selected:
        return
    descriptor_bytes: dict[tuple, int] = defaultdict(int)
    for row in selected:
        identity = (
            row.get("server"),
            row.get("event"),
            row.get("B"),
            row.get("K"),
            row.get("repetition"),
            row.get("sequence_position"),
            row.get("transfer_id"),
            row.get("layer"),
            row.get("timestamp_ns"),
        )
        descriptor_bytes[identity] += int(row["bytes"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for axis, event_name, title in zip(
        axes, ("h2d_transfer", "d2h_transfer"), ("H2D", "D2H")
    ):
        for server in SERVERS:
            sizes = sorted(
                value / (1024**2)
                for identity, value in descriptor_bytes.items()
                if identity[0] == server and identity[1] == event_name
            )
            if not sizes:
                continue
            cumulative = [(index + 1) / len(sizes) for index in range(len(sizes))]
            axis.step(sizes, cumulative, where="post", color=COLORS[server], label=LABELS[server])
        axis.set_xscale("log")
        axis.set_xlabel("Transfer size (MiB)")
        axis.set_ylabel("CDF")
        axis.set_title(title)
        axis.grid(alpha=0.25)
    axes[0].legend()
    fig.suptitle(f"Host↔HBM transfer-size distribution — {sweep}")
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def layer_heatmap(events: list[dict], sweep: str, output: Path) -> None:
    rows = [
        row for row in events
        if row.get("sweep") == sweep and row.get("event") in {"layer_compute", "h2d_transfer"}
        and "duration_ms" in row
    ]
    if not rows:
        return
    max_k = max(int(row["K"]) for row in rows)
    batch_size = min(int(row["B"]) for row in rows if int(row["K"]) == max_k)
    layers = sorted({int(row.get("layer", -1)) for row in rows if int(row.get("layer", -1)) >= 0})
    if not layers:
        return
    fig, axes = plt.subplots(2, 1, figsize=(12, 4.8), sharex=True)
    for axis, event_name, title in zip(axes, ("layer_compute", "h2d_transfer"), ("Compute", "H2D transfer")):
        matrix = []
        for server in SERVERS:
            server_rows = [
                row for row in rows
                if row["server"] == server and int(row["B"]) == batch_size
                and int(row["K"]) == max_k and row["event"] == event_name
            ]
            matrix.append([
                sum(event_duration_ms(row) for row in server_rows if int(row.get("layer", -1)) == layer)
                / max(1, len({int(row["repetition"]) for row in server_rows if int(row.get("layer", -1)) == layer}))
                for layer in layers
            ])
        image = axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap="viridis")
        axis.set_yticks(range(len(SERVERS)), [LABELS[server] for server in SERVERS])
        axis.set_title(f"{title} duration per layer (ms)")
        fig.colorbar(image, ax=axis, pad=0.01)
    axes[-1].set_xticks(range(len(layers)), layers, rotation=90)
    axes[-1].set_xlabel("Transformer layer")
    fig.suptitle(f"Layer timing: {sweep}, B={batch_size}, K={max_k}")
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def deadline_plot(rows: list[dict], sweep: str, output: Path) -> None:
    selected = [
        row
        for row in rows
        if row["sweep"] == sweep and row["server"] != "hbm_oracle"
    ]
    batch_sizes = sorted({int(row["B"]) for row in selected})
    if not batch_sizes:
        return
    fig, axes = plt.subplots(
        len(batch_sizes), 2, figsize=(12, 3.5 * len(batch_sizes)), squeeze=False
    )
    for row_index, batch_size in enumerate(batch_sizes):
        for server in SERVERS[1:]:
            points = sorted(
                [
                    row
                    for row in selected
                    if row["B"] == batch_size and row["server"] == server
                ],
                key=lambda row: row["K"],
            )
            if not points:
                continue
            x = [row["K"] for row in points]
            axes[row_index][0].plot(
                x,
                [row["prefetch_slack_ms_median"] for row in points],
                marker="o",
                color=COLORS[server],
                label=LABELS[server],
            )
            success = [100 * row["deadline_success_mean"] for row in points]
            axes[row_index][1].plot(
                x,
                success,
                marker="o",
                color=COLORS[server],
                label=LABELS[server],
            )
        axes[row_index][0].axhline(0, color="#64748b", linestyle=":")
        axes[row_index][0].set_ylabel("Worst request-layer slack (ms)")
        axes[row_index][1].set_ylabel("Request-layer deadlines on time (%)")
        axes[row_index][1].set_ylim(-2, 102)
        for axis in axes[row_index]:
            axis.set_xscale("log", base=2)
            axis.set_xlabel("Reusable KV blocks per request (K)")
            axis.set_title(f"B = {batch_size}")
            axis.grid(alpha=0.25)
    axes[0][1].legend()
    fig.suptitle(f"Prefetch timing feasibility — {sweep.capitalize()} K sweep")
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def summary_table_images(rows: list[dict], sweep: str, output_dir: Path) -> None:
    selected = [row for row in rows if row["sweep"] == sweep]
    for batch_size in sorted({int(row["B"]) for row in selected}):
        points = sorted(
            [row for row in selected if row["B"] == batch_size],
            key=lambda row: (row["K"], SERVERS.index(row["server"])),
        )
        cells = []
        for row in points:
            cells.append(
                [
                    str(row["K"]),
                    LABELS[row["server"]],
                    f"{row['prefill_ms_median']:.2f}",
                    f"{row['logical_prefill_tokens_per_s_median']:,.0f}",
                    f"{row['stall_ms_median']:.3f}",
                    (
                        "—"
                        if row["server"] == "hbm_oracle"
                        else f"{100 * row['deadline_success_mean']:.0f}%"
                    ),
                    f"{row['effective_h2d_gbps_median']:.2f}",
                    f"{row['peak_reserved_bytes_median'] / (1024**3):.3f}",
                ]
            )
        height = max(3.0, 0.30 * len(cells) + 1.4)
        fig, axis = plt.subplots(figsize=(14.5, height))
        axis.axis("off")
        table = axis.table(
            cellText=cells,
            colLabels=(
                "K",
                "Server",
                "Median prefill ms",
                "Fresh tok/s",
                "KV stall ms",
                "Deadline success",
                "H2D GB/s",
                "Peak read GiB",
            ),
            cellLoc="right",
            colLoc="right",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1, 1.35)
        for (row_index, column), cell in table.get_celld().items():
            cell.set_edgecolor("#d1d5db")
            if row_index == 0:
                cell.set_facecolor("#e5e7eb")
                cell.set_text_props(weight="bold")
            elif row_index % 2:
                cell.set_facecolor("#f8fafc")
            if column == 1:
                cell.set_text_props(ha="left")
        fig.suptitle(
            f"ASAP prefetch numerical summary — {sweep.capitalize()} sweep, B={batch_size}"
        )
        fig.tight_layout()
        fig.savefig(
            output_dir / f"{sweep}_b{batch_size}_numerical_summary.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)


def timeline_plot(events: list[dict], sweep: str, output: Path) -> None:
    candidates = [row for row in events if row.get("sweep") == sweep and row.get("duration_ms")]
    if not candidates:
        return
    max_k = max(int(row["K"]) for row in candidates)
    batch_size = min(int(row["B"]) for row in candidates if int(row["K"]) == max_k)
    fig, axes = plt.subplots(len(SERVERS), 1, figsize=(11, 8), sharex=True)
    for axis, server in zip(axes, SERVERS):
        rows = [
            row for row in candidates
            if row["server"] == server and int(row["K"]) == max_k
            and int(row["B"]) == batch_size and int(row["repetition"]) == 0
            and row["event"] in {"layer_compute", "h2d_transfer", "kv_arrival_stall"}
        ]
        if not rows:
            axis.text(0.5, 0.5, "No trace events", transform=axis.transAxes, ha="center")
            continue
        origin = min(int(row["timestamp_ns"]) for row in rows)
        style = {
            "layer_compute": (2, "#54A24B", "Compute"),
            "h2d_transfer": (1, "#4C78A8", "H2D"),
            "kv_arrival_stall": (0, "#E45756", "Stall"),
        }
        for row in rows:
            y, color, label = style[row["event"]]
            start = (int(row["timestamp_ns"]) - origin) / 1_000_000
            axis.broken_barh([(start, float(row["duration_ms"]))], (y - 0.35, 0.7), facecolors=color)
        axis.set_yticks([0, 1, 2], ["Stall", "H2D", "Compute"])
        axis.set_title(LABELS[server], loc="left")
        axis.grid(axis="x", alpha=0.2)
    axes[-1].set_xlabel("GPU-aligned elapsed time (ms)")
    fig.suptitle(f"Representative timeline: {sweep}, B={batch_size}, K={max_k}")
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def read_occupancy_timeline(events: list[dict], sweep: str, output: Path) -> None:
    candidates = [
        row for row in events
        if row.get("sweep") == sweep and row.get("event") == "read_buffer_delta"
        and row.get("state") in READ_STATES
    ]
    if not candidates:
        return
    max_k = max(int(row["K"]) for row in candidates)
    batch_size = min(int(row["B"]) for row in candidates if int(row["K"]) == max_k)
    fig, axes = plt.subplots(len(SERVERS), 1, figsize=(11, 6.5), sharex=True)
    state_labels = {
        "RESERVED": "Reserved",
        "IN_FLIGHT_H2D": "In-flight H2D",
        "READY_NOT_CONSUMED": "Ready, not consumed",
    }
    state_colors = {
        "RESERVED": "#F2CF5B",
        "IN_FLIGHT_H2D": "#4C78A8",
        "READY_NOT_CONSUMED": "#54A24B",
    }
    for axis, server in zip(axes, SERVERS):
        rows = causally_order_read_events(
            [
                row for row in candidates
                if row["server"] == server and int(row["K"]) == max_k
                and int(row["B"]) == batch_size and int(row["repetition"]) == 0
            ]
        )
        if not rows:
            axis.text(0.5, 0.5, "No prefetch read buffer", transform=axis.transAxes, ha="center")
            axis.set_title(LABELS[server], loc="left")
            continue
        origin = int(rows[0]["timestamp_ns"])
        state_bytes = {state: 0 for state in READ_STATES}
        times = [0.0]
        values = {state: [0.0] for state in READ_STATES}
        for row in rows:
            state = str(row["state"])
            state_bytes[state] += int(row["delta_bytes"])
            times.append((int(row["timestamp_ns"]) - origin) / 1_000_000)
            for name in READ_STATES:
                values[name].append(state_bytes[name] / (1024**3))
        axis.stackplot(
            times,
            *(values[state] for state in READ_STATES),
            labels=[state_labels[state] for state in READ_STATES],
            colors=[state_colors[state] for state in READ_STATES],
            step="post",
            alpha=0.85,
        )
        axis.set_ylabel("Read buffer (GiB)")
        axis.set_title(LABELS[server], loc="left")
        axis.grid(axis="x", alpha=0.2)
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, loc="upper right")
            break
    axes[-1].set_xlabel("Elapsed time (ms)")
    fig.suptitle(f"Read-buffer occupancy: {sweep}, B={batch_size}, K={max_k}")
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_occupancy_timeline(events: list[dict], sweep: str, output: Path) -> None:
    candidates = [
        row for row in events
        if row.get("sweep") == sweep and row.get("event") == "write_buffer_delta"
        and row.get("state") == "IN_FLIGHT_D2H"
    ]
    if not candidates:
        return
    max_k = max(int(row["K"]) for row in candidates)
    batch_size = min(int(row["B"]) for row in candidates if int(row["K"]) == max_k)
    fig, axes = plt.subplots(len(SERVERS), 1, figsize=(11, 6.5), sharex=True)
    for axis, server in zip(axes, SERVERS):
        rows = sorted(
            [
                row for row in candidates
                if row["server"] == server and int(row["K"]) == max_k
                and int(row["B"]) == batch_size and int(row["repetition"]) == 0
            ],
            key=lambda row: int(row["timestamp_ns"]),
        )
        if not rows:
            axis.text(0.5, 0.5, "No attributed write buffer", transform=axis.transAxes, ha="center")
            axis.set_title(LABELS[server], loc="left")
            continue
        origin = int(rows[0]["timestamp_ns"])
        occupancy_bytes = 0
        times = [0.0]
        values = [0.0]
        for row in rows:
            occupancy_bytes += int(row["delta_bytes"])
            times.append((int(row["timestamp_ns"]) - origin) / 1_000_000)
            values.append(occupancy_bytes / (1024**3))
        axis.fill_between(times, values, step="post", color="#E45756", alpha=0.8)
        axis.set_ylabel("Write buffer (GiB)")
        axis.set_title(LABELS[server], loc="left")
        axis.grid(axis="x", alpha=0.2)
    axes[-1].set_xlabel("Elapsed time (ms)")
    fig.suptitle(f"In-flight D2H occupancy: {sweep}, B={batch_size}, K={max_k}")
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def transition_gap_plot(rows: list[dict], output: Path) -> None:
    selected = [row for row in rows if row["sweep"] == "big_small_big"
                and row["server"] == "instrumented_sglang_hicache"]
    batch_sizes = sorted({int(row["B"]) for row in selected})
    if not batch_sizes:
        return
    fig, axes = plt.subplots(len(batch_sizes), 1, figsize=(11, 3 * len(batch_sizes)),
                             squeeze=False)
    metric = "oracle_prefill_latency_gap_pct"
    for axis, batch_size in zip(axes[:, 0], batch_sizes):
        points = sorted([row for row in selected if int(row["B"]) == batch_size],
                        key=lambda row: int(row["sequence_position"]))
        positions = [int(row["sequence_position"]) for row in points]
        medians = [row[f"{metric}_median"] for row in points]
        axis.fill_between(positions, [row[f"{metric}_min"] for row in points],
                          [row[f"{metric}_max"] for row in points],
                          color="#4C78A8", alpha=0.18, label="Paired repetition range")
        axis.plot(positions, medians, "o-", color="#4C78A8", label="Median paired gap")
        for position, value in zip(positions, medians):
            axis.annotate(f"{value:.1f}%", (position, value), xytext=(0, 8),
                          textcoords="offset points", ha="center", fontsize=9)
        axis.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
        axis.set_xticks(positions, [f"{p + 1}\nK={row['K']}"
                                   for p, row in zip(positions, points)])
        axis.set_title(f"B = {batch_size} (independent y scale)")
        axis.set_ylabel("Latency above Oracle (%)")
        axis.margins(y=0.22)
        axis.grid(alpha=0.2)
    axes[0, 0].legend(loc="upper right")
    axes[-1, 0].set_xlabel("Ordered sequence step / reusable blocks per request")
    fig.suptitle("Big–small–big: HiCache prefill latency gap to HBM Oracle\n"
                 "100 × (HiCache latency − Oracle latency) / Oracle latency; rho = 50%")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def transition_plots(rows: list[dict], output: Path) -> None:
    selected = [row for row in rows if row["sweep"] == "big_small_big"]
    batch_sizes = sorted({int(row["B"]) for row in selected})
    if not batch_sizes:
        return
    metrics = (
        ("prefill_ms_median", "Prefill latency (ms)"),
        ("logical_prefill_tokens_per_s_median", "Total prefilled tokens/s"),
        ("stall_ms_median", "KV-arrival stall (ms)"),
        ("peak_reserved_bytes_median", "Peak read-buffer bytes"),
    )
    fig, axes = plt.subplots(
        len(batch_sizes), len(metrics),
        figsize=(5.2 * len(metrics), 3.5 * len(batch_sizes)), squeeze=False,
    )
    for row_index, batch_size in enumerate(batch_sizes):
        for column, (metric, ylabel) in enumerate(metrics):
            axis = axes[row_index][column]
            for server in SERVERS:
                points = sorted(
                    [
                        row for row in selected
                        if int(row["B"]) == batch_size and row["server"] == server
                    ],
                    key=lambda row: int(row["sequence_position"]),
                )
                if not points:
                    continue
                axis.plot(
                    [row["sequence_position"] for row in points],
                    [row[metric] for row in points],
                    marker="o", color=COLORS[server], label=LABELS[server],
                )
                axis.set_xticks(
                    [row["sequence_position"] for row in points],
                    [str(row["K"]) for row in points], rotation=45,
                )
            axis.set_xlabel("Sequence position (tick label = K blocks/request)")
            axis.set_ylabel(ylabel)
            axis.set_title(f"B = {batch_size}")
            axis.grid(alpha=0.25)
    axes[0][-1].legend()
    fig.suptitle("Big–small–big transition workload")
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def validation_report(clients: list[dict], events: list[dict], summary: list[dict]) -> dict:
    retained_clients = [row for row in clients if row.get("retained", True)]
    keys = {(row["sweep"], row["B"], row["K"]) for row in summary}
    missing = []
    for point in sorted(keys):
        present = {row["server"] for row in summary if (row["sweep"], row["B"], row["K"]) == point}
        for server in SERVERS:
            if server not in present:
                missing.append({"sweep": point[0], "B": point[1], "K": point[2], "server": server})
    counts = defaultdict(int)
    for row in retained_clients:
        counts[(row["server"], row["sweep"], int(row["B"]), int(row["K"]))] += 1
    event_names: dict[tuple, set[str]] = defaultdict(set)
    for row in events:
        if all(field in row for field in ("server", "sweep", "B", "K", "repetition")):
            event_names[key(row)].add(str(row.get("event")))
    missing_events = []
    for row in retained_clients:
        names = event_names.get(key(row), set())
        required = {"layer_compute", "prefill_admitted", "prefill_forward"}
        if row["server"] != "hbm_oracle":
            required.update({"h2d_transfer", "kv_arrival_stall", "controller_submit"})
        absent = sorted(required - names)
        if absent:
            missing_events.append(
                {
                    "server": row["server"], "sweep": row["sweep"],
                    "B": row["B"], "K": row["K"],
                    "repetition": row["repetition"], "events": absent,
                }
            )
    nonzero_final = [
        {"server": row["server"], "sweep": row["sweep"], "B": row["B"], "K": row["K"], "bytes": row["final_reserved_bytes_mean"]}
        for row in summary if row["final_reserved_bytes_mean"] != 0
    ]
    trace_errors = [row for row in events if row.get("event") == "trace_error"]
    return {
        "schema_version": "asap_prefetch_validation.v1",
        "valid": bool(retained_clients) and not missing and not missing_events and not nonzero_final and not trace_errors,
        "client_rows": len(retained_clients),
        "server_events": len(events),
        "missing_server_points": missing,
        "missing_events": missing_events,
        "nonzero_final_occupancy": nonzero_final,
        "trace_errors": trace_errors,
        "retained_counts": [
            {"server": item[0], "sweep": item[1], "B": item[2], "K": item[3], "count": count}
            for item, count in sorted(counts.items())
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze ASAP prefetch study raw results.")
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifests = list(args.raw_root.rglob("run_manifest.json"))
    if manifests:
        from benchmarking.setup.validate_asap_prefetch_results import validate
        audit = validate(args.raw_root, max_full_seconds=float("inf"),
                         observed_wall_seconds=None, enforce_full_projection=False)
        if not audit["valid"]:
            raise SystemExit("Raw measurement invariants failed; refusing scientific figures: "
                             + json.dumps(audit["failures"][:5]))
    gpu_validation_path = args.raw_root / "pilot_validation.json"
    if gpu_validation_path.exists():
        gpu_validation = json.loads(gpu_validation_path.read_text())
        if not gpu_validation.get("valid"):
            raise SystemExit(
                f"GPU-side invariant validation failed: {gpu_validation_path}"
            )
    clients, events = load_raw(args.raw_root)
    events = [
        row
        for row in events
        if row.get("event") == "trace_error"
        or (
            all(
                field in row
                for field in ("server", "sweep", "B", "K", "repetition")
            )
            and row.get("phase") == "reuse"
        )
    ]
    if not clients:
        raise SystemExit(f"No client_measurements.jsonl files under {args.raw_root}")
    trials = trial_rows(clients, events)
    deadline_rows = request_layer_deadline_rows(clients, events)
    summary = summarize_trials(trials)
    write_csv(args.output / "point_summary.csv", summary)
    write_csv(args.output / "request_layer_deadlines.csv", deadline_rows)
    report = validation_report(clients, events, summary)
    (args.output / "validation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    transition_plots(summary, args.output / "big_small_big_transitions.png")
    transition_gap_plot(summary, args.output / "big_small_big_oracle_gap.png")
    for sweep in sorted(
        {row["sweep"] for row in summary if row["sweep"] != "big_small_big"}
    ):
        facet_lines(summary, sweep=sweep, metrics=[("hidden_fetch_fraction_median", "Hidden H2D fraction"), ("exposed_fetch_fraction_median", "Exposed H2D fraction")], output=args.output / f"{sweep}_interleaving.png", title="Compute/fetch interleaving versus reusable KV")
        facet_lines(summary, sweep=sweep, metrics=[("prefill_ms_median", "Admission-to-prefill completion (ms)"), ("logical_prefill_tokens_per_s_median", "Total prefilled tokens/s")], output=args.output / f"{sweep}_latency_throughput.png", title="Prefill performance")
        facet_lines(summary, sweep=sweep, metrics=[("oracle_prefill_latency_gap_pct_median", "Paired prefill-latency gap vs HBM Oracle (%)"), ("oracle_throughput_gap_pct_median", "Paired total-throughput gap vs HBM Oracle (%)")], output=args.output / f"{sweep}_oracle_gap.png", title="Distance from HBM Oracle")
        facet_lines(summary, sweep=sweep, metrics=[("stall_ms_median", "KV-arrival stall (ms)"), ("stall_pct", "Stall / prefill latency (%)")], output=args.output / f"{sweep}_critical_path_stall.png", title="Compute blocked on KV arrival")
        facet_lines(summary, sweep=sweep, metrics=[("mean_reserved_bytes_median", "Mean prefetched bytes"), ("p95_reserved_bytes_median", "P95 prefetched bytes"), ("peak_reserved_bytes_median", "Peak prefetched bytes"), ("reservation_byte_ms_median", "Reservation byte-ms"), ("early_resident_byte_ms_median", "Early-resident byte-ms")], output=args.output / f"{sweep}_read_pressure.png", title="Prefetch-buffer pressure")
        facet_lines(summary, sweep=sweep, metrics=[("mean_write_buffer_bytes_median", "Mean in-flight D2H bytes"), ("p95_write_buffer_bytes_median", "P95 in-flight D2H bytes"), ("peak_write_buffer_bytes_median", "Peak in-flight D2H bytes"), ("write_buffer_byte_ms_median", "Write-buffer byte-ms")], output=args.output / f"{sweep}_write_pressure.png", title="Write-buffer pressure")
        facet_lines(summary, sweep=sweep, metrics=[("compute_ms_median", "Layer compute sum (ms)"), ("fetch_ms_median", "H2D transfer sum (ms)")], output=args.output / f"{sweep}_compute_fetch.png", title="Compute and memory movement")
        facet_lines(summary, sweep=sweep, metrics=[("h2d_bytes_median", "H2D bytes"), ("useful_h2d_bytes_median", "Useful H2D bytes"), ("d2h_bytes_median", "D2H bytes"), ("traffic_amplification", "Traffic amplification")], output=args.output / f"{sweep}_traffic.png", title="Memory traffic")
        facet_lines(summary, sweep=sweep, metrics=[("unused_prefetch_bytes_median", "Unused-prefetch bytes"), ("reload_bytes_median", "Reload bytes"), ("reload_count_median", "Reloaded node-layers"), ("capacity_deferrals_median", "Capacity deferrals")], output=args.output / f"{sweep}_traffic_churn.png", title="Memory traffic churn")
        facet_lines(summary, sweep=sweep, metrics=[("effective_h2d_gbps_median", "Effective H2D bandwidth (GB/s)")], output=args.output / f"{sweep}_h2d_bandwidth.png", title="Effective DRAM-to-HBM bandwidth")
        facet_lines(summary, sweep=sweep, metrics=[("fetch_ms_median", "Transfer-kernel time (ms)"), ("controller_ms_median", "Controller submission time (ms)")], output=args.output / f"{sweep}_overhead.png", title="Prefetcher overhead")
        deadline_plot(summary, sweep, args.output / f"{sweep}_deadline_success.png")
        summary_table_images(summary, sweep, args.output)
        transfer_size_distribution_plot(events, sweep, args.output / f"{sweep}_transfer_size_distribution.png")
        layer_heatmap(events, sweep, args.output / f"{sweep}_layer_heatmap.png")
        timeline_plot(events, sweep, args.output / f"{sweep}_representative_timeline.png")
        read_occupancy_timeline(events, sweep, args.output / f"{sweep}_read_occupancy_timeline.png")
        write_occupancy_timeline(events, sweep, args.output / f"{sweep}_write_occupancy_timeline.png")
    print(f"Wrote {len(summary)} point summaries and figures to {args.output}")
    if not report["valid"]:
        raise SystemExit("Analysis completed, but validation failed; inspect validation.json")


if __name__ == "__main__":
    main()
