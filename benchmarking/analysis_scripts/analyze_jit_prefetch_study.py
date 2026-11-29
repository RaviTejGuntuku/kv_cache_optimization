from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt

from benchmarking.asap_prefetch.accounting import causally_order_read_events
from benchmarking.asap_prefetch.raw import load_raw, read_jsonl
from benchmarking.setup.validate_asap_prefetch_results import trial_key
from benchmarking.setup.validate_jit_prefetch_results import JIT_SERVERS


COLORS = {
    "hbm_oracle": "#202020",
    "instrumented_sglang_hicache": "#4C78A8",
    "jit_sglang_hicache": "#59A14F",
}
LABELS = {
    "hbm_oracle": "HBM oracle",
    "instrumented_sglang_hicache": "HiCache",
    "jit_sglang_hicache": "JIT",
}


def quantile(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _unique_event(rows: list[dict], event_name: str) -> dict:
    selected = {
        int(row["timestamp_ns"]): row
        for row in rows
        if row.get("event") == event_name
    }
    if len(selected) != 1:
        raise ValueError(f"expected one {event_name}, observed {len(selected)}")
    return next(iter(selected.values()))


def trial_rows(root: Path) -> list[dict[str, Any]]:
    clients, events = load_raw(root / "evaluation" / "raw")
    clients = [row for row in clients if row.get("retained", True)]
    events_by_trial: dict[tuple, list[dict]] = defaultdict(list)
    for event in events:
        if all(
            field in event
            for field in ("server", "sweep", "B", "K", "repetition")
        ):
            events_by_trial[trial_key(event)].append(event)

    output = []
    for client in clients:
        identity = trial_key(client)
        rows = events_by_trial[identity]
        admitted = _unique_event(rows, "prefill_admitted")
        forward = _unique_event(rows, "prefill_forward")
        workload = _unique_event(rows, "prefill_workload")
        latency_ms = (
            int(forward["end_timestamp_ns"]) - int(admitted["timestamp_ns"])
        ) / 1_000_000
        computed_tokens = sum(
            int(value) for value in workload["computed_tokens_per_request"]
        )
        logical_tokens = sum(
            int(value) for value in workload["logical_tokens_per_request"]
        )
        reused_tokens = sum(
            int(value) for value in workload["reused_tokens_per_request"]
        )
        reusable_tokens = int(client["B"]) * int(client["K"]) * 16
        reused_per_request = [
            int(value) for value in workload["reused_tokens_per_request"]
        ]
        output.append(
            {
                "server": client["server"],
                "sweep": client["sweep"],
                "B": int(client["B"]),
                "K": int(client["K"]),
                "sequence_position": client.get("sequence_position"),
                "repetition": int(client["repetition"]),
                "prefill_ms": latency_ms,
                "computed_tokens": computed_tokens,
                "reused_tokens": reused_tokens,
                "logical_tokens": logical_tokens,
                "reusable_tokens": reusable_tokens,
                "preloaded_fraction": reused_tokens / reusable_tokens,
                "fully_preloaded_requests": sum(
                    value >= int(client["K"]) * 16
                    for value in reused_per_request
                ),
                "fresh_tokens_per_s": computed_tokens / (latency_ms / 1000),
                "logical_tokens_per_s": logical_tokens / (latency_ms / 1000),
            }
        )
    return output


def summarize_trials(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[
            (
                row["server"],
                row["sweep"],
                row["B"],
                row["K"],
                row["sequence_position"],
            )
        ].append(row)
    output = []
    for identity, trials in sorted(groups.items(), key=str):
        server, sweep, batch_size, k, position = identity
        latencies = [float(row["prefill_ms"]) for row in trials]
        throughputs = [float(row["fresh_tokens_per_s"]) for row in trials]
        logical_rates = [float(row["logical_tokens_per_s"]) for row in trials]
        output.append(
            {
                "server": server,
                "sweep": sweep,
                "B": batch_size,
                "K": k,
                "sequence_position": position,
                "trials": len(trials),
                "prefill_ms_p50": statistics.median(latencies),
                "prefill_ms_p90": quantile(latencies, 0.90),
                "fresh_tokens_per_s_p50": statistics.median(throughputs),
                "logical_tokens_per_s_p50": statistics.median(logical_rates),
                "computed_tokens_p50": statistics.median(
                    [int(row["computed_tokens"]) for row in trials]
                ),
                "preloaded_fraction_p50": statistics.median(
                    [float(row["preloaded_fraction"]) for row in trials]
                ),
            }
        )
    return output


def paired_gaps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    points: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        identity = (
            row["sweep"],
            row["B"],
            row["K"],
            row["sequence_position"],
            row["repetition"],
        )
        points[identity][row["server"]] = row
    output = []
    for identity, variants in sorted(points.items(), key=str):
        if set(variants) != set(JIT_SERVERS):
            continue
        oracle = variants["hbm_oracle"]
        stock = variants["instrumented_sglang_hicache"]
        jit = variants["jit_sglang_hicache"]
        output.append(
            {
                "sweep": identity[0],
                "B": identity[1],
                "K": identity[2],
                "sequence_position": identity[3],
                "repetition": identity[4],
                "jit_latency_improvement_ms": stock["prefill_ms"] - jit["prefill_ms"],
                "jit_latency_improvement_fraction": 1
                - jit["prefill_ms"] / stock["prefill_ms"],
                "hicache_oracle_gap_ms": stock["prefill_ms"] - oracle["prefill_ms"],
                "jit_oracle_gap_ms": jit["prefill_ms"] - oracle["prefill_ms"],
                "jit_throughput_improvement_fraction": (
                    jit["fresh_tokens_per_s"] / stock["fresh_tokens_per_s"] - 1
                ),
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def performance_plot(summary: list[dict[str, Any]], output: Path) -> None:
    rows = [row for row in summary if row["sweep"] == "monotonic"]
    batch_sizes = sorted({int(row["B"]) for row in rows})
    fig, axes = plt.subplots(
        len(batch_sizes), 2, figsize=(11, 3.4 * len(batch_sizes)), squeeze=False
    )
    for row_index, batch_size in enumerate(batch_sizes):
        for server in JIT_SERVERS:
            points = sorted(
                [
                    row
                    for row in rows
                    if row["B"] == batch_size and row["server"] == server
                ],
                key=lambda row: row["K"],
            )
            axes[row_index][0].plot(
                [row["K"] for row in points],
                [row["prefill_ms_p50"] for row in points],
                marker="o",
                color=COLORS[server],
                label=LABELS[server],
            )
            axes[row_index][1].plot(
                [row["K"] for row in points],
                [row["fresh_tokens_per_s_p50"] for row in points],
                marker="o",
                color=COLORS[server],
                label=LABELS[server],
            )
        axes[row_index][0].set_ylabel(f"B={batch_size}\nPrefill latency (ms)")
        axes[row_index][1].set_ylabel("Fresh computed tokens/s")
        for axis in axes[row_index]:
            axis.set_xscale("log", base=2)
            axis.set_xlabel("Reusable KV blocks/request (K)")
            axis.grid(alpha=0.25)
    axes[0][1].legend()
    fig.suptitle("Two-hour JIT prefetch headroom study")
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def transition_plot(summary: list[dict[str, Any]], output: Path) -> None:
    rows = [row for row in summary if row["sweep"] == "big_small_big"]
    if not rows:
        return
    fig, axis = plt.subplots(figsize=(8.5, 4.2))
    for server in JIT_SERVERS:
        points = sorted(
            [row for row in rows if row["server"] == server],
            key=lambda row: int(row["sequence_position"]),
        )
        axis.plot(
            [int(row["sequence_position"]) for row in points],
            [row["prefill_ms_p50"] for row in points],
            marker="o",
            color=COLORS[server],
            label=LABELS[server],
        )
    labels = [
        f"{int(row['sequence_position'])}: K={int(row['K'])}"
        for row in sorted(
            {int(row["sequence_position"]): row for row in rows}.values(),
            key=lambda row: int(row["sequence_position"]),
        )
    ]
    axis.set_xticks(range(len(labels)), labels)
    axis.set_ylabel("Median prefill latency (ms)")
    axis.set_xlabel("Transition position")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def jit_policy_summary(root: Path) -> dict[str, Any]:
    rows = []
    for path in (root / "evaluation" / "raw").glob(
        "jit_sglang_hicache__b*/server_events.jsonl"
    ):
        rows.extend(read_jsonl(path))
    dispatches = [row for row in rows if row.get("event") == "jit_prefetch_dispatch"]
    completions = [row for row in rows if row.get("event") == "jit_prefetch_complete"]
    needs = [row for row in rows if row.get("event") == "jit_need_observation"]
    evictions = [row for row in rows if row.get("event") == "jit_eviction_decision"]
    read_rows = [row for row in rows if row.get("event") == "read_buffer_delta"]
    occupancy = 0
    peak_occupancy = 0
    for row in causally_order_read_events(read_rows):
        occupancy += int(row.get("delta_bytes", 0))
        peak_occupancy = max(peak_occupancy, occupancy)
    duration_errors = [
        float(row["actual_duration_ms"]) - float(row["offline_prediction_ms"])
        for row in completions
        if "actual_duration_ms" in row and "offline_prediction_ms" in row
    ]
    requested_tokens = sum(int(row.get("requested_tokens", 0)) for row in completions)
    published_tokens = sum(int(row.get("published_tokens", 0)) for row in completions)
    return {
        "dispatch_count": len(dispatches),
        "completion_count": len(completions),
        "need_observation_count": len(needs),
        "orphaned_completion_count": sum(bool(row.get("orphaned")) for row in completions),
        "requested_tokens": requested_tokens,
        "published_tokens": published_tokens,
        "published_fraction": (
            published_tokens / requested_tokens if requested_tokens else None
        ),
        "flush_reasons": {
            reason: sum(row.get("flush_reason") == reason for row in dispatches)
            for reason in sorted({str(row.get("flush_reason")) for row in dispatches})
        },
        "safe_slack_ms_p50": (
            statistics.median(float(row["safe_slack_ns"]) / 1_000_000 for row in dispatches)
            if dispatches
            else None
        ),
        "duration_error_ms_p50": (
            statistics.median(duration_errors) if duration_errors else None
        ),
        "duration_abs_error_ms_p90": (
            quantile([abs(value) for value in duration_errors], 0.90)
            if duration_errors
            else None
        ),
        "peak_read_buffer_bytes": peak_occupancy,
        "final_read_buffer_bytes": occupancy,
        "evicted_tokens": sum(int(row.get("evicted_tokens", 0)) for row in evictions),
        "active_candidates_skipped": sum(
            int(row.get("active_candidates_skipped", 0)) for row in evictions
        ),
    }


def prediction_plot(root: Path, output: Path) -> None:
    completions = []
    for path in (root / "evaluation" / "raw").glob(
        "jit_sglang_hicache__b*/server_events.jsonl"
    ):
        completions.extend(
            row
            for row in read_jsonl(path)
            if row.get("event") == "jit_prefetch_complete"
            and "actual_duration_ms" in row
            and "offline_prediction_ms" in row
        )
    if not completions:
        return
    predicted = [float(row["offline_prediction_ms"]) for row in completions]
    actual = [float(row["actual_duration_ms"]) for row in completions]
    limit = max(predicted + actual)
    fig, axis = plt.subplots(figsize=(5.2, 5.0))
    axis.scatter(predicted, actual, alpha=0.65, color=COLORS["jit_sglang_hicache"])
    axis.plot([0, limit], [0, limit], linestyle="--", color="#64748b")
    axis.set_xlabel("Offline predicted transfer duration (ms)")
    axis.set_ylabel("Actual transfer duration (ms)")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the JIT headroom study.")
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run_root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    trials = trial_rows(args.run_root)
    summary = summarize_trials(trials)
    gaps = paired_gaps(trials)
    policy = jit_policy_summary(args.run_root)
    write_csv(output / "trial_metrics.csv", trials)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_gaps.csv", gaps)
    (output / "summary.json").write_text(
        json.dumps(
            {
                "trials": trials,
                "summary": summary,
                "paired_gaps": gaps,
                "jit_policy": policy,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    performance_plot(summary, output / "prefill_performance.png")
    transition_plot(summary, output / "transition_latency.png")
    prediction_plot(args.run_root, output / "transfer_prediction_accuracy.png")
    print(f"Wrote JIT analysis to {output}", flush=True)


if __name__ == "__main__":
    main()
