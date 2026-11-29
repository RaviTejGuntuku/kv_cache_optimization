#!/usr/bin/env python3
"""Analyze the K-dependent Headroom Study 2 extension."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


REGIMES = ("fresh", "reused")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Headroom 2 extension results")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("Cannot summarize an empty sample")
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "p10": _percentile(values, 0.10),
        "p90": _percentile(values, 0.90),
    }


def _wilson_interval(successes: int, samples: int, z: float = 1.96) -> tuple[float, float]:
    if samples <= 0:
        raise ValueError("Cannot compute an interval without samples")
    proportion = successes / samples
    denominator = 1.0 + z * z / samples
    center = (proportion + z * z / (2.0 * samples)) / denominator
    radius = (
        z
        * (
            proportion * (1.0 - proportion) / samples
            + z * z / (4.0 * samples * samples)
        )
        ** 0.5
        / denominator
    )
    return center - radius, center + radius


def _long_summary(
    compute_rows: list[dict[str, Any]], h2d_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row in compute_rows:
        groups[(str(row["regime"]), "compute_window_ms", int(row["k_blocks"]))].append(
            float(row["overlap_window_ms"])
        )
    for row in h2d_rows:
        if row["activity"] == "idle":
            groups[("idle", "h2d_completion_ms", int(row["k_blocks"]))].append(
                float(row["copy_ms"])
            )
        else:
            groups[(str(row["regime"]), "h2d_completion_ms", int(row["k_blocks"]))].append(
                float(row["h2d_completion_from_window_start_ms"])
            )
    result = []
    for (regime, metric, k), values in sorted(groups.items(), key=lambda item: (item[0][2], item[0][0], item[0][1])):
        result.append(
            {
                "regime": regime,
                "metric": metric,
                "k_blocks": k,
                "samples": len(values),
                **_stats(values),
            }
        )
    return result


def _policy_rows(h2d_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in h2d_rows:
        if row["activity"] == "model_active":
            groups[(str(row["regime"]), int(row["k_blocks"]))].append(row)
    result = []
    fields = (
        "control_compute_window_ms",
        "h2d_completion_from_window_start_ms",
        "prefetch_slack_ms",
        "exposed_dma_stall_ms",
        "hidden_time_fraction",
        "compute_inflation_percent",
    )
    for (regime, k), rows in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        deadline_successes = sum(bool(row["deadline_met"]) for row in rows)
        deadline_low, deadline_high = _wilson_interval(deadline_successes, len(rows))
        summary: dict[str, Any] = {
            "regime": regime,
            "k_blocks": k,
            "temporary_hbm_bytes": int(rows[0]["bytes"]),
            "samples": len(rows),
            "deadline_success": deadline_successes / len(rows),
            "deadline_success_ci95_low": deadline_low,
            "deadline_success_ci95_high": deadline_high,
        }
        for field in fields:
            stats = _stats([float(row[field]) for row in rows])
            for statistic, value in stats.items():
                summary[f"{field}_{statistic}"] = value
        result.append(summary)
    return result


def _prefetch_limits(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    limits: dict[str, dict[str, int]] = {}
    for regime in REGIMES:
        candidates = [row for row in rows if row["regime"] == regime]
        typical = [
            int(row["k_blocks"])
            for row in candidates
            if float(row["deadline_success"]) >= 0.50
            and float(row["compute_inflation_percent_median"]) <= 2.0
        ]
        conservative = [
            int(row["k_blocks"])
            for row in candidates
            if float(row["deadline_success"]) >= 0.95
            and float(row["compute_inflation_percent_p90"]) <= 2.0
        ]
        limits[regime] = {
            "typical_k": max(typical, default=0),
            "conservative_k": max(conservative, default=0),
        }
    return limits


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_backend():
    cache = Path(tempfile.gettempdir()) / "kv-cache-matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "normal",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "figure.titlesize": 15,
            "font.size": 9.5,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "savefig.bbox": "tight",
        }
    )
    return plt


def _series(summary: list[dict[str, Any]], regime: str, metric: str) -> list[dict[str, Any]]:
    return sorted(
        [row for row in summary if row["regime"] == regime and row["metric"] == metric],
        key=lambda row: int(row["k_blocks"]),
    )


def _plot_time(summary: list[dict[str, Any]], output: Path) -> None:
    plt = _plot_backend()
    colors = {"compute": "#2563eb", "h2d": "#dc2626", "idle": "#64748b"}
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharex=True, sharey=True)
    idle = _series(summary, "idle", "h2d_completion_ms")
    for ax, regime in zip(axes, REGIMES, strict=True):
        for rows, label, color in (
            (_series(summary, regime, "compute_window_ms"), "Layer 14→15 compute window", colors["compute"]),
            (_series(summary, regime, "h2d_completion_ms"), "Concurrent DRAM→HBM completion", colors["h2d"]),
            (idle, "DRAM→HBM, GPU idle", colors["idle"]),
        ):
            x = [int(row["k_blocks"]) for row in rows]
            y = [float(row["median"]) for row in rows]
            alpha = 0.7 if rows is idle else 1.0
            ax.errorbar(
                x,
                y,
                yerr=(
                    [float(row["median"]) - float(row["p10"]) for row in rows],
                    [float(row["p90"]) - float(row["median"]) for row in rows],
                ),
                marker="o",
                label=label,
                color=color,
                alpha=alpha,
                capsize=2.5,
                elinewidth=1.0,
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Logical KV blocks, K (16 tokens/block)")
        ax.set_title(
            "Fresh KV: K active blocks" if regime == "fresh" else "Reused KV: K cached blocks + 1 active block"
        )
        ax.grid(alpha=0.24)
    axes[0].set_ylabel("Elapsed time (ms)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Layer compute opportunity versus one-layer KV transfer cost\nMedian with p10–p90 whiskers")
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_feasibility(
    rows: list[dict[str, Any]], limits: dict[str, dict[str, int]], output: Path
) -> None:
    plt = _plot_backend()
    colors = {"fresh": "#2563eb", "reused": "#d97706"}
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), sharex=True)
    configurations = (
        ("prefetch_slack_ms_median", "Time remaining before layer 15 attention (ms)", 0.0),
        ("deadline_success", "H2D completed before layer 15 attention (%)", None),
        ("compute_inflation_percent_median", "Layer-window slowdown with concurrent H2D (%)", 2.0),
    )
    for ax, (field, ylabel, reference) in zip(axes, configurations, strict=True):
        for regime in REGIMES:
            samples = sorted([row for row in rows if row["regime"] == regime], key=lambda row: int(row["k_blocks"]))
            scale = 100.0 if field == "deadline_success" else 1.0
            values = [float(row[field]) * scale for row in samples]
            if field == "deadline_success":
                low_field = "deadline_success_ci95_low"
                high_field = "deadline_success_ci95_high"
            else:
                prefix = field.removesuffix("_median")
                low_field = f"{prefix}_p10"
                high_field = f"{prefix}_p90"
            ax.errorbar(
                [int(row["k_blocks"]) for row in samples],
                values,
                yerr=(
                    [value - float(row[low_field]) * scale for value, row in zip(values, samples, strict=True)],
                    [float(row[high_field]) * scale - value for value, row in zip(values, samples, strict=True)],
                ),
                marker="o",
                label=regime.capitalize(),
                color=colors[regime],
                capsize=2.5,
                elinewidth=1.0,
            )
        if reference is not None:
            ax.axhline(reference, color="#475569", linestyle=":" if reference == 0 else "--", linewidth=1.2)
        for regime in REGIMES:
            typical = limits[regime]["typical_k"]
            conservative = limits[regime]["conservative_k"]
            if typical:
                ax.axvline(typical, color=colors[regime], linestyle=":", alpha=0.35)
            if conservative:
                ax.axvline(conservative, color=colors[regime], linestyle="--", alpha=0.35)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Logical KV blocks, K")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.24)
    axes[1].set_ylim(-2, 102)
    axes[2].axhline(2.0, color="#475569", linestyle="--", linewidth=1.2, label="2% policy tolerance")
    handles, labels = axes[0].get_legend_handles_labels()
    limit_text = "; ".join(
        f"{regime}: typical K={limits[regime]['typical_k']}, conservative K={limits[regime]['conservative_k']}"
        for regime in REGIMES
    )
    fig.suptitle("Can one-layer KV movement finish on time without slowing compute?")
    fig.text(
        0.5,
        0.04,
        "Whiskers: p10–p90 for timing/slowdown; 95% Wilson interval for deadline success",
        ha="center",
        fontsize=9,
    )
    fig.text(0.5, 0.01, limit_text, ha="center", fontsize=9)
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.91))
    fig.tight_layout(rect=(0, 0.06, 1, 0.88))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = (args.output_dir or run_dir / "analysis").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = json.loads((run_dir / "pilot_validation.json").read_text(encoding="utf-8"))
    if not validation.get("passed"):
        raise RuntimeError("Refusing to analyze a run whose measurement invariants failed")
    compute_rows = _read_jsonl(run_dir / "raw" / "compute_vs_k.jsonl")
    h2d_rows = _read_jsonl(run_dir / "raw" / "h2d_vs_k.jsonl")
    summary = _long_summary(compute_rows, h2d_rows)
    policy = _policy_rows(h2d_rows)
    limits = _prefetch_limits(policy)
    _write_csv(output_dir / "compute_h2d_vs_k.csv", summary)
    _write_csv(output_dir / "mfu_prefetch_policy_table.csv", policy)
    _plot_time(summary, output_dir / "compute_and_h2d_time_vs_k.png")
    _plot_feasibility(policy, limits, output_dir / "overlap_feasibility_vs_k.png")
    (output_dir / "prefetch_limits.json").write_text(
        json.dumps(limits, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
