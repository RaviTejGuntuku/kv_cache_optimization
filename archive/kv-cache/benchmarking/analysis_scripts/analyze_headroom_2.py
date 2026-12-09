#!/usr/bin/env python3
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot synchronized Headroom Study 2 measurements")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "p10": _percentile(values, 0.10),
        "p90": _percentile(values, 0.90),
    }


def _compute_window_summary(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    workload_blocks = int(rows[0]["total_reusable_blocks"])
    result: dict[str, float | int] = {
        "samples": len(rows),
        "workload_blocks": workload_blocks,
    }
    metrics = {
        "compute_window_ms": [float(row["overlap_window_ms"]) for row in rows],
        "compute_window_us_per_block": [
            float(row["overlap_us_per_reusable_block"]) for row in rows
        ],
    }
    for name, values in metrics.items():
        result[f"{name}_mean"] = statistics.fmean(values)
        result[f"{name}_median"] = statistics.median(values)
        result[f"{name}_p10"] = _percentile(values, 0.10)
        result[f"{name}_p90"] = _percentile(values, 0.90)
        result[f"{name}_min"] = min(values)
        result[f"{name}_max"] = max(values)
    return result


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
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "figure.titlesize": 15,
            "figure.titleweight": "normal",
            "font.size": 10,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 5.5,
            "savefig.bbox": "tight",
        }
    )

    return plt


def _dma_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["direction"]), str(row["activity"]), int(row["blocks"]))].append(row)
    summary = []
    for (direction, activity, blocks), samples in sorted(grouped.items()):
        result: dict[str, Any] = {
            "direction": direction,
            "activity": activity,
            "blocks": blocks,
            "bytes": int(samples[0]["bytes"]),
            "samples": len(samples),
        }
        for field in ("copy_ms", "effective_gib_per_s", "blocks_per_second"):
            result.update(
                {
                    f"{field}_{name}": value
                    for name, value in _stats([float(row[field]) for row in samples]).items()
                }
            )
        if activity == "model_active":
            for field in (
                "control_model_ms",
                "treatment_model_ms",
                "overlap_window_ms",
                "copy_from_window_start_ms",
                "absolute_slowdown_ms",
                "slowdown_percent",
            ):
                result.update(
                    {
                        f"{field}_{name}": value
                        for name, value in _stats([float(row[field]) for row in samples]).items()
                    }
                )
            result["deadline_hit_rate"] = statistics.fmean(
                float(row["deadline_met"]) for row in samples
            )
        summary.append(result)
    return summary


def _bandwidth_knees(summary: list[dict[str, Any]]) -> dict[str, int]:
    knees = {}
    for direction in ("h2d", "d2h"):
        rows = [
            row
            for row in summary
            if row["direction"] == direction and row["activity"] == "model_active"
        ]
        maximum = max(float(row["effective_gib_per_s_median"]) for row in rows)
        knees[direction] = min(
            int(row["blocks"])
            for row in rows
            if float(row["effective_gib_per_s_median"]) >= 0.9 * maximum
        )
    return knees


def _plot_distribution(
    values: list[float],
    *,
    title: str,
    xlabel: str,
    output: Path,
) -> None:
    plt = _plot_backend()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    mean = statistics.fmean(values)
    median = statistics.median(values)
    p10 = _percentile(values, 0.10)
    p90 = _percentile(values, 0.90)
    ax.hist(values, bins=12, alpha=0.72, edgecolor="white")
    ax.axvspan(p10, p90, alpha=0.10, label=f"Middle 80%: {p10:.2f}-{p90:.2f}")
    ax.axvline(mean, linestyle="--", label=f"Mean: {mean:.2f}")
    ax.axvline(median, linestyle=":", label=f"Median: {median:.2f}")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Trials")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_compute_summary_table(
    summary: dict[str, float | int], output: Path
) -> None:
    plt = _plot_backend()
    rows = (
        ("Inter-layer compute window", "ms", "compute_window_ms"),
        ("Compute time per KV block (normalized)", "µs/block", "compute_window_us_per_block"),
    )
    columns = ("Metric", "Unit", "Mean", "Median", "10th pct.", "90th pct.", "Min", "Max")
    cell_text = []
    for label, unit, key in rows:
        cell_text.append(
            [
                label,
                unit,
                *[
                    f"{float(summary[f'{key}_{stat}']):,.3f}"
                    for stat in ("mean", "median", "p10", "p90", "min", "max")
                ],
            ]
        )

    fig, ax = plt.subplots(figsize=(12.0, 2.15))
    ax.axis("off")
    fig.suptitle("Headroom 2 compute-window summary", y=0.94)
    fig.text(
        0.5,
        0.72,
        f"{int(summary['samples'])} trials; fixed workload = "
        f"{int(summary['workload_blocks'])} reusable KV blocks",
        ha="center",
        fontsize=10,
    )
    table = ax.table(
        cellText=cell_text,
        colLabels=columns,
        cellLoc="right",
        colLoc="right",
        bbox=(0.0, 0.02, 1.0, 0.48),
        colWidths=(0.30, 0.09, 0.085, 0.085, 0.085, 0.085, 0.075, 0.075),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.8)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d1d5db")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#e5e7eb")
            cell.set_text_props(weight="bold")
        elif row % 2:
            cell.set_facecolor("#f8fafc")
        if column == 0:
            cell.set_text_props(ha="left")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_dma_metric(
    summary: list[dict[str, Any]],
    *,
    metric: str,
    ylabel: str,
    output: Path,
    scale: float = 1.0,
) -> None:
    plt = _plot_backend()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)
    for ax, direction in zip(axes, ("h2d", "d2h"), strict=True):
        for activity in ("idle", "model_active"):
            rows = sorted(
                [row for row in summary if row["direction"] == direction and row["activity"] == activity],
                key=lambda row: int(row["blocks"]),
            )
            x = [int(row["blocks"]) for row in rows]
            median = [float(row[f"{metric}_median"]) * scale for row in rows]
            lower = [float(row[f"{metric}_p10"]) * scale for row in rows]
            upper = [float(row[f"{metric}_p90"]) * scale for row in rows]
            ax.plot(
                x,
                median,
                marker="o",
                label="GPU idle" if activity == "idle" else "Model active",
            )
            ax.fill_between(x, lower, upper, alpha=0.18)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("KV blocks transferred at one layer (32 KiB/block)")
        ax.set_title("Host to GPU (H2D)" if direction == "h2d" else "GPU to host (D2H)")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set_ylabel(ylabel)
    title = (
        "DMA latency: GPU idle vs model active"
        if metric == "copy_ms"
        else "DMA bandwidth: GPU idle vs model active"
    )
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_compute_window_vs_dma(
    summary: list[dict[str, Any]],
    *,
    workload_blocks: int,
    output: Path,
) -> None:
    plt = _plot_backend()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    for ax, direction in zip(axes, ("h2d", "d2h"), strict=True):
        rows = sorted(
            [
                row
                for row in summary
                if row["direction"] == direction and row["activity"] == "model_active"
            ],
            key=lambda row: int(row["blocks"]),
        )
        x = [int(row["blocks"]) for row in rows]
        for field, label in (
            ("overlap_window_ms", "Available compute window"),
            ("copy_from_window_start_ms", "DMA completion from window start"),
        ):
            median = [float(row[f"{field}_median"]) for row in rows]
            lower = [float(row[f"{field}_p10"]) for row in rows]
            upper = [float(row[f"{field}_p90"]) for row in rows]
            ax.plot(x, median, marker="o", label=label)
            ax.fill_between(x, lower, upper, alpha=0.18)
        ax.axvline(
            workload_blocks,
            color="black",
            linestyle=":",
            label=f"Target workload: {workload_blocks} blocks",
        )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("KV blocks transferred at one layer (32 KiB/block)")
        ax.set_title("Host to GPU (H2D)" if direction == "h2d" else "GPU to host (D2H)")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].set_ylabel("Elapsed time (ms)")
    fig.suptitle("Can DMA finish inside the model's inter-layer compute window?")
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_deadline_success(
    summary: list[dict[str, Any]],
    *,
    workload_blocks: int,
    output: Path,
) -> None:
    plt = _plot_backend()
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for direction in ("h2d", "d2h"):
        rows = sorted(
            [
                row
                for row in summary
                if row["direction"] == direction and row["activity"] == "model_active"
            ],
            key=lambda row: int(row["blocks"]),
        )
        ax.plot(
            [int(row["blocks"]) for row in rows],
            [100.0 * float(row["deadline_hit_rate"]) for row in rows],
            marker="o",
            label=direction.upper(),
        )
    ax.axvline(
        workload_blocks,
        color="black",
        linestyle=":",
        label=f"Target workload: {workload_blocks} blocks",
    )
    ax.set_xscale("log", base=2)
    ax.set_ylim(-2, 102)
    ax.set_xlabel("KV blocks transferred at one layer (32 KiB/block)")
    ax.set_ylabel("Trials completed within compute window (%)")
    ax.set_title("DMA deadline success during model execution")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    validation = json.loads(
        (args.run_dir / "pilot_validation.json").read_text(encoding="utf-8")
    )
    if not validation.get("passed"):
        raise RuntimeError("GPU-side Headroom 2 validation did not pass")
    compute_rows = _read_jsonl(args.run_dir / "raw" / "compute_window.jsonl")
    dma_rows = _read_jsonl(args.run_dir / "raw" / "dma.jsonl")
    if not compute_rows or not dma_rows:
        raise RuntimeError("Raw Headroom 2 measurements are incomplete")
    if not all(row.get("copy_valid") for row in dma_rows):
        raise RuntimeError("At least one DMA content check failed")

    summary = _dma_summary(dma_rows)
    compute_summary = _compute_window_summary(compute_rows)
    knees = _bandwidth_knees(summary)
    with (args.output_dir / "dma_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = sorted({key for row in summary for key in row})
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)
    with (args.output_dir / "compute_window_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(compute_summary))
        writer.writeheader()
        writer.writerow(compute_summary)
    analysis = {
        "model": manifest["model"],
        "fixed_workload": {
            "batch_size": manifest["batch_size"],
            "reusable_blocks_per_conversation": manifest["reusable_blocks_per_conversation"],
            "total_reusable_blocks": manifest["total_reusable_blocks"],
            "active_query_tokens_in_measured_chunk": sorted(
                {int(row["active_query_tokens"]) for row in compute_rows}
            ),
        },
        "compute_window_metrics": compute_summary,
        "bandwidth_knee_blocks": knees,
    }
    (args.output_dir / "analysis_summary.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _plot_distribution(
        [float(row["overlap_us_per_reusable_block"]) for row in compute_rows],
        title="Normalized compute time per KV block",
        xlabel="Inter-layer compute window ÷ 810 blocks (µs/block)",
        output=args.output_dir / "compute_time_per_kv_block_distribution.png",
    )
    _plot_compute_summary_table(
        compute_summary,
        args.output_dir / "compute_window_numerical_summary.png",
    )
    _plot_dma_metric(
        summary,
        metric="copy_ms",
        ylabel="DMA completion time (ms)",
        output=args.output_dir / "dma_latency_vs_blocks.png",
    )
    _plot_dma_metric(
        summary,
        metric="effective_gib_per_s",
        ylabel="Effective bandwidth (GiB/s)",
        output=args.output_dir / "dma_bandwidth_vs_blocks.png",
    )
    _plot_compute_window_vs_dma(
        summary,
        workload_blocks=int(manifest["total_reusable_blocks"]),
        output=args.output_dir / "compute_window_vs_dma_time.png",
    )
    _plot_deadline_success(
        summary,
        workload_blocks=int(manifest["total_reusable_blocks"]),
        output=args.output_dir / "deadline_success_vs_blocks.png",
    )
    for obsolete_name in (
        "compute_overlap_per_reused_block_ecdf.png",
        "effective_layer_compute_rate_ecdf.png",
        "model_interference_vs_blocks.png",
        "required_block_delivery_rate_ecdf.png",
    ):
        (args.output_dir / obsolete_name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
