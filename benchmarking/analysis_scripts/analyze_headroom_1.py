#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and plot synchronized Headroom 1 data")
    parser.add_argument("--run-dir", action="append", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _plot_backend():
    import os

    plot_cache = Path(tempfile.gettempdir()) / "kv-cache-matplotlib"
    plot_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(plot_cache))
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


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot compute a percentile of no values")
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _aggregate(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "p95": _percentile(values, 0.95),
    }


def _validate_identical_transcripts(request_rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[int, int, int, str], dict[str, tuple[str, str]]] = defaultdict(dict)
    for row in request_rows:
        if not row.get("measured", True):
            continue
        key = (
            int(row["batch_size"]),
            int(row["repetition"]),
            int(row["turn"]),
            str(row["conversation_id"]),
        )
        grouped[key][str(row["condition"])] = (
            str(row["prompt_token_sha256"]),
            str(row["output_token_sha256"]),
        )
    mismatches = [
        {"key": key, "conditions": values}
        for key, values in grouped.items()
        if set(values) != {"lmcache", "hbm_oracle"}
        or values["lmcache"] != values["hbm_oracle"]
    ]
    return {
        "name": "conditions_replay_identical_tokens",
        "required": False,
        "observed_pairs": len(grouped),
        "mismatches": mismatches[:20],
        "passed": not mismatches,
    }


def _validate_structural_equivalence(request_rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[int, int, int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    cohort_blocks: dict[tuple[str, int, int, int], list[tuple[int, ...]]] = defaultdict(list)
    mismatches = []
    fields = (
        "prompt_tokens",
        "output_tokens",
        "new_input_tokens",
        "reusable_tokens",
        "reusable_blocks",
    )
    for row in request_rows:
        if not row.get("measured", True):
            continue
        key = (
            int(row["batch_size"]),
            int(row["repetition"]),
            int(row["turn"]),
            str(row["conversation_id"]),
        )
        grouped[key][str(row["condition"])] = row
        cohort_key = (
            str(row["condition"]),
            int(row["batch_size"]),
            int(row["repetition"]),
            int(row["turn"]),
        )
        cohort_blocks[cohort_key].append(tuple(int(token) for token in row["first_kv_block"]))

    for key, conditions in grouped.items():
        if set(conditions) != {"lmcache", "hbm_oracle"}:
            mismatches.append({"key": key, "reason": "missing paired condition"})
            continue
        lmcache = conditions["lmcache"]
        oracle = conditions["hbm_oracle"]
        unequal_fields = [field for field in fields if lmcache[field] != oracle[field]]
        if unequal_fields:
            mismatches.append({"key": key, "reason": "unequal shapes", "fields": unequal_fields})
        for condition, row in conditions.items():
            if int(row["output_tokens"]) != int(row["prompt_tokens"]):
                mismatches.append(
                    {
                        "key": key,
                        "condition": condition,
                        "reason": "total prefill/decode length mismatch",
                    }
                )
        if lmcache["first_kv_block"] != oracle["first_kv_block"]:
            mismatches.append({"key": key, "reason": "condition first-block mismatch"})

    for key, blocks in cohort_blocks.items():
        if len(blocks) != len(set(blocks)):
            mismatches.append({"key": key, "reason": "intra-batch first-block reuse"})

    return {
        "name": "conditions_preserve_workload_structure",
        "observed_pairs": len(grouped),
        "mismatches": mismatches[:20],
        "passed": not mismatches,
    }


def _validate_reuse_coverage(request_rows: list[dict[str, Any]]) -> dict[str, Any]:
    violations = []
    for row in request_rows:
        if not row.get("measured", True):
            continue
        reusable_tokens = int(row["reusable_tokens"])
        cached_tokens = int(row["num_cached_tokens"])
        if int(row["turn"]) == 1:
            if cached_tokens != 0:
                violations.append({"row": row, "reason": "turn-one cache hit"})
            continue

        required_tokens = max(0, reusable_tokens - 16)
        condition = str(row["condition"])
        if condition == "lmcache":
            timing_materialized_tokens = sum(
                int(record.get("oracle_hbm_materialized_tokens", 0) or 0)
                for record in row.get("lmcache_headroom_timing_records", [])
            )
            dram_tokens = max(
                int(row.get("lmcache_materialized_tokens") or 0),
                int(row.get("dram_hit_tokens") or 0),
                timing_materialized_tokens,
            )
            passed = dram_tokens >= required_tokens and cached_tokens <= reusable_tokens
            observed = dram_tokens
        else:
            hbm_tokens = int(row.get("hbm_hit_tokens") or 0)
            passed = hbm_tokens >= required_tokens and cached_tokens <= reusable_tokens
            observed = hbm_tokens
        if not passed:
            violations.append(
                {
                    "condition": condition,
                    "batch_size": int(row["batch_size"]),
                    "repetition": int(row["repetition"]),
                    "turn": int(row["turn"]),
                    "conversation_id": str(row["conversation_id"]),
                    "required_tokens": required_tokens,
                    "observed_tokens": observed,
                }
            )
    return {
        "name": "conditions_realize_intended_reuse",
        "violations": violations[:20],
        "passed": not violations,
    }


def _paired_rows(cohort_rows: list[dict[str, Any]]) -> list[tuple[dict, dict]]:
    grouped: dict[tuple[int, int, int], dict[str, dict]] = defaultdict(dict)
    for row in cohort_rows:
        if row.get("measured", True):
            grouped[(int(row["batch_size"]), int(row["turn"]), int(row["repetition"]))][
                str(row["condition"])
            ] = row
    missing = [key for key, values in grouped.items() if set(values) != {"lmcache", "hbm_oracle"}]
    if missing:
        raise RuntimeError(f"Missing paired conditions for {missing[:10]}")
    return [(values["lmcache"], values["hbm_oracle"]) for values in grouped.values()]


def _oracle_noise_checks(pairs: list[tuple[dict, dict]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[tuple[dict, dict]]] = defaultdict(list)
    for lmcache, oracle in pairs:
        grouped[(int(lmcache["batch_size"]), int(lmcache["turn"]))].append((lmcache, oracle))
    checks = []
    for (batch_size, turn), rows in sorted(grouped.items()):
        differences = [
            float(lmcache["end_to_end_prefill_makespan_ms"])
            - float(oracle["end_to_end_prefill_makespan_ms"])
            for lmcache, oracle in rows
        ]
        median_difference = statistics.median(differences)
        checks.append(
            {
                "name": "oracle_strictly_outperforms_lmcache",
                "batch_size": batch_size,
                "turn": turn,
                "observed_median_lmcache_minus_oracle_ms": median_difference,
                "observed_min_lmcache_minus_oracle_ms": min(differences),
                "tolerance_ms": 0.0,
                "passed": all(difference > 0.0 for difference in differences),
            }
        )
    return checks


def _summary_rows(
    pairs: list[tuple[dict, dict]],
    request_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[tuple[dict, dict]]] = defaultdict(list)
    for lmcache, oracle in pairs:
        grouped[(int(lmcache["batch_size"]), int(lmcache["turn"]))].append((lmcache, oracle))
    rows = []
    for (batch_size, turn), samples in sorted(grouped.items()):
        reusable_blocks = int(samples[0][0]["reusable_blocks_per_conversation"])
        lmcache_prefill = [float(item[0]["end_to_end_prefill_makespan_ms"]) for item in samples]
        oracle_prefill = [float(item[1]["end_to_end_prefill_makespan_ms"]) for item in samples]
        lmcache_engine_prefill = [float(item[0]["engine_prefill_makespan_ms"]) for item in samples]
        oracle_engine_prefill = [float(item[1]["engine_prefill_makespan_ms"]) for item in samples]
        lmcache_decode = [float(item[0]["whole_batch_decode_ms"]) for item in samples]
        oracle_decode = [float(item[1]["whole_batch_decode_ms"]) for item in samples]
        headroom = [left - right for left, right in zip(lmcache_prefill, oracle_prefill, strict=True)]
        median_lmcache = statistics.median(lmcache_prefill)
        median_oracle = statistics.median(oracle_prefill)
        median_decode = statistics.median(lmcache_decode)
        throughput_by_condition = {
            condition: [
                float(cohort["batch_size"]) * float(cohort["output_tokens"])
                / ((float(cohort["end_to_end_prefill_makespan_ms"]) + float(cohort["whole_batch_decode_ms"])) / 1000.0)
                for cohort in (item[index] for item in samples)
            ]
            for index, condition in enumerate(("lmcache", "hbm_oracle"))
        }
        throughput_stats = {
            condition: _aggregate(values)
            for condition, values in throughput_by_condition.items()
        }
        summary = {
            "batch_size": batch_size,
            "turn": turn,
            "reusable_blocks_per_conversation": reusable_blocks,
            "lmcache_prefill_ms_median": median_lmcache,
            "oracle_prefill_ms_median": median_oracle,
            "lmcache_engine_prefill_ms_median": statistics.median(lmcache_engine_prefill),
            "oracle_engine_prefill_ms_median": statistics.median(oracle_engine_prefill),
            "decode_ms_median": median_decode,
            "hbm_oracle_decode_ms_median": statistics.median(oracle_decode),
            "prefill_share": median_lmcache / (median_lmcache + median_decode),
            "oracle_headroom_ms_median": statistics.median(headroom),
            "oracle_headroom_percent": (
                (median_lmcache - median_oracle) / median_lmcache * 100.0
                if median_lmcache
                else 0.0
            ),
            **{
                f"{condition}_output_throughput_toks_per_s_{stat}": value
                for condition, stats in throughput_stats.items()
                for stat, value in stats.items()
            },
        }
        lmcache_throughput = throughput_stats["lmcache"]["median"]
        oracle_throughput = throughput_stats["hbm_oracle"]["median"]
        summary["oracle_output_throughput_gain_percent"] = (
            (oracle_throughput - lmcache_throughput) / lmcache_throughput * 100.0
            if lmcache_throughput
            else 0.0
        )
        if request_rows is not None:
            fulfillment_means = {}
            for condition in ("lmcache", "hbm_oracle"):
                condition_rows = [
                    row
                    for row in request_rows
                    if row.get("measured", True)
                    and str(row["condition"]) == condition
                    and int(row["batch_size"]) == batch_size
                    and int(row["turn"]) == turn
                ]
                prefill_latencies = [
                    (float(row["headroom_scheduler_first_token_ts"]) - float(row["batch_release_ts"]))
                    * 1000.0
                    for row in condition_rows
                ]
                fulfillment_latencies = [
                    (float(row["headroom_scheduler_last_token_ts"]) - float(row["batch_release_ts"]))
                    * 1000.0
                    for row in condition_rows
                ]
                decode_latencies = [
                    (
                        float(row["headroom_scheduler_last_token_ts"])
                        - float(row["headroom_scheduler_first_token_ts"])
                    )
                    * 1000.0
                    for row in condition_rows
                ]
                summary[f"{condition}_per_request_prefill_ms_mean"] = statistics.fmean(prefill_latencies)
                summary[f"{condition}_per_request_prefill_ms_p95"] = _percentile(prefill_latencies, 0.95)
                summary[f"{condition}_per_request_decode_ms_mean"] = statistics.fmean(decode_latencies)
                summary[f"{condition}_per_request_decode_ms_p95"] = _percentile(decode_latencies, 0.95)
                summary[f"{condition}_request_fulfillment_ms_mean"] = statistics.fmean(fulfillment_latencies)
                summary[f"{condition}_request_fulfillment_ms_p95"] = _percentile(fulfillment_latencies, 0.95)
                fulfillment_means[condition] = statistics.fmean(fulfillment_latencies)
            lmcache_fulfillment = fulfillment_means["lmcache"]
            oracle_fulfillment = fulfillment_means["hbm_oracle"]
            summary["oracle_request_time_savings_ms"] = lmcache_fulfillment - oracle_fulfillment
            summary["oracle_request_time_savings_percent"] = (
                (lmcache_fulfillment - oracle_fulfillment) / lmcache_fulfillment * 100.0
                if lmcache_fulfillment
                else 0.0
            )
        rows.append(summary)
    return rows


def _plot_request_outcomes(summary_rows: list[dict[str, Any]], output: Path) -> None:
    plt = _plot_backend()
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), sharex=True)
    batch_sizes = sorted({int(row["batch_size"]) for row in summary_rows})
    colors = dict(
        zip(
            batch_sizes,
            plt.cm.viridis(
                [index / max(1, len(batch_sizes) - 1) for index in range(len(batch_sizes))]
            ),
            strict=True,
        )
    )
    for batch_size in batch_sizes:
        rows = sorted(
            (row for row in summary_rows if int(row["batch_size"]) == batch_size),
            key=lambda row: int(row["reusable_blocks_per_conversation"]),
        )
        x = [int(row["reusable_blocks_per_conversation"]) for row in rows]
        for condition, label, linestyle in (
            ("lmcache", "LMCache", "-"),
            ("hbm_oracle", "HBM oracle", "--"),
        ):
            axes[0, 0].plot(
                x,
                [float(row[f"{condition}_request_fulfillment_ms_mean"]) for row in rows],
                color=colors[batch_size],
                linestyle=linestyle,
                marker="o",
                label=f"B={batch_size} {label}",
            )
            axes[0, 1].plot(
                x,
                [float(row[f"{condition}_output_throughput_toks_per_s_median"]) for row in rows],
                color=colors[batch_size],
                linestyle=linestyle,
                marker="o",
                label=f"B={batch_size} {label}",
            )
        axes[1, 0].plot(
            x,
            [float(row["oracle_request_time_savings_percent"]) for row in rows],
            color=colors[batch_size],
            marker="o",
            label=f"B={batch_size}",
        )
        axes[1, 1].plot(
            x,
            [float(row["oracle_output_throughput_gain_percent"]) for row in rows],
            color=colors[batch_size],
            marker="o",
            label=f"B={batch_size}",
        )
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.22)
    for ax in axes[-1, :]:
        ax.set_xlabel("Reusable KV blocks per conversation")
    axes[0, 0].set_title("Average request fulfillment time")
    axes[0, 0].set_ylabel("Time (ms)")
    axes[0, 1].set_title("Batch decoded-token rate")
    axes[0, 1].set_ylabel("Decoded tokens/s")
    axes[1, 0].set_title("Average request-time reduction with HBM-resident KV")
    axes[1, 0].set_ylabel("Reduction vs DRAM-backed LMCache (%)")
    axes[1, 1].set_title("Batch decoded-token-rate increase with HBM-resident KV")
    axes[1, 1].set_ylabel("Increase vs DRAM-backed LMCache (%)")
    axes[0, 0].legend(ncol=2, fontsize=8)
    axes[1, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_request_time_breakdown(
    summary_rows: list[dict[str, Any]], output: Path
) -> None:
    from matplotlib.patches import Patch

    plt = _plot_backend()
    batch_sizes = sorted({int(row["batch_size"]) for row in summary_rows})
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.6))
    axes_flat = list(axes.flat)
    prefill_color = "#4c78a8"
    decode_color = "#f58518"
    oracle_edge = "#374151"
    width = 0.36

    for ax, batch_size in zip(axes_flat, batch_sizes, strict=False):
        rows = sorted(
            (row for row in summary_rows if int(row["batch_size"]) == batch_size),
            key=lambda row: int(row["reusable_blocks_per_conversation"]),
        )
        centers = list(range(len(rows)))
        panel_max = 0.0
        for condition, offset, hatch in (
            ("lmcache", -width / 2, None),
            ("hbm_oracle", width / 2, "///"),
        ):
            x = [center + offset for center in centers]
            prefill = [
                float(row[f"{condition}_per_request_prefill_ms_mean"]) / 1000.0
                for row in rows
            ]
            decode = [
                float(row[f"{condition}_per_request_decode_ms_mean"]) / 1000.0
                for row in rows
            ]
            totals = [left + right for left, right in zip(prefill, decode, strict=True)]
            panel_max = max(panel_max, *totals)
            bar_style = {
                "width": width,
                "hatch": hatch,
                "edgecolor": oracle_edge if hatch else "none",
                "linewidth": 0.5 if hatch else 0.0,
            }
            ax.bar(x, prefill, color=prefill_color, **bar_style)
            ax.bar(x, decode, bottom=prefill, color=decode_color, **bar_style)

        for center, row in zip(centers, rows, strict=True):
            lmcache_total = float(row["lmcache_request_fulfillment_ms_mean"]) / 1000.0
            oracle_total = float(row["hbm_oracle_request_fulfillment_ms_mean"]) / 1000.0
            reduction = float(row["oracle_request_time_savings_percent"])
            reusable_blocks = int(row["reusable_blocks_per_conversation"])
            ax.text(
                center,
                max(lmcache_total, oracle_total) + panel_max * 0.025,
                (
                    f"baseline Δ −{reduction:.0f}%"
                    if reusable_blocks == 0
                    else f"−{reduction:.0f}% total"
                ),
                ha="center",
                va="bottom",
                fontsize=8,
            )

        ax.set_title(f"Batch size B={batch_size}")
        ax.set_xticks(
            centers,
            [str(int(row["reusable_blocks_per_conversation"])) for row in rows],
        )
        ax.set_xlabel("Reusable KV blocks per conversation")
        ax.set_ylabel("Average request time (s)")
        ax.set_ylim(0, panel_max * 1.17)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        decode_share_ranges = {}
        for condition in ("lmcache", "hbm_oracle"):
            shares = [
                100.0
                * float(row[f"{condition}_per_request_decode_ms_mean"])
                / float(row[f"{condition}_request_fulfillment_ms_mean"])
                for row in rows
            ]
            decode_share_ranges[condition] = (min(shares), max(shares))
        lmcache_range = decode_share_ranges["lmcache"]
        oracle_range = decode_share_ranges["hbm_oracle"]
        ax.text(
            0.02,
            0.94,
            f"Decode share: LMCache {lmcache_range[0]:.0f}–{lmcache_range[1]:.0f}%\n"
            f"HBM oracle {oracle_range[0]:.0f}–{oracle_range[1]:.0f}%",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )

    key_ax = axes_flat[-1]
    key_ax.axis("off")
    key_ax.legend(
        handles=[
            Patch(facecolor=prefill_color, label="Prefill: release → first token"),
            Patch(facecolor=decode_color, label="Decode: first → last token"),
            Patch(facecolor="#d1d5db", label="LMCache"),
            Patch(
                facecolor="#d1d5db",
                edgecolor=oracle_edge,
                hatch="///",
                label="HBM oracle",
            ),
        ],
        loc="center",
        fontsize=11,
    )
    key_ax.text(
        0.5,
        0.22,
        "Stack height = total request time\nLabel = oracle reduction vs LMCache",
        ha="center",
        va="center",
        transform=key_ax.transAxes,
        fontsize=10,
    )
    fig.suptitle("Request-time breakdown: prefill, decode, and HBM-oracle savings")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_line(
    ax: Any,
    rows: list[dict[str, Any]],
    *,
    value: str,
    label: str,
    color: Any,
    linestyle: str,
) -> None:
    rows = sorted(rows, key=lambda row: int(row["reusable_blocks_per_conversation"]))
    medians = [float(row[value]) for row in rows]
    ax.errorbar(
        [int(row["reusable_blocks_per_conversation"]) for row in rows],
        medians,
        yerr=[
            [median - float(row[value.replace("median", "min")]) for median, row in zip(medians, rows)],
            [float(row[value.replace("median", "max")]) - median for median, row in zip(medians, rows)],
        ],
        label=label,
        color=color,
        linestyle=linestyle,
        marker="o",
        capsize=3,
    )


def _plot_prefill(cohort_rows: list[dict[str, Any]], output: Path) -> None:
    plt = _plot_backend()
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in cohort_rows:
        if row.get("measured", True):
            groups[(str(row["condition"]), int(row["batch_size"]))].append(row)
    aggregated: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for key, rows in groups.items():
        by_turn: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_turn[int(row["turn"])].append(row)
        for turn_rows in by_turn.values():
            item = {"reusable_blocks_per_conversation": turn_rows[0]["reusable_blocks_per_conversation"]}
            for field in ("end_to_end_prefill_makespan_ms", "engine_prefill_makespan_ms"):
                stats = _aggregate([float(row[field]) for row in turn_rows])
                item.update({f"{field}_{name}": value for name, value in stats.items()})
            aggregated[key].append(item)

    fig, axes = plt.subplots(2, 1, figsize=(8.0, 8.0), sharex=True)
    batch_sizes = sorted({batch_size for _, batch_size in aggregated})
    colors = dict(zip(batch_sizes, plt.cm.viridis([index / max(1, len(batch_sizes) - 1) for index in range(len(batch_sizes))]), strict=True))
    for (condition, batch_size), rows in sorted(aggregated.items()):
        for ax, field, title in zip(
            axes,
            ("end_to_end_prefill_makespan_ms", "engine_prefill_makespan_ms"),
            (
                "Total batch prefill latency (release to all first tokens)",
                "Post-admission batch prefill latency (first admission to all first tokens)",
            ),
            strict=True,
        ):
            _plot_line(
                ax,
                rows,
                value=f"{field}_median",
                label=f"B={batch_size} {'HBM oracle' if condition == 'hbm_oracle' else 'LMCache'}",
                color=colors[batch_size],
                linestyle="-" if condition == "lmcache" else "--",
            )
            ax.set_ylabel("Time (ms)")
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.22)
    axes[-1].set_xlabel("Reusable KV blocks per conversation")
    axes[0].legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_decode(cohort_rows: list[dict[str, Any]], output: Path) -> None:
    plt = _plot_backend()
    rows = [row for row in cohort_rows if row.get("measured", True) and row["condition"] == "lmcache"]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for batch_size in sorted({int(row["batch_size"]) for row in rows}):
        batch_rows = [row for row in rows if int(row["batch_size"]) == batch_size]
        by_turn: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in batch_rows:
            by_turn[int(row["turn"])].append(row)
        aggregate = []
        for samples in by_turn.values():
            stats = _aggregate([float(row["whole_batch_decode_ms"]) for row in samples])
            aggregate.append(
                {
                    "reusable_blocks_per_conversation": samples[0]["reusable_blocks_per_conversation"],
                    **{f"whole_batch_decode_ms_{name}": value for name, value in stats.items()},
                }
            )
        _plot_line(
            ax,
            aggregate,
            value="whole_batch_decode_ms_median",
            label=f"B={batch_size}",
            color=None,
            linestyle="-",
        )
    ax.set_xlabel("Reusable KV blocks per conversation")
    ax.set_ylabel("Whole-batch decode time (ms)")
    ax.set_title("Whole-batch decode time with DRAM-backed LMCache")
    ax.grid(axis="y", alpha=0.22)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifests = [json.loads((path / "run_manifest.json").read_text(encoding="utf-8")) for path in args.run_dir]
    models = {manifest["model"] for manifest in manifests}
    if len(models) != 1:
        raise RuntimeError(f"All runs must use the same model, got {sorted(models)}")
    request_rows = [row for path in args.run_dir for row in _read_jsonl(path / "raw" / "requests.jsonl")]
    cohort_rows = [row for path in args.run_dir for row in _read_jsonl(path / "raw" / "cohorts.jsonl")]
    pairs = _paired_rows(cohort_rows)
    checks = [
        _validate_structural_equivalence(request_rows),
        _validate_reuse_coverage(request_rows),
        _validate_identical_transcripts(request_rows),
        *_oracle_noise_checks(pairs),
    ]
    validation = {
        "passed": all(check["passed"] for check in checks if check.get("required", True)),
        "checks": checks,
        "analysis_host": platform.node(),
    }
    (args.output_dir / "pilot_validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary_rows = _summary_rows(pairs, request_rows)
    with (args.output_dir / "headroom_1_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    (args.output_dir / "headroom_1_summary.json").write_text(
        json.dumps(summary_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _plot_prefill(cohort_rows, args.output_dir / "prefill_makespan_vs_reusable_blocks.png")
    _plot_decode(cohort_rows, args.output_dir / "decode_time_vs_reusable_blocks.png")
    _plot_request_outcomes(summary_rows, args.output_dir / "request_time_and_throughput.png")
    _plot_request_time_breakdown(
        summary_rows,
        args.output_dir / "request_time_breakdown.png",
    )
    if not validation["passed"]:
        raise RuntimeError("Cross-condition validation failed; inspect pilot_validation.json")


if __name__ == "__main__":
    main()
