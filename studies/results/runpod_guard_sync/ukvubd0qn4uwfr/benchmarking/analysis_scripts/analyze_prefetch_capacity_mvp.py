from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = ROOT / "experiments/results/20260715_prefetch_capacity_mvp"
TRANSFER_CSV = (
    ROOT
    / "experiments/results/20260715_mvp_nsys_transfer/full/plots"
    / "transfer_sweep_summary.csv"
)
ANALYSIS_ROOT = RESULT_ROOT / "analysis"


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def load_transfer_envelope() -> dict[str, float]:
    with TRANSFER_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next(
        item
        for item in rows
        if item["state"] == "mixed" and int(item["blocks"]) == 32
    )
    return {
        "batch_blocks": 32,
        "batch_bytes": int(row["bytes"]),
        "copy_ms": float(row["copy_ms_median"]),
        "effective_gbps": float(row["effective_gbps_median"]),
        "blocks_per_second": float(row["blocks_per_second_median"]),
    }


def parse_name(path: Path) -> tuple[str, str, str]:
    system = path.parents[1].name
    workload = path.parent.name
    tier = "HBM+DRAM" if "hbm_dram" in workload else "HBM"
    pattern = "bursty" if "bursty" in workload else "steady"
    return system, tier, pattern


def main() -> None:
    envelope = load_transfer_envelope()
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict] = []
    request_rows: list[dict] = []

    for metrics_path in sorted(RESULT_ROOT.glob("*/*queue*/request_metrics.jsonl")):
        system, tier, pattern = parse_name(metrics_path)
        rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
        queue_ms = [float(row["queue_residence_ms"]) for row in rows]
        ttft_ms = [float(row["client_ttft_ms"]) for row in rows]
        for row in rows:
            available = math.floor(
                float(row["queue_residence_ms"])
                / 1000.0
                * envelope["blocks_per_second"]
            )
            request_rows.append(
                {
                    "system": system,
                    "tier": tier,
                    "pattern": pattern,
                    "request_id": row["request_id"],
                    "queue_residence_ms": row["queue_residence_ms"],
                    "client_ttft_ms": row["client_ttft_ms"],
                    "reusable_blocks": row["reusable_blocks"],
                    "bandwidth_window_blocks": available,
                    "perfect_prefetchable_blocks": min(
                        int(row["reusable_blocks"]), available
                    ),
                }
            )
        run_rows.append(
            {
                "system": system,
                "tier": tier,
                "pattern": pattern,
                "requests": len(rows),
                "queue_ms_p50": statistics.median(queue_ms),
                "queue_ms_p90": percentile(queue_ms, 0.9),
                "queue_ms_max": max(queue_ms),
                "ttft_ms_p50": statistics.median(ttft_ms),
                "ttft_ms_p90": percentile(ttft_ms, 0.9),
                "requests_bandwidth_feasible": sum(
                    item["perfect_prefetchable_blocks"] == item["reusable_blocks"]
                    for item in request_rows[-len(rows) :]
                ),
            }
        )

    with (ANALYSIS_ROOT / "queue_capacity_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)
    with (ANALYSIS_ROOT / "request_opportunity.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in request_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    arrival_rps = 8.0
    blocks_per_request = 32
    arrival_demand_blocks_s = arrival_rps * blocks_per_request
    hbm_pages = 384
    active_pages = 288
    reusable_working_set_pages = 512
    summary = {
        "queue_runs": len(run_rows),
        "queue_requests": len(request_rows),
        "queue_timestamp_coverage": 1.0,
        "bandwidth_feasible_requests": sum(
            row["perfect_prefetchable_blocks"] == row["reusable_blocks"]
            for row in request_rows
        ),
        "mixed_32_block_transfer": envelope,
        "arrival_demand_blocks_per_second": arrival_demand_blocks_s,
        "arrival_demand_gbps": arrival_demand_blocks_s * 2 * 1024**2 / 1e9,
        "arrival_demand_fraction_of_mixed_h2d": (
            arrival_demand_blocks_s / envelope["blocks_per_second"]
        ),
        "single_request_transfer_ms": envelope["copy_ms"],
        "eight_request_burst_transfer_ms": envelope["copy_ms"] * 8,
        "hbm_pages": hbm_pages,
        "active_pages": active_pages,
        "immediate_prefetch_room_pages": hbm_pages - active_pages,
        "immediate_prefetch_room_requests": (hbm_pages - active_pages)
        // blocks_per_request,
        "eight_request_burst_pages": 8 * blocks_per_request,
        "reusable_working_set_pages": reusable_working_set_pages,
        "working_set_over_hbm_pages": reusable_working_set_pages - hbm_pages,
        "ssd_proof": json.loads(
            (RESULT_ROOT / "ssd_proof/ssd_inventory.json").read_text()
        ),
        "nsight_note": (
            "Use 20260715_mvp_nsys_transfer/full for CUDA/NVTX metrics. "
            "Async vLLM profile files in this result tree contain OSRT but no child EngineCore CUDA rows."
        ),
    }
    (ANALYSIS_ROOT / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    if plt is None:
        return

    labels = [
        f"{row['system'].replace('lmcache_', '')}\n{row['tier']} {row['pattern']}"
        for row in run_rows
    ]
    x = range(len(run_rows))
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.bar([i - 0.18 for i in x], [r["queue_ms_p50"] for r in run_rows], 0.36, label="queue p50")
    ax.bar([i + 0.18 for i in x], [r["queue_ms_p90"] for r in run_rows], 0.36, label="queue p90")
    ax.axhline(envelope["copy_ms"], color="#1b7f5a", linestyle="--", label="one 32-block transfer")
    ax.axhline(envelope["copy_ms"] * 8, color="#a13d2d", linestyle=":", label="eight serialized transfers")
    ax.set_xticks(list(x), labels, rotation=25, ha="right")
    ax.set_ylabel("Time (ms)")
    ax.set_title("Observed queue windows versus measured mixed-state H2D time")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ANALYSIS_ROOT / "queue_window_vs_transfer_time.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.bar(
        ["Arrival demand", "Mixed-state H2D capacity"],
        [arrival_demand_blocks_s, envelope["blocks_per_second"]],
        color=["#b65c35", "#277da1"],
    )
    ax.set_yscale("log")
    ax.set_ylabel("KV blocks/s (log scale)")
    ax.set_title("Sustained request demand versus measured transfer capacity")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ANALYSIS_ROOT / "arrival_demand_vs_h2d_capacity.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.bar(
        [
            "HBM\ncapacity",
            "Active\nburst",
            "Immediate\nroom",
            "8-request\nprefetch",
            "Reusable\nworking set",
        ],
        [hbm_pages, active_pages, hbm_pages - active_pages, 256, reusable_working_set_pages],
        color=["#277da1", "#577590", "#43aa8b", "#f8961e", "#c44536"],
    )
    ax.set_ylabel("KV blocks")
    ax.set_title("Capacity, admission, and perfect-information demand")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ANALYSIS_ROOT / "hbm_capacity_budget.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    styles = {"lmcache_exact": "o", "lmcache_cacheblend": "s"}
    colors = {"steady": "#277da1", "bursty": "#d1495b"}
    for system in styles:
        for pattern in colors:
            points = [
                row
                for row in request_rows
                if row["system"] == system and row["pattern"] == pattern
            ]
            ax.scatter(
                [row["queue_residence_ms"] for row in points],
                [row["client_ttft_ms"] for row in points],
                marker=styles[system],
                color=colors[pattern],
                alpha=0.55,
                label=f"{system.replace('lmcache_', '')} {pattern}",
            )
    ax.set_xlabel("Queue residence (ms)")
    ax.set_ylabel("Client TTFT (ms)")
    ax.set_title("Queue residence and TTFT across online requests")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ANALYSIS_ROOT / "queue_residence_vs_ttft.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"analysis failed: {exc}", file=sys.stderr)
        raise
