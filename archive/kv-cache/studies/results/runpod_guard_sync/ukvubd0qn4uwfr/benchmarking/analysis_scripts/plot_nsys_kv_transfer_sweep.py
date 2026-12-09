from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

_plot_cache = Path(tempfile.gettempdir()) / "kv-cache-matplotlib"
_plot_cache.mkdir(parents=True, exist_ok=True)
(_plot_cache / "fontconfig").mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_plot_cache))
os.environ.setdefault("XDG_CACHE_HOME", str(_plot_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or not all(row.get("copy_valid") for row in rows):
        raise RuntimeError("Transfer rows are missing or contain failed copy validation")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["state"], int(row["blocks"]))].append(row)

    summary_rows = []
    for (state, blocks), items in sorted(grouped.items()):
        fields = ("effective_gbps", "blocks_per_second", "copy_ms", "state_slowdown")
        values = {field: [float(item[field]) for item in items] for field in fields}
        summary_rows.append(
            {
                "state": state,
                "blocks": blocks,
                "bytes": items[0]["bytes"],
                **{
                    f"{field}_{stat}": reducer(values[field])
                    for field in fields
                    for stat, reducer in (
                        ("median", statistics.median),
                        ("min", min),
                        ("max", max),
                    )
                },
            }
        )

    with (args.output_dir / "transfer_sweep_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    states = sorted({row["state"] for row in summary_rows})
    plots = [
        ("effective_gbps", "Effective H2D bandwidth (GB/s)", "h2d_bandwidth_vs_blocks.png"),
        ("blocks_per_second", "Transferred blocks/s", "block_rate_vs_blocks.png"),
        ("copy_ms", "H2D duration (ms)", "copy_duration_vs_blocks.png"),
        ("state_slowdown", "GPU-state workload slowdown (x)", "state_slowdown_vs_blocks.png"),
    ]
    for metric, ylabel, filename in plots:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for state in states:
            items = [row for row in summary_rows if row["state"] == state]
            medians = [row[f"{metric}_median"] for row in items]
            ax.errorbar(
                [row["blocks"] for row in items], medians,
                yerr=[
                    [median - row[f"{metric}_min"] for median, row in zip(medians, items)],
                    [row[f"{metric}_max"] - median for median, row in zip(medians, items)],
                ],
                marker="o",
                capsize=3,
                label=state,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
        ax.set_xlabel("KV blocks per H2D batch")
        ax.set_ylabel(ylabel)
        ax.set_title("Median with min-max range across 3 repetitions")
        ax.grid(True, alpha=0.25)
        ax.legend(title="GPU state")
        fig.tight_layout()
        fig.savefig(args.output_dir / filename, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
