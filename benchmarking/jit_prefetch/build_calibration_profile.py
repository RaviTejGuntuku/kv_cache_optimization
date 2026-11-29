from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

from benchmarking.asap_prefetch.raw import read_jsonl, request_context
from benchmarking.jit_prefetch.fit_profile import fit_profile


TRANSFER_BLOCK_CANDIDATES = (1, 4, 8, 16, 32)
PROFILE_COLUMNS = (
    "kind",
    "run_id",
    "duration_ms",
    "logical_prompt_blocks",
    "recomputed_blocks",
    "B_req",
    "total_batch_tokens",
    "active_decode_requests",
    "bytes",
    "transfer_blocks",
    "layer",
)


def _trial_id(row: dict[str, Any]) -> str:
    return "-".join(
        str(row.get(field, "na"))
        for field in ("B", "K", "repetition", "sequence_position")
    )


def _transfer_contexts(row: dict[str, Any]) -> list[dict[str, Any]]:
    contexts = [dict(value) for value in row.get("contexts") or []]
    if contexts:
        return contexts
    return [
        context
        for request_id in row.get("request_ids") or []
        if (context := request_context(str(request_id)))
    ]


def calibration_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    compute_batches: dict[tuple[str, str], dict[str, Any]] = {}
    for trace_path in sorted(root.rglob("server_events.jsonl")):
        for event in read_jsonl(trace_path):
            duration_ms = float(event.get("duration_ms", 0.0))
            if duration_ms <= 0:
                continue
            if event.get("event") == "layer_compute":
                if event.get("phase") != "reuse":
                    continue
                batch_size = int(event["B"])
                reusable_blocks = int(event["K"])
                run_id = _trial_id(event)
                key = (str(trace_path), run_id)
                row = compute_batches.setdefault(
                    key,
                    {
                        "kind": "compute",
                        "run_id": run_id,
                        "duration_ms": 0.0,
                        "logical_prompt_blocks": 2 * reusable_blocks * batch_size,
                        "recomputed_blocks": reusable_blocks * batch_size,
                        "B_req": batch_size,
                        "total_batch_tokens": 2
                        * reusable_blocks
                        * 16
                        * batch_size,
                        "active_decode_requests": 0,
                        "layer": -1,
                    },
                )
                row["duration_ms"] += duration_ms
            elif event.get("event") == "h2d_transfer":
                contexts = _transfer_contexts(event)
                contexts = [
                    context
                    for context in contexts
                    if context.get("phase") == "reuse"
                ]
                transfer_blocks = sum(
                    int(context.get("k", context.get("K", 0)))
                    for context in contexts
                )
                if transfer_blocks <= 0:
                    continue
                rows.append(
                    {
                        "kind": "transfer",
                        "run_id": "transfer-"
                        + "-".join(
                            sorted(
                                {
                                    _trial_id(
                                        {
                                            "B": context.get("b"),
                                            "K": context.get("k"),
                                            "repetition": context.get("rep"),
                                            "sequence_position": context.get("position"),
                                        }
                                    )
                                    for context in contexts
                                }
                            )
                        ),
                        "duration_ms": duration_ms,
                        "bytes": int(event["bytes"]),
                        "transfer_blocks": transfer_blocks,
                        "layer": int(event.get("layer", -1)),
                    }
                )
    rows.extend(compute_batches.values())
    return rows


def bandwidth_by_blocks(rows: list[dict[str, Any]]) -> dict[int, float]:
    samples: dict[int, list[float]] = {}
    for row in rows:
        if row["kind"] != "transfer":
            continue
        blocks = int(row["transfer_blocks"])
        if blocks not in TRANSFER_BLOCK_CANDIDATES:
            continue
        bytes_per_second = int(row["bytes"]) / (float(row["duration_ms"]) / 1000)
        samples.setdefault(blocks, []).append(bytes_per_second)
    missing = sorted(set(TRANSFER_BLOCK_CANDIDATES) - set(samples))
    if missing:
        raise ValueError(f"calibration is missing transfer sizes: {missing}")
    return {
        blocks: statistics.median(samples[blocks])
        for blocks in TRANSFER_BLOCK_CANDIDATES
    }


def select_batch_blocks(bandwidth: dict[int, float]) -> int:
    plateau = max(bandwidth.values())
    return next(
        blocks
        for blocks in TRANSFER_BLOCK_CANDIDATES
        if bandwidth[blocks] >= 0.90 * plateau
    )


def build(root: Path, output_dir: Path) -> dict[str, Any]:
    rows = calibration_rows(root)
    if not rows:
        raise ValueError(f"no calibration rows found under {root}")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_profile.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=PROFILE_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {column: row.get(column, "") for column in PROFILE_COLUMNS}
            for row in rows
        )

    bandwidth = bandwidth_by_blocks(rows)
    batch_blocks = select_batch_blocks(bandwidth)
    profile = fit_profile(rows)
    profile["calibration"] = {
        "transfer_bandwidth_bytes_per_s": {
            str(blocks): bandwidth[blocks]
            for blocks in TRANSFER_BLOCK_CANDIDATES
        },
        "selection_rule": "smallest batch at or above 90% of measured plateau",
        "selected_batch_blocks": batch_blocks,
        "reserve_blocks": 2 * batch_blocks,
        "compute_rows": sum(row["kind"] == "compute" for row in rows),
        "transfer_rows": sum(row["kind"] == "transfer" for row in rows),
    }
    profile_path = output_dir / "jit_profile.json"
    profile_path.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
    runtime = {
        "batch_blocks": batch_blocks,
        "reserve_blocks": 2 * batch_blocks,
        "flush_interval_ms": 1.0,
        "ewma_alpha": 0.2,
        "safety_quantile": 0.95,
    }
    (output_dir / "runtime_config.json").write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + "\n"
    )
    return {"profile": profile, "runtime": runtime}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the held-out JIT compute/transfer profile from HiCache traces."
    )
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    result = build(args.raw_root, args.output_dir)
    print(json.dumps(result["runtime"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
