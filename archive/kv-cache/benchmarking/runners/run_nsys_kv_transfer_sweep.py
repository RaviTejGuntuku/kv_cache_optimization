from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.workload_lab.schema import model_profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure pinned-host H2D KV-block transfer capacity under GPU load."
    )
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--block-bytes",
        type=int,
        default=None,
        help=(
            "Bytes per transferred KV block. If omitted with --model-id and "
            "--page-tokens, compute from the model profile; otherwise defaults "
            "to the legacy 2 MiB block."
        ),
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Model profile used to compute KV block bytes.",
    )
    parser.add_argument(
        "--page-tokens",
        type=int,
        default=None,
        help="KV tokens per transferred block when computing block bytes.",
    )
    parser.add_argument("--blocks", default="1,2,4,8,16,32,64")
    parser.add_argument("--states", default="idle,prefill,decode,mixed")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--prefill-dim", type=int, default=4096)
    parser.add_argument("--prefill-iterations", type=int, default=8)
    parser.add_argument("--decode-elements", type=int, default=32 * 1024 * 1024)
    parser.add_argument("--decode-iterations", type=int, default=12)
    return parser.parse_args()


def _resolve_block_bytes(args: argparse.Namespace) -> tuple[int, dict]:
    if args.block_bytes is not None:
        return args.block_bytes, {"source": "explicit", "block_bytes": args.block_bytes}
    if args.model_id and args.page_tokens:
        profile = model_profile(args.model_id)
        block_bytes = profile.kv_bytes_per_page(args.page_tokens)
        return block_bytes, {
            "source": "model_profile",
            "model_id": args.model_id,
            "page_tokens": args.page_tokens,
            "num_layers": profile.num_layers,
            "num_kv_heads": profile.num_kv_heads,
            "head_dim": profile.head_dim,
            "dtype_bytes": profile.dtype_bytes,
            "kv_bytes_per_token": profile.kv_bytes_per_token,
            "block_bytes": block_bytes,
        }
    return 2 * 1024 * 1024, {"source": "legacy_default", "block_bytes": 2 * 1024 * 1024}


def _launch_state(torch, state: str, tensors: dict, args: argparse.Namespace) -> None:
    if state == "idle":
        return
    if state in {"prefill", "mixed"}:
        iterations = args.prefill_iterations if state == "prefill" else max(1, args.prefill_iterations // 2)
        for _ in range(iterations):
            torch.mm(tensors["mat_a"], tensors["mat_b"], out=tensors["mat_out"])
    if state in {"decode", "mixed"}:
        iterations = args.decode_iterations if state == "decode" else max(1, args.decode_iterations // 2)
        for _ in range(iterations):
            torch.add(tensors["vec_a"], tensors["vec_b"], out=tensors["vec_out"])


def _measure_state_only(torch, state: str, tensors: dict, stream, args: argparse.Namespace) -> float:
    if state == "idle":
        return 0.0
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        start.record(stream)
        _launch_state(torch, state, tensors, args)
        end.record(stream)
    end.synchronize()
    return float(start.elapsed_time(end))


def _summary(rows: list[dict]) -> dict:
    grouped: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["state"], row["blocks"]), []).append(row)
    result = []
    for (state, blocks), items in sorted(grouped.items()):
        result.append(
            {
                "state": state,
                "blocks": blocks,
                "bytes": items[0]["bytes"],
                "repetitions": len(items),
                "copy_ms_mean": statistics.mean(item["copy_ms"] for item in items),
                "copy_ms_median": statistics.median(item["copy_ms"] for item in items),
                "effective_gbps_mean": statistics.mean(item["effective_gbps"] for item in items),
                "effective_gbps_median": statistics.median(item["effective_gbps"] for item in items),
                "blocks_per_second_mean": statistics.mean(item["blocks_per_second"] for item in items),
                "blocks_per_second_median": statistics.median(item["blocks_per_second"] for item in items),
                "state_slowdown_mean": statistics.mean(item["state_slowdown"] for item in items),
                "state_slowdown_median": statistics.median(item["state_slowdown"] for item in items),
                "all_valid": all(item["copy_valid"] for item in items),
            }
        )
    return {"groups": result, "all_valid": all(row["copy_valid"] for row in rows)}


def main() -> None:
    args = parse_args()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    block_bytes, block_config = _resolve_block_bytes(args)
    blocks = [int(item) for item in args.blocks.split(",") if item]
    states = [item.strip() for item in args.states.split(",") if item.strip()]
    unknown = sorted(set(states) - {"idle", "prefill", "decode", "mixed"})
    if unknown:
        raise ValueError(f"Unsupported states: {unknown}")
    if blocks != sorted(set(blocks)) or any(item <= 0 for item in blocks):
        raise ValueError("--blocks must contain unique positive values in ascending order")

    args.output_root.mkdir(parents=True, exist_ok=True)
    max_bytes = max(blocks) * block_bytes
    host = torch.empty(max_bytes, dtype=torch.uint8, pin_memory=True)
    device = torch.empty(max_bytes, dtype=torch.uint8, device="cuda")
    tensors = {
        "mat_a": torch.randn((args.prefill_dim, args.prefill_dim), device="cuda", dtype=torch.float16),
        "mat_b": torch.randn((args.prefill_dim, args.prefill_dim), device="cuda", dtype=torch.float16),
        "mat_out": torch.empty((args.prefill_dim, args.prefill_dim), device="cuda", dtype=torch.float16),
        "vec_a": torch.randn(args.decode_elements, device="cuda", dtype=torch.float32),
        "vec_b": torch.randn(args.decode_elements, device="cuda", dtype=torch.float32),
        "vec_out": torch.empty(args.decode_elements, device="cuda", dtype=torch.float32),
    }
    copy_stream = torch.cuda.Stream()
    state_stream = torch.cuda.Stream()

    for state in states:
        for _ in range(args.warmup):
            _measure_state_only(torch, state, tensors, state_stream, args)
    torch.cuda.synchronize()

    rows: list[dict] = []
    for state in states:
        for blocks_in_batch in blocks:
            byte_count = blocks_in_batch * block_bytes
            for repetition in range(args.repetitions):
                pattern = (blocks_in_batch + repetition * 17) % 251
                host[:byte_count].fill_(pattern)
                baseline_state_ms = _measure_state_only(
                    torch, state, tensors, state_stream, args
                )
                torch.cuda.synchronize()

                copy_start = torch.cuda.Event(enable_timing=True)
                copy_end = torch.cuda.Event(enable_timing=True)
                state_start = torch.cuda.Event(enable_timing=True)
                state_end = torch.cuda.Event(enable_timing=True)
                label = f"kv_h2d:state={state}:blocks={blocks_in_batch}:rep={repetition}"
                wall_start = time.perf_counter_ns()
                torch.cuda.nvtx.range_push(label)
                try:
                    if state != "idle":
                        with torch.cuda.stream(state_stream):
                            state_start.record(state_stream)
                            _launch_state(torch, state, tensors, args)
                            state_end.record(state_stream)
                    with torch.cuda.stream(copy_stream):
                        copy_start.record(copy_stream)
                        device[:byte_count].copy_(host[:byte_count], non_blocking=True)
                        copy_end.record(copy_stream)
                    copy_end.synchronize()
                    if state != "idle":
                        state_end.synchronize()
                finally:
                    torch.cuda.nvtx.range_pop()
                wall_ms = (time.perf_counter_ns() - wall_start) / 1e6

                copy_ms = float(copy_start.elapsed_time(copy_end))
                active_state_ms = (
                    float(state_start.elapsed_time(state_end)) if state != "idle" else 0.0
                )
                sample = device[: min(4096, byte_count)].cpu()
                copy_valid = bool(torch.all(sample == pattern).item())
                effective_gbps = byte_count / (copy_ms / 1000.0) / 1e9
                blocks_per_second = blocks_in_batch / (copy_ms / 1000.0)
                state_slowdown = (
                    active_state_ms / baseline_state_ms
                    if baseline_state_ms > 0
                    else 1.0
                )
                rows.append(
                    {
                        "state": state,
                        "blocks": blocks_in_batch,
                        "repetition": repetition,
                        "block_bytes": block_bytes,
                        "bytes": byte_count,
                        "copy_ms": copy_ms,
                        "effective_gbps": effective_gbps,
                        "blocks_per_second": blocks_per_second,
                        "baseline_state_ms": baseline_state_ms,
                        "active_state_ms": active_state_ms,
                        "state_slowdown": state_slowdown,
                        "wall_ms": wall_ms,
                        "copy_valid": copy_valid,
                        "nvtx_range": label,
                    }
                )

    raw_path = args.output_root / "transfer_sweep.jsonl"
    with raw_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "device_properties": str(torch.cuda.get_device_properties(0)),
        "block_bytes": block_bytes,
        "block_config": block_config,
        "blocks": blocks,
        "states": states,
        "repetitions": args.repetitions,
        "measurements": len(rows),
        **_summary(rows),
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
