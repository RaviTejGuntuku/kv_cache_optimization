#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.headroom_empirical.adapters import (  # noqa: E402
    AdapterConfig,
    LMCacheExactAdapter,
    lmcache_materialized_tokens,
)
from benchmarking.headroom_studies.headroom_1 import (  # noqa: E402
    MODEL_ID,
    MODEL_REVISION,
    deterministic_input_tokens,
)
from benchmarking.headroom_studies.headroom_2_probe import (  # noqa: E402
    LAYER_SLICE_BYTES,
    CollectHeadroomTwoProbe,
    InstallHeadroomTwoProbe,
    PrepareHeadroomTwoTransfer,
    RunIdleHeadroomTwoTransfer,
)
from benchmarking.headroom_studies.runtime_fingerprint import runtime_fingerprint  # noqa: E402


FULL_K = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 27648, 32768)
PILOT_K = (1, 32, 1024, 32768)
FULL_COMPUTE_SAMPLES = 100
FULL_COMPUTE_WARMUPS = 10
FULL_DMA_REPETITIONS = 20
FULL_DMA_WARMUPS = 5
SCHEDULER_CLASS = "benchmarking.headroom_studies.cohort_scheduler.StrictPrefillBarrierScheduler"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Headroom Study 2 on an existing Vista GPU allocation")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--reusable-blocks-per-conversation", type=int, default=None)
    parser.add_argument("--compute-samples", type=int, default=None)
    parser.add_argument("--compute-warmups", type=int, default=None)
    parser.add_argument("--dma-repetitions", type=int, default=None)
    parser.add_argument("--dma-warmups", type=int, default=None)
    parser.add_argument("--k", default=None, help="Comma-separated override for transferred blocks")
    parser.add_argument("--directions", default="h2d,d2h")
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--max-model-len", type=int, default=49152)
    parser.add_argument("--max-num-batched-tokens", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--lmcache-cpu-gb", type=float, default=80.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def _progress(message: str) -> None:
    print(f"[headroom-2] {message}", flush=True)


def _apply_one(adapter: LMCacheExactAdapter, operation: Any) -> Any:
    results = adapter.llm.apply_model(operation)
    if len(results) != 1:
        raise RuntimeError(f"Tensor parallelism must be one, got {len(results)} workers")
    return results[0]


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _distribution(values: list[float]) -> dict[str, float]:
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "p5": _percentile(values, 0.05),
        "p95": _percentile(values, 0.95),
    }


def _token_inputs(
    *,
    batch_size: int,
    tokens_per_conversation: int,
    sample_index: int,
    seed: int,
    vocab_size: int,
    forbidden: set[int],
) -> list[list[int]]:
    return [
        deterministic_input_tokens(
            batch_size=batch_size,
            turn=sample_index + 1,
            conversation_index=index,
            run_index=sample_index,
            count=tokens_per_conversation,
            vocab_size=vocab_size,
            seed=seed,
            forbidden_token_ids=forbidden,
        )
        for index in range(batch_size)
    ]


def _target_prompts(
    *,
    reusable_prefixes: list[list[int]],
    active_tokens_per_conversation: int,
    sample_index: int,
    seed: int,
    vocab_size: int,
    forbidden: set[int],
) -> list[dict[str, Any]]:
    allowed = [token_id for token_id in range(1024, vocab_size) if token_id not in forbidden]
    suffixes = []
    for conversation_index in range(len(reusable_prefixes)):
        rng = random.Random((seed << 32) ^ (sample_index << 8) ^ conversation_index)
        suffixes.append(
            [rng.choice(allowed) for _ in range(active_tokens_per_conversation)]
        )
    return [
        {
            "prompt_token_ids": [*prefix, *suffix],
            # The async lookup wire schema requires string-valued configs.
            "__kv_transfer_params": {"lmcache.skip_save": "true"},
        }
        for prefix, suffix in zip(reusable_prefixes, suffixes, strict=True)
    ]


def _prompt_sha256(prompts: list[dict[str, Any]]) -> str:
    encoded = json.dumps(prompts, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _set_probe(output_root: Path, payload: dict[str, Any]) -> None:
    _write_json(output_root / "probe_control.json", payload)


def _reset_hbm_prefix_cache(adapter: LMCacheExactAdapter) -> None:
    """Drop vLLM HBM prefix blocks without clearing LMCache DRAM."""
    adapter.llm.reset_prefix_cache()


def _measure_probe(
    *,
    adapter: LMCacheExactAdapter,
    output_root: Path,
    prompts: list[dict[str, Any]],
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    _set_probe(output_root, config)
    metrics = adapter.measure_batch(prompts, max_tokens=1, ignore_eos=True, seed=seed)
    records = _apply_one(adapter, CollectHeadroomTwoProbe())
    if len(records) != 1:
        raise RuntimeError(f"Expected one fixed scheduler chunk probe, got {len(records)}")
    return {
        **records[0],
        "lmcache_retrieved_tokens": sum(
            lmcache_materialized_tokens(metric) for metric in metrics
        ),
        "num_cached_tokens": sum(int(metric.get("num_cached_tokens") or 0) for metric in metrics),
    }


def _prepare(
    adapter: LMCacheExactAdapter,
    *,
    direction: str,
    byte_count: int,
    pattern: int,
) -> None:
    _apply_one(
        adapter,
        PrepareHeadroomTwoTransfer(
            direction=direction,
            byte_count=byte_count,
            pattern=pattern,
        ),
    )


def _validate_compute_record(
    record: dict[str, Any], *, required_reusable_tokens: int
) -> int:
    if record.get("mode") != "control" or "copy_ms" in record:
        raise RuntimeError("Headroom 2 invariant failed: compute control contains test DMA")
    if float(record.get("overlap_window_ms", 0.0)) <= 0:
        raise RuntimeError("Headroom 2 invariant failed: compute window is not positive")
    active_query_tokens = int(record.get("active_query_tokens") or 0)
    if active_query_tokens <= 0:
        raise RuntimeError("Headroom 2 invariant failed: active query shape was not captured")
    if int(record.get("lmcache_retrieved_tokens", 0)) != 0:
        raise RuntimeError("Headroom 2 invariant failed: compute control unexpectedly used DRAM")
    if int(record.get("num_cached_tokens", 0)) < required_reusable_tokens:
        raise RuntimeError("Headroom 2 invariant failed: compute control prefix was not in HBM")
    return active_query_tokens


def _validate_dma_record(
    record: dict[str, Any],
    *,
    direction: str,
    blocks: int,
    required_reusable_tokens: int,
    expected_active_query_tokens: int | None = None,
) -> None:
    if record.get("direction") != direction or int(record.get("blocks", 0)) != blocks:
        raise RuntimeError("Headroom 2 invariant failed: DMA treatment identity changed")
    if int(record.get("bytes", 0)) != blocks * LAYER_SLICE_BYTES:
        raise RuntimeError("Headroom 2 invariant failed: DMA byte count does not match K")
    if not bool(record.get("copy_valid")) or float(record.get("copy_ms", 0.0)) <= 0:
        raise RuntimeError("Headroom 2 invariant failed: DMA copy failed validation")
    if record.get("activity") == "idle":
        return
    if not record.get("control_prompt_sha256") or (
        record["control_prompt_sha256"] != record.get("treatment_prompt_sha256")
    ):
        raise RuntimeError("Headroom 2 invariant failed: paired prompts differ")
    if record.get("mode") != "dma" or float(record.get("overlap_window_ms", 0.0)) <= 0:
        raise RuntimeError("Headroom 2 invariant failed: active DMA probe did not fire correctly")
    if "deadline_met" not in record:
        raise RuntimeError("Headroom 2 invariant failed: DMA deadline result is missing")
    if int(record.get("lmcache_retrieved_tokens", 0)) < required_reusable_tokens:
        raise RuntimeError("Headroom 2 invariant failed: normal LMCache retrieval was incomplete")
    observed_active_query_tokens = int(record.get("active_query_tokens") or 0)
    control_active_query_tokens = int(record.get("control_active_query_tokens") or 0)
    if observed_active_query_tokens != control_active_query_tokens:
        raise RuntimeError(
            "Headroom 2 invariant failed: paired scheduler chunk shapes changed "
            f"(control={control_active_query_tokens}, treatment={observed_active_query_tokens})"
        )
    if (
        expected_active_query_tokens is not None
        and observed_active_query_tokens != expected_active_query_tokens
    ):
        raise RuntimeError(
            "Headroom 2 invariant failed: scheduler chunk shape changed "
            f"(expected={expected_active_query_tokens}, observed={observed_active_query_tokens})"
        )


def _validate(
    *,
    compute_rows: list[dict[str, Any]],
    dma_rows: list[dict[str, Any]],
    reusable_blocks: int,
    active_blocks: int,
    expected_k: tuple[int, ...],
) -> dict[str, Any]:
    active_rows = [row for row in dma_rows if row["activity"] == "model_active"]
    active_query_shapes = {
        int(row["active_query_tokens"])
        for row in [*compute_rows, *active_rows]
        if row.get("active_query_tokens") is not None
    }
    checks = [
        {
            "name": "new_blocks_equal_reusable_blocks",
            "observed": {"new": active_blocks, "reusable": reusable_blocks},
            "passed": active_blocks == reusable_blocks,
        },
        {
            "name": "positive_overlap_windows",
            "observed": len(compute_rows),
            "passed": bool(compute_rows) and all(row["overlap_window_ms"] > 0 for row in compute_rows),
        },
        {
            "name": "fixed_scheduler_chunk_shape",
            "observed": sorted(active_query_shapes),
            "passed": len(active_query_shapes) == 1,
        },
        {
            "name": "part_a_has_no_test_dma",
            "observed": {
                "modes": sorted({row["mode"] for row in compute_rows}),
                "lmcache_retrieved_tokens": [
                    int(row.get("lmcache_retrieved_tokens", 0)) for row in compute_rows
                ],
            },
            "passed": all(
                row["mode"] == "control"
                and "copy_ms" not in row
                and int(row.get("lmcache_retrieved_tokens", 0)) == 0
                and int(row.get("num_cached_tokens", 0)) >= reusable_blocks * 16 - 16
                for row in compute_rows
            ),
        },
        {
            "name": "all_transfer_sizes_present",
            "observed": sorted({int(row["blocks"]) for row in dma_rows}),
            "passed": set(int(row["blocks"]) for row in dma_rows) == set(expected_k),
        },
        {
            "name": "transfer_bytes_match_blocks",
            "observed": len(dma_rows),
            "passed": all(int(row["bytes"]) == int(row["blocks"]) * LAYER_SLICE_BYTES for row in dma_rows),
        },
        {
            "name": "copies_validate",
            "observed": sum(not bool(row["copy_valid"]) for row in dma_rows),
            "passed": all(row["copy_valid"] for row in dma_rows),
        },
        {
            "name": "raw_control_and_treatment_retained",
            "observed": len(active_rows),
            "passed": bool(active_rows) and all(
                row["control_model_ms"] > 0 and row["treatment_model_ms"] > 0
                for row in active_rows
            ),
        },
        {
            "name": "paired_prompts_identical",
            "observed": len(active_rows),
            "passed": bool(active_rows)
            and all(
                bool(row.get("control_prompt_sha256"))
                and row["control_prompt_sha256"]
                == row.get("treatment_prompt_sha256")
                for row in active_rows
            ),
        },
        {
            "name": "paired_scheduler_chunk_shapes_identical",
            "observed": len(active_rows),
            "passed": bool(active_rows)
            and all(
                int(row["active_query_tokens"])
                == int(row["control_active_query_tokens"])
                for row in active_rows
            ),
        },
        {
            "name": "normal_lmcache_retrieval_remains_enabled",
            "observed": [int(row.get("lmcache_retrieved_tokens", 0)) for row in active_rows],
            "passed": bool(active_rows)
            and all(
                int(row.get("lmcache_retrieved_tokens", 0)) >= reusable_blocks * 16 - 16
                for row in active_rows
            ),
        },
        {
            "name": "slowdown_recomputes",
            "observed": len(active_rows),
            "passed": all(
                abs(row["absolute_slowdown_ms"] - (row["treatment_model_ms"] - row["control_model_ms"])) < 1e-9
                and abs(
                    row["slowdown_percent"]
                    - row["absolute_slowdown_ms"] / row["control_model_ms"] * 100.0
                ) < 1e-9
                for row in active_rows
            ),
        },
    ]
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


def main() -> None:
    args = parse_args()
    batch_size = args.batch_size or 1
    reusable_blocks = args.reusable_blocks_per_conversation or (32 if args.pilot else 864)
    compute_samples = args.compute_samples or (
        20 if args.pilot else FULL_COMPUTE_SAMPLES
    )
    compute_warmups = (
        args.compute_warmups
        if args.compute_warmups is not None
        else (5 if args.pilot else FULL_COMPUTE_WARMUPS)
    )
    dma_repetitions = args.dma_repetitions or (
        5 if args.pilot else FULL_DMA_REPETITIONS
    )
    dma_warmups = (
        args.dma_warmups
        if args.dma_warmups is not None
        else (2 if args.pilot else FULL_DMA_WARMUPS)
    )
    k_values = tuple(int(value) for value in args.k.split(",")) if args.k else (PILOT_K if args.pilot else FULL_K)
    directions = tuple(value.strip() for value in args.directions.split(",") if value.strip())
    if batch_size != 1:
        raise ValueError("Headroom 2 uses one exact, unchunked conversation (batch size 1)")
    if reusable_blocks <= 0 or reusable_blocks % 2:
        raise ValueError("Reusable blocks per conversation must be a positive even number")
    if k_values != tuple(sorted(set(k_values))) or any(value <= 0 for value in k_values):
        raise ValueError("K values must be unique positive integers in ascending order")
    if not directions or set(directions) - {"h2d", "d2h"} or len(directions) != len(set(directions)):
        raise ValueError("Directions must be a unique comma-separated subset of h2d,d2h")

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    compute_path = output_root / "raw" / "compute_window.jsonl"
    dma_path = output_root / "raw" / "dma.jsonl"
    for stale_path in (compute_path, dma_path):
        if stale_path.exists():
            stale_path.unlink()
    control_path = output_root / "probe_control.json"
    max_bytes = max(k_values) * LAYER_SLICE_BYTES
    total_reusable_blocks = batch_size * reusable_blocks
    reusable_tokens = reusable_blocks * 16
    active_tokens = reusable_tokens
    manifest = {
        "study": "headroom_2",
        "pilot": args.pilot,
        "model": args.model,
        "model_revision": args.model_revision,
        "tokenizer_revision": args.model_revision,
        "dtype": "bfloat16",
        "batch_size": batch_size,
        "reusable_blocks_per_conversation": reusable_blocks,
        "new_blocks_per_conversation": reusable_blocks,
        "total_reusable_blocks": total_reusable_blocks,
        "k_values": k_values,
        "directions": directions,
        "layer_slice_bytes": LAYER_SLICE_BYTES,
        "boundary": "layer 14 entry to layer 15 attention-kernel entry",
        "boundary_layers_are_one_based": True,
        "compute_samples": compute_samples,
        "compute_warmups": compute_warmups,
        "dma_repetitions": dma_repetitions,
        "dma_warmups": dma_warmups,
        "host": platform.node(),
        "graphs_generated_on_gpu": False,
        "target_requests_skip_lmcache_save": True,
    }
    _write_json(output_root / "run_manifest.json", manifest)
    if args.dry_run:
        return

    _progress(
        f"starting pilot={args.pilot} reusable_blocks={reusable_blocks} "
        f"compute_samples={compute_samples} dma_repetitions={dma_repetitions} "
        f"k={k_values} directions={directions}"
    )

    barrier_log = output_root / "raw" / "scheduler_barrier.jsonl"
    barrier_log.parent.mkdir(parents=True, exist_ok=True)
    os.environ["HEADROOM_1_BARRIER_LOG"] = str(barrier_log)
    config = AdapterConfig(
        model=args.model,
        model_revision=args.model_revision,
        tokenizer_revision=args.model_revision,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_tokens=1,
        max_num_seqs=batch_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
        scheduler_cls=SCHEDULER_CLASS,
        enable_prefix_caching=True,
    )
    compute_rows: list[dict[str, Any]] = []
    dma_rows: list[dict[str, Any]] = []
    with LMCacheExactAdapter(config, local_cpu_gb=args.lmcache_cpu_gb) as adapter:
        manifest["runtime"] = runtime_fingerprint(ROOT)
        _write_json(output_root / "run_manifest.json", manifest)
        tokenizer = adapter.get_tokenizer()
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
        forbidden = set(getattr(tokenizer, "all_special_ids", []) or [])
        reusable_prefixes = _token_inputs(
            batch_size=batch_size,
            tokens_per_conversation=reusable_tokens,
            sample_index=0,
            seed=args.seed,
            vocab_size=vocab_size,
            forbidden=forbidden,
        )
        _set_probe(output_root, {"mode": "off"})
        adapter.measure_batch(
            [{"prompt_token_ids": tokens} for tokens in reusable_prefixes],
            max_tokens=1,
            ignore_eos=True,
            seed=args.seed,
        )
        installation = _apply_one(
            adapter,
            InstallHeadroomTwoProbe(
                control_path=str(control_path),
                max_bytes=max_bytes,
            ),
        )
        manifest["probe_installation"] = installation
        _write_json(output_root / "run_manifest.json", manifest)
        _progress("probe installed; measuring compute overlap window")

        expected_active_query_tokens: int | None = None
        for sample_index in range(compute_warmups + compute_samples):
            sample_id = f"compute-{sample_index}"
            prompts = _target_prompts(
                reusable_prefixes=reusable_prefixes,
                active_tokens_per_conversation=active_tokens,
                sample_index=sample_index + 1,
                seed=args.seed,
                vocab_size=vocab_size,
                forbidden=forbidden,
            )
            record = _measure_probe(
                adapter=adapter,
                output_root=output_root,
                prompts=prompts,
                config={"mode": "control", "sample_id": sample_id},
                seed=args.seed,
            )
            observed_active_query_tokens = _validate_compute_record(
                record, required_reusable_tokens=max(0, reusable_tokens - 16)
            )
            if expected_active_query_tokens is None:
                expected_active_query_tokens = observed_active_query_tokens
            elif observed_active_query_tokens != expected_active_query_tokens:
                raise RuntimeError("Headroom 2 invariant failed: scheduler chunk shape changed")
            if sample_index >= compute_warmups:
                window_ms = float(record["overlap_window_ms"])
                compute_row = {
                    **record,
                    "sample": sample_index - compute_warmups,
                    "total_reusable_blocks": total_reusable_blocks,
                    "overlap_us_per_reusable_block": window_ms
                    * 1000.0
                    / total_reusable_blocks,
                    "required_blocks_per_second": total_reusable_blocks
                    / (window_ms / 1000.0),
                }
                compute_rows.append(compute_row)
                _append_jsonl(compute_path, compute_row)
                _progress(
                    f"compute sample={sample_index - compute_warmups + 1}/{compute_samples} "
                    f"overlap_window_ms={window_ms:.3f}"
                )

        sample_counter = compute_warmups + compute_samples + 1
        for direction in directions:
            for blocks in k_values:
                _progress(
                    f"DMA group started direction={direction} blocks={blocks} "
                    f"warmups={dma_warmups} repetitions={dma_repetitions}"
                )
                byte_count = blocks * LAYER_SLICE_BYTES
                pattern = 17 + (blocks % 200)
                for repetition in range(-dma_warmups, dma_repetitions):
                    _prepare(
                        adapter,
                        direction=direction,
                        byte_count=byte_count,
                        pattern=pattern,
                    )
                    idle = _apply_one(
                        adapter,
                        RunIdleHeadroomTwoTransfer(
                            direction=direction,
                            byte_count=byte_count,
                            blocks=blocks,
                            repetition=repetition,
                            pattern=pattern,
                        ),
                    )
                    _validate_dma_record(
                        idle,
                        direction=direction,
                        blocks=blocks,
                        required_reusable_tokens=max(0, reusable_tokens - 16),
                    )
                    if repetition >= 0:
                        dma_rows.append(idle)
                        _append_jsonl(dma_path, idle)

                    control_prompts = _target_prompts(
                        reusable_prefixes=reusable_prefixes,
                        active_tokens_per_conversation=active_tokens,
                        sample_index=sample_counter,
                        seed=args.seed,
                        vocab_size=vocab_size,
                        forbidden=forbidden,
                    )
                    prompt_sha256 = _prompt_sha256(control_prompts)
                    _reset_hbm_prefix_cache(adapter)
                    control = _measure_probe(
                        adapter=adapter,
                        output_root=output_root,
                        prompts=control_prompts,
                        config={"mode": "control", "sample_id": f"control-{sample_counter}"},
                        seed=args.seed,
                    )
                    sample_counter += 1
                    _prepare(
                        adapter,
                        direction=direction,
                        byte_count=byte_count,
                        pattern=pattern,
                    )
                    _reset_hbm_prefix_cache(adapter)
                    treatment = _measure_probe(
                        adapter=adapter,
                        output_root=output_root,
                        prompts=control_prompts,
                        config={
                            "mode": "dma",
                            "sample_id": f"treatment-{sample_counter}",
                            "direction": direction,
                            "blocks": blocks,
                            "bytes": byte_count,
                            "pattern": pattern,
                        },
                        seed=args.seed,
                    )
                    sample_counter += 1
                    if (
                        control.get("mode") != "control"
                        or "copy_ms" in control
                        or float(control.get("overlap_window_ms", 0.0)) <= 0
                    ):
                        raise RuntimeError(
                            "Headroom 2 invariant failed: paired compute control is invalid"
                        )
                    if int(control.get("lmcache_retrieved_tokens", 0)) < max(
                        0, reusable_tokens - 16
                    ):
                        raise RuntimeError(
                            "Headroom 2 invariant failed: paired control LMCache retrieval was incomplete"
                        )
                    if expected_active_query_tokens is not None and int(
                        control.get("active_query_tokens") or 0
                    ) != expected_active_query_tokens:
                        raise RuntimeError(
                            "Headroom 2 invariant failed: paired control scheduler chunk shape "
                            f"changed (expected={expected_active_query_tokens}, "
                            f"observed={int(control.get('active_query_tokens') or 0)})"
                        )
                    control_ms = float(control["overlap_window_ms"])
                    treatment_ms = float(treatment["overlap_window_ms"])
                    absolute_slowdown = treatment_ms - control_ms
                    active_row = {
                        **treatment,
                        "activity": "model_active",
                        "repetition": repetition,
                        "control_model_ms": control_ms,
                        "treatment_model_ms": treatment_ms,
                        "control_active_query_tokens": int(
                            control["active_query_tokens"]
                        ),
                        "control_prompt_sha256": prompt_sha256,
                        "treatment_prompt_sha256": _prompt_sha256(control_prompts),
                        "absolute_slowdown_ms": absolute_slowdown,
                        "slowdown_percent": absolute_slowdown / control_ms * 100.0,
                        "effective_gib_per_s": byte_count
                        / 1024**3
                        / (float(treatment["copy_ms"]) / 1000.0),
                        "blocks_per_second": blocks
                        / (float(treatment["copy_ms"]) / 1000.0),
                        "hbm_allocation_bytes": max_bytes,
                    }
                    _validate_dma_record(
                        active_row,
                        direction=direction,
                        blocks=blocks,
                        required_reusable_tokens=max(0, reusable_tokens - 16),
                        expected_active_query_tokens=expected_active_query_tokens,
                    )
                    if repetition >= 0:
                        dma_rows.append(active_row)
                        _append_jsonl(dma_path, active_row)
                expected_rows = dma_repetitions
                observed_idle = sum(
                    row["activity"] == "idle"
                    and row["direction"] == direction
                    and int(row["blocks"]) == blocks
                    for row in dma_rows
                )
                observed_active = sum(
                    row["activity"] == "model_active"
                    and row["direction"] == direction
                    and int(row["blocks"]) == blocks
                    for row in dma_rows
                )
                if observed_idle != expected_rows or observed_active != expected_rows:
                    raise RuntimeError(
                        "Headroom 2 invariant failed: DMA group has incomplete repetitions"
                    )
                _progress(f"DMA group completed direction={direction} blocks={blocks}")

    validation = _validate(
        compute_rows=compute_rows,
        dma_rows=dma_rows,
        reusable_blocks=reusable_blocks,
        active_blocks=reusable_blocks,
        expected_k=k_values,
    )
    _write_json(output_root / "pilot_validation.json", validation)
    _progress(f"validation passed={validation['passed']}")
    active_h2d = [row for row in dma_rows if row["activity"] == "model_active" and row["direction"] == "h2d"]
    deadline_rates = (
        {
            blocks: statistics.fmean(
                float(row["deadline_met"])
                for row in active_h2d
                if int(row["blocks"]) == blocks
            )
            for blocks in k_values
        }
        if active_h2d
        else {}
    )
    typical = max((blocks for blocks, rate in deadline_rates.items() if rate >= 0.50), default=0)
    conservative = max((blocks for blocks, rate in deadline_rates.items() if rate >= 0.95), default=0)
    summary = {
        "compute_window_ms": _distribution([float(row["overlap_window_ms"]) for row in compute_rows]),
        "overlap_us_per_reusable_block": _distribution([float(row["overlap_us_per_reusable_block"]) for row in compute_rows]),
        "required_blocks_per_second": _distribution([float(row["required_blocks_per_second"]) for row in compute_rows]),
        "h2d_deadline_hit_rate_by_k": deadline_rates,
        "typical_headroom_blocks": typical,
        "typical_buffer_bytes": typical * LAYER_SLICE_BYTES,
        "conservative_headroom_blocks": conservative,
        "conservative_buffer_bytes": conservative * LAYER_SLICE_BYTES,
        "validation_passed": validation["passed"],
    }
    _write_json(output_root / "summary.json", summary)
    if not validation["passed"]:
        raise RuntimeError("Headroom 2 validation failed; inspect pilot_validation.json")


if __name__ == "__main__":
    main()
