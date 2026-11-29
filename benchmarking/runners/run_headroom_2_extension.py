#!/usr/bin/env python3
"""Run the K-dependent compute/H2D extension for Headroom Study 2."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.headroom_empirical.adapters import (  # noqa: E402
    AdapterConfig,
    LMCacheExactAdapter,
)
from benchmarking.headroom_studies.headroom_1 import MODEL_ID, MODEL_REVISION  # noqa: E402
from benchmarking.headroom_studies.headroom_2_probe import (  # noqa: E402
    LAYER_SLICE_BYTES,
    CollectHeadroomTwoProbe,
    InstallHeadroomTwoProbe,
    PrepareHeadroomTwoTransfer,
    RunIdleHeadroomTwoTransfer,
)
from benchmarking.headroom_studies.runtime_fingerprint import runtime_fingerprint  # noqa: E402
from benchmarking.runners.run_headroom_2 import (  # noqa: E402
    SCHEDULER_CLASS,
    _apply_one,
    _distribution,
    _prompt_sha256,
    _set_probe,
    _target_prompts,
    _token_inputs,
)


BLOCK_TOKENS = 16
REGIMES = ("fresh", "reused")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the K-dependent Headroom 2 compute/H2D extension"
    )
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--k", help="Comma-separated K override")
    parser.add_argument("--compute-samples", type=_positive_int)
    parser.add_argument("--compute-warmups", type=int)
    parser.add_argument("--dma-repetitions", type=_positive_int)
    parser.add_argument("--dma-warmups", type=int)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--max-model-len", type=_positive_int, default=49152)
    parser.add_argument("--max-num-batched-tokens", type=_positive_int, default=32768)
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
    print(f"[headroom-2-extension] {message}", flush=True)


def _maximum_shared_k(max_model_len: int, max_num_batched_tokens: int) -> int:
    # Reused requests need K historical blocks plus one active block. This is
    # the tighter of the fresh and reused shapes on the common K grid.
    return min(max_model_len // BLOCK_TOKENS - 1, max_num_batched_tokens // BLOCK_TOKENS - 1)


def _full_k_grid(maximum_k: int) -> tuple[int, ...]:
    values: list[int] = []
    value = 1
    while value <= maximum_k:
        values.append(value)
        value *= 2
    if values[-1] != maximum_k:
        values.append(maximum_k)
    return tuple(values)


def _pilot_k_grid(maximum_k: int) -> tuple[int, ...]:
    powers = _full_k_grid(maximum_k)
    middle_target = math.sqrt(maximum_k)
    middle = min(powers, key=lambda value: abs(math.log(value) - math.log(middle_target)))
    return tuple(sorted({1, middle, maximum_k}))


def _parse_k_values(raw: str | None, *, pilot: bool, maximum_k: int) -> tuple[int, ...]:
    if raw:
        values = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    else:
        values = _pilot_k_grid(maximum_k) if pilot else _full_k_grid(maximum_k)
    if not values or values != tuple(sorted(set(values))):
        raise ValueError("K values must be unique positive integers in ascending order")
    if values[0] <= 0 or values[-1] > maximum_k:
        raise ValueError(f"K must lie in [1, {maximum_k}] for the configured request limits")
    return values


def _make_inputs(
    *,
    k: int,
    regime: str,
    sample_index: int,
    seed: int,
    vocab_size: int,
    forbidden: set[int],
) -> tuple[list[list[int]] | None, list[dict[str, Any]]]:
    history_tokens = k * BLOCK_TOKENS
    if regime == "fresh":
        tokens = _token_inputs(
            batch_size=1,
            tokens_per_conversation=history_tokens,
            sample_index=sample_index,
            seed=seed,
            vocab_size=vocab_size,
            forbidden=forbidden,
        )[0]
        return None, [
            {
                "prompt_token_ids": tokens,
                "__kv_transfer_params": {"lmcache.skip_save": "true"},
            }
        ]
    if regime != "reused":
        raise ValueError(regime)
    prefix = _token_inputs(
        batch_size=1,
        tokens_per_conversation=history_tokens,
        sample_index=k,
        seed=seed,
        vocab_size=vocab_size,
        forbidden=forbidden,
    )
    prompts = _target_prompts(
        reusable_prefixes=prefix,
        active_tokens_per_conversation=BLOCK_TOKENS,
        sample_index=sample_index,
        seed=seed,
        vocab_size=vocab_size,
        forbidden=forbidden,
    )
    return prefix, prompts


def _prepare_cache_state(
    adapter: LMCacheExactAdapter,
    *,
    output_root: Path,
    regime: str,
    prefixes: list[list[int]] | None,
    seed: int,
) -> None:
    # Clearing both APC and LMCache makes every arm independently reproducible.
    adapter.clear_state()
    if regime == "reused":
        if prefixes is None:
            raise RuntimeError("Reused workload is missing its cache seed")
        _set_probe(output_root, {"mode": "off"})
        adapter.measure_batch(
            [{"prompt_token_ids": tokens} for tokens in prefixes],
            max_tokens=1,
            ignore_eos=True,
            seed=seed,
        )


def _measure_arm(
    *,
    adapter: LMCacheExactAdapter,
    output_root: Path,
    regime: str,
    k: int,
    sample_index: int,
    prompts: list[dict[str, Any]],
    prefixes: list[list[int]] | None,
    mode: str,
    seed: int,
    pattern: int,
) -> dict[str, Any]:
    _prepare_cache_state(
        adapter,
        output_root=output_root,
        regime=regime,
        prefixes=prefixes,
        seed=seed,
    )
    config: dict[str, Any] = {
        "mode": mode,
        "sample_id": f"{regime}-K{k}-sample{sample_index}-{mode}",
    }
    if mode == "dma":
        byte_count = k * LAYER_SLICE_BYTES
        _apply_one(
            adapter,
            PrepareHeadroomTwoTransfer("h2d", byte_count, pattern),
        )
        config.update(
            direction="h2d",
            blocks=k,
            bytes=byte_count,
            pattern=pattern,
        )
    started_ns = time.monotonic_ns()
    _set_probe(output_root, config)
    metrics = adapter.measure_batch(prompts, max_tokens=1, ignore_eos=True, seed=seed)
    records = _apply_one(adapter, CollectHeadroomTwoProbe())
    finished_ns = time.monotonic_ns()
    if len(records) != 1 or len(metrics) != 1:
        raise RuntimeError(
            f"Expected one unchunked request/probe record, got {len(metrics)}/{len(records)}"
        )
    metric = metrics[0]
    return {
        **records[0],
        "request_started_monotonic_ns": started_ns,
        "request_finished_monotonic_ns": finished_ns,
        "num_cached_tokens": int(metric.get("num_cached_tokens") or 0),
        "lmcache_retrieved_tokens": int(metric.get("oracle_hbm_materialized_tokens") or 0),
        "prompt_sha256": _prompt_sha256(prompts),
    }


def _expected_shape(regime: str, k: int) -> tuple[int, int, int]:
    if regime == "fresh":
        return k * BLOCK_TOKENS, 0, 0
    return BLOCK_TOKENS, k * BLOCK_TOKENS, k * BLOCK_TOKENS


def _validate_arm(record: dict[str, Any], *, regime: str, k: int, mode: str) -> None:
    active_tokens, historical_tokens, cached_tokens = _expected_shape(regime, k)
    if record.get("mode") != mode:
        raise RuntimeError("Probe mode does not match the requested arm")
    if int(record.get("active_query_tokens") or 0) != active_tokens:
        raise RuntimeError(
            f"{regime} K={k}: expected {active_tokens} active tokens, "
            f"observed {record.get('active_query_tokens')}"
        )
    if int(record.get("num_cached_tokens") or 0) != cached_tokens:
        raise RuntimeError(
            f"{regime} K={k}: expected exactly {cached_tokens} cached tokens, "
            f"observed {record.get('num_cached_tokens')}"
        )
    if int(record.get("lmcache_retrieved_tokens") or 0) != 0:
        raise RuntimeError(f"{regime} K={k}: timed request unexpectedly retrieved from DRAM")
    if float(record.get("overlap_window_ms") or 0.0) <= 0:
        raise RuntimeError(f"{regime} K={k}: compute window is not positive")
    if int(record["request_finished_monotonic_ns"]) < int(
        record["request_started_monotonic_ns"]
    ):
        raise RuntimeError("Non-monotonic request timestamps")
    if mode == "control" and "copy_ms" in record:
        raise RuntimeError("Compute-only control contains controlled DMA")
    if mode == "dma":
        if record.get("direction") != "h2d":
            raise RuntimeError("Extension treatment is not H2D")
        if int(record.get("bytes") or 0) != k * LAYER_SLICE_BYTES:
            raise RuntimeError("H2D bytes do not equal K * 32 KiB")
        if not record.get("copy_valid") or float(record.get("copy_ms") or 0.0) <= 0:
            raise RuntimeError("H2D copy did not complete and validate")
    record["regime"] = regime
    record["k_blocks"] = k
    record["historical_tokens"] = historical_tokens
    record["active_tokens"] = active_tokens


def _paired_row(
    *,
    control: dict[str, Any],
    treatment: dict[str, Any],
    regime: str,
    k: int,
    repetition: int,
    order: str,
) -> dict[str, Any]:
    if control["prompt_sha256"] != treatment["prompt_sha256"]:
        raise RuntimeError("Paired control and treatment prompts differ")
    if control["active_query_tokens"] != treatment["active_query_tokens"]:
        raise RuntimeError("Paired active-token shapes differ")
    control_ms = float(control["overlap_window_ms"])
    treatment_ms = float(treatment["overlap_window_ms"])
    h2d_ms = float(treatment["copy_from_window_start_ms"])
    inflation = (treatment_ms - control_ms) / control_ms
    slack_ms = control_ms - h2d_ms
    return {
        **treatment,
        "regime": regime,
        "k_blocks": k,
        "repetition": repetition,
        "pair_order": order,
        "control_prompt_sha256": control["prompt_sha256"],
        "treatment_prompt_sha256": treatment["prompt_sha256"],
        "control_request_started_monotonic_ns": control["request_started_monotonic_ns"],
        "control_request_finished_monotonic_ns": control["request_finished_monotonic_ns"],
        "control_active_query_tokens": control["active_query_tokens"],
        "control_num_cached_tokens": control["num_cached_tokens"],
        "control_lmcache_retrieved_tokens": control["lmcache_retrieved_tokens"],
        "control_compute_window_ms": control_ms,
        "treatment_compute_window_ms": treatment_ms,
        "h2d_completion_from_window_start_ms": h2d_ms,
        "prefetch_slack_ms": slack_ms,
        "exposed_dma_stall_ms": max(0.0, -slack_ms),
        "hidden_time_fraction": min(1.0, control_ms / h2d_ms),
        "deadline_met": h2d_ms <= control_ms,
        "treatment_deadline_met": bool(treatment["deadline_met"]),
        "compute_inflation": inflation,
        "compute_inflation_percent": inflation * 100.0,
    }


def _validate_pair(row: dict[str, Any]) -> None:
    if row["control_prompt_sha256"] != row["treatment_prompt_sha256"]:
        raise RuntimeError("Paired prompts are not identical")
    if int(row["control_active_query_tokens"]) != int(row["active_query_tokens"]):
        raise RuntimeError("Paired active-token shapes are not identical")
    if int(row["control_num_cached_tokens"]) != int(row["num_cached_tokens"]):
        raise RuntimeError("Paired cache-hit counts are not identical")
    if int(row["control_lmcache_retrieved_tokens"]) != int(row["lmcache_retrieved_tokens"]):
        raise RuntimeError("Paired LMCache retrieval counts are not identical")
    control_ms = float(row["control_compute_window_ms"])
    treatment_ms = float(row["treatment_compute_window_ms"])
    h2d_ms = float(row["h2d_completion_from_window_start_ms"])
    expected = {
        "prefetch_slack_ms": control_ms - h2d_ms,
        "exposed_dma_stall_ms": max(0.0, h2d_ms - control_ms),
        "hidden_time_fraction": min(1.0, control_ms / h2d_ms),
        "compute_inflation": (treatment_ms - control_ms) / control_ms,
        "compute_inflation_percent": (treatment_ms - control_ms) / control_ms * 100.0,
    }
    for key, value in expected.items():
        if not math.isclose(float(row[key]), value, rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError(f"Derived pair metric does not recompute: {key}")
    if bool(row["deadline_met"]) != (h2d_ms <= control_ms):
        raise RuntimeError("Deadline result does not recompute")


def _validation_report(
    compute_rows: list[dict[str, Any]],
    h2d_rows: list[dict[str, Any]],
    k_values: tuple[int, ...],
    *,
    compute_samples: int | None = None,
    dma_repetitions: int | None = None,
) -> dict[str, Any]:
    checks = []
    for regime in REGIMES:
        expected = set(k_values)
        compute_k = {int(row["k_blocks"]) for row in compute_rows if row["regime"] == regime}
        dma_k = {
            int(row["k_blocks"])
            for row in h2d_rows
            if row.get("activity") == "model_active" and row["regime"] == regime
        }
        checks.extend(
            [
                {"name": f"{regime}_compute_grid_complete", "passed": compute_k == expected},
                {"name": f"{regime}_h2d_grid_complete", "passed": dma_k == expected},
            ]
        )
        if compute_samples is not None:
            checks.append(
                {
                    "name": f"{regime}_compute_sample_counts_exact",
                    "passed": all(
                        sum(
                            row["regime"] == regime and int(row["k_blocks"]) == k
                            for row in compute_rows
                        )
                        == compute_samples
                        for k in k_values
                    ),
                }
            )
        if dma_repetitions is not None:
            checks.append(
                {
                    "name": f"{regime}_h2d_pair_counts_exact",
                    "passed": all(
                        sum(
                            row.get("activity") == "model_active"
                            and row["regime"] == regime
                            and int(row["k_blocks"]) == k
                            for row in h2d_rows
                        )
                        == dma_repetitions
                        for k in k_values
                    ),
                }
            )
    checks.extend(
        [
            {
                "name": "fresh_exact_misses",
                "passed": all(
                    int(row["num_cached_tokens"]) == 0
                    and int(row["lmcache_retrieved_tokens"]) == 0
                    and int(row["active_query_tokens"]) == int(row["k_blocks"]) * BLOCK_TOKENS
                    for row in [*compute_rows, *h2d_rows]
                    if row.get("regime") == "fresh" and row.get("activity") != "idle"
                ),
            },
            {
                "name": "reused_exact_hbm_hits",
                "passed": all(
                    int(row["num_cached_tokens"]) == int(row["k_blocks"]) * BLOCK_TOKENS
                    and int(row["lmcache_retrieved_tokens"]) == 0
                    and int(row["active_query_tokens"]) == BLOCK_TOKENS
                    for row in [*compute_rows, *h2d_rows]
                    if row.get("regime") == "reused" and row.get("activity") != "idle"
                ),
            },
            {
                "name": "h2d_bytes_exact",
                "passed": all(
                    int(row["bytes"]) == int(row["k_blocks"]) * LAYER_SLICE_BYTES
                    for row in h2d_rows
                ),
            },
            {
                "name": "copies_validate",
                "passed": all(bool(row["copy_valid"]) for row in h2d_rows),
            },
            {
                "name": "compute_only_has_no_controlled_dma",
                "passed": all(
                    row.get("mode") == "control" and "copy_ms" not in row
                    for row in compute_rows
                ),
            },
            {
                "name": "copy_is_anchored_to_compute_window",
                "passed": all(
                    float(row["copy_ms"]) > 0
                    and float(row["h2d_completion_from_window_start_ms"])
                    >= float(row["copy_ms"])
                    for row in h2d_rows
                    if row.get("activity") == "model_active"
                ),
            },
            {
                "name": "raw_timestamps_monotonic",
                "passed": all(
                    int(row["request_finished_monotonic_ns"])
                    >= int(row["request_started_monotonic_ns"])
                    for row in [*compute_rows, *h2d_rows]
                )
                and all(
                    int(row["control_request_finished_monotonic_ns"])
                    >= int(row["control_request_started_monotonic_ns"])
                    for row in h2d_rows
                    if row.get("activity") == "model_active"
                ),
            },
            {
                "name": "idle_h2d_sample_counts_exact",
                "passed": dma_repetitions is None
                or all(
                    sum(
                        row.get("activity") == "idle" and int(row["k_blocks"]) == k
                        for row in h2d_rows
                    )
                    == dma_repetitions
                    for k in k_values
                ),
            },
            {
                "name": "derived_metrics_recompute",
                "passed": True,
            },
        ]
    )
    try:
        for row in h2d_rows:
            if row.get("activity") == "model_active":
                _validate_pair(row)
    except RuntimeError:
        checks[-1]["passed"] = False
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


def main() -> None:
    args = parse_args()
    maximum_k = _maximum_shared_k(args.max_model_len, args.max_num_batched_tokens)
    k_values = _parse_k_values(args.k, pilot=args.pilot, maximum_k=maximum_k)
    compute_samples = args.compute_samples or (5 if args.pilot else 100)
    compute_warmups = args.compute_warmups if args.compute_warmups is not None else (2 if args.pilot else 10)
    dma_repetitions = args.dma_repetitions or (3 if args.pilot else 30)
    dma_warmups = args.dma_warmups if args.dma_warmups is not None else (1 if args.pilot else 10)
    if compute_warmups < 0 or dma_warmups < 0:
        raise ValueError("Warm-up counts cannot be negative")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    compute_path = output_root / "raw" / "compute_vs_k.jsonl"
    h2d_path = output_root / "raw" / "h2d_vs_k.jsonl"
    for path in (compute_path, h2d_path):
        if path.exists():
            path.unlink()
    manifest = {
        "study": "headroom_2_extension",
        "pilot": args.pilot,
        "model": args.model,
        "model_revision": args.model_revision,
        "dtype": "bfloat16",
        "block_tokens": BLOCK_TOKENS,
        "layer_slice_bytes": LAYER_SLICE_BYTES,
        "boundary": "layer 14 entry to layer 15 attention-kernel entry",
        "boundary_layers_are_one_based": True,
        "shared_maximum_k": maximum_k,
        "k_values": k_values,
        "compute_samples": compute_samples,
        "compute_warmups": compute_warmups,
        "dma_repetitions": dma_repetitions,
        "dma_warmups": dma_warmups,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "host": platform.node(),
        "paired_order": "alternating control-first/treatment-first",
        "target_requests_skip_lmcache_save": True,
        "graphs_generated_on_gpu": False,
    }
    _write_json(output_root / "run_manifest.json", manifest)
    if args.dry_run:
        return

    _progress(
        f"starting pilot={args.pilot} K={k_values} compute={compute_samples}+{compute_warmups} "
        f"paired_h2d={dma_repetitions}+{dma_warmups} per regime"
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
        max_num_seqs=1,
        max_num_batched_tokens=args.max_num_batched_tokens,
        scheduler_cls=SCHEDULER_CLASS,
        enable_prefix_caching=True,
    )
    compute_rows: list[dict[str, Any]] = []
    h2d_rows: list[dict[str, Any]] = []
    max_bytes = max(k_values) * LAYER_SLICE_BYTES
    with LMCacheExactAdapter(config, local_cpu_gb=args.lmcache_cpu_gb) as adapter:
        manifest["runtime"] = runtime_fingerprint(ROOT)
        tokenizer = adapter.get_tokenizer()
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
        forbidden = set(getattr(tokenizer, "all_special_ids", []) or [])
        installation = _apply_one(
            adapter,
            InstallHeadroomTwoProbe(str(output_root / "probe_control.json"), max_bytes),
        )
        manifest["probe_installation"] = installation
        _write_json(output_root / "run_manifest.json", manifest)
        workload_index = maximum_k + 1

        for k in k_values:
            regime_order = REGIMES if k_values.index(k) % 2 == 0 else tuple(reversed(REGIMES))
            for regime in regime_order:
                _progress(f"compute group regime={regime} K={k}")
                total = compute_warmups + compute_samples
                for index in range(total):
                    sample_index = workload_index
                    workload_index += 1
                    prefixes, prompts = _make_inputs(
                        k=k,
                        regime=regime,
                        sample_index=sample_index,
                        seed=args.seed,
                        vocab_size=vocab_size,
                        forbidden=forbidden,
                    )
                    record = _measure_arm(
                        adapter=adapter,
                        output_root=output_root,
                        regime=regime,
                        k=k,
                        sample_index=sample_index,
                        prompts=prompts,
                        prefixes=prefixes,
                        mode="control",
                        seed=args.seed,
                        pattern=0,
                    )
                    _validate_arm(record, regime=regime, k=k, mode="control")
                    if index >= compute_warmups:
                        row = {
                            **record,
                            "sample": index - compute_warmups,
                            "compute_ms_per_logical_block": float(record["overlap_window_ms"]) / k,
                        }
                        compute_rows.append(row)
                        _append_jsonl(compute_path, row)

            _progress(f"H2D group K={k}")
            byte_count = k * LAYER_SLICE_BYTES
            pattern = 31 + k % 191
            for repetition in range(-dma_warmups, dma_repetitions):
                _apply_one(adapter, PrepareHeadroomTwoTransfer("h2d", byte_count, pattern))
                idle_started_ns = time.monotonic_ns()
                idle = _apply_one(
                    adapter,
                    RunIdleHeadroomTwoTransfer(
                        "h2d", byte_count, k, repetition, pattern
                    ),
                )
                idle.update(
                    regime="idle",
                    k_blocks=k,
                    request_started_monotonic_ns=idle_started_ns,
                    request_finished_monotonic_ns=time.monotonic_ns(),
                )
                if not idle["copy_valid"] or int(idle["bytes"]) != byte_count:
                    raise RuntimeError(f"Idle H2D validation failed for K={k}")
                if repetition >= 0:
                    h2d_rows.append(idle)
                    _append_jsonl(h2d_path, idle)

                dma_regimes = REGIMES if repetition % 2 == 0 else tuple(reversed(REGIMES))
                for regime in dma_regimes:
                    sample_index = workload_index
                    workload_index += 1
                    prefixes, prompts = _make_inputs(
                        k=k,
                        regime=regime,
                        sample_index=sample_index,
                        seed=args.seed,
                        vocab_size=vocab_size,
                        forbidden=forbidden,
                    )
                    order = "control_then_treatment" if repetition % 2 == 0 else "treatment_then_control"
                    arms: dict[str, dict[str, Any]] = {}
                    modes = ("control", "dma") if repetition % 2 == 0 else ("dma", "control")
                    for mode in modes:
                        arms[mode] = _measure_arm(
                            adapter=adapter,
                            output_root=output_root,
                            regime=regime,
                            k=k,
                            sample_index=sample_index,
                            prompts=prompts,
                            prefixes=prefixes,
                            mode=mode,
                            seed=args.seed,
                            pattern=pattern,
                        )
                        _validate_arm(arms[mode], regime=regime, k=k, mode=mode)
                    row = _paired_row(
                        control=arms["control"],
                        treatment=arms["dma"],
                        regime=regime,
                        k=k,
                        repetition=repetition,
                        order=order,
                    )
                    row["activity"] = "model_active"
                    _validate_pair(row)
                    if repetition >= 0:
                        h2d_rows.append(row)
                        _append_jsonl(h2d_path, row)
            _progress(f"completed K={k}")

    validation = _validation_report(
        compute_rows,
        h2d_rows,
        k_values,
        compute_samples=compute_samples,
        dma_repetitions=dma_repetitions,
    )
    _write_json(output_root / "pilot_validation.json", validation)
    active_rows = [row for row in h2d_rows if row.get("activity") == "model_active"]
    summary = {
        "validation_passed": validation["passed"],
        "compute_window_by_regime_and_k": {
            f"{regime}:K{k}": _distribution(
                [
                    float(row["overlap_window_ms"])
                    for row in compute_rows
                    if row["regime"] == regime and int(row["k_blocks"]) == k
                ]
            )
            for regime in REGIMES
            for k in k_values
        },
        "deadline_success_by_regime_and_k": {
            f"{regime}:K{k}": statistics.fmean(
                float(row["deadline_met"])
                for row in active_rows
                if row["regime"] == regime and int(row["k_blocks"]) == k
            )
            for regime in REGIMES
            for k in k_values
        },
    }
    _write_json(output_root / "summary.json", summary)
    _progress(f"validation passed={validation['passed']}")
    if not validation["passed"]:
        raise RuntimeError("Headroom 2 extension validation failed")


if __name__ == "__main__":
    main()
