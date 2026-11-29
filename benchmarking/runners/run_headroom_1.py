#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.headroom_empirical.adapters import (  # noqa: E402
    AdapterConfig,
    BaseAdapter,
    LMCacheExactAdapter,
    VllmApcAdapter,
    lmcache_materialized_tokens,
)
from benchmarking.headroom_studies.headroom_1 import (  # noqa: E402
    FULL_BATCH_SIZES,
    MODEL_ID,
    MODEL_REVISION,
    PILOT_BATCH_SIZES,
    Conversation,
    deterministic_input_tokens,
    scaled_prefill_schedule,
    turn_shapes,
    validate_disjoint_first_blocks,
    validate_turn_transition,
)
from benchmarking.headroom_studies.runtime_fingerprint import runtime_fingerprint  # noqa: E402


SCHEDULER_CLASS = (
    "benchmarking.headroom_studies.cohort_scheduler.StrictPrefillBarrierScheduler"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one Headroom Study 1 condition and batch size")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--condition", required=True, choices=("lmcache", "hbm_oracle"))
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--base-unit", type=int, default=None)
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--max-model-len", type=int, default=49152)
    parser.add_argument("--max-num-batched-tokens", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--lmcache-cpu-gb", type=float, default=80.0)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _special_token_ids(tokenizer: Any) -> set[int]:
    values = set(getattr(tokenizer, "all_special_ids", []) or [])
    for name in ("eos_token_id", "bos_token_id", "pad_token_id"):
        value = getattr(tokenizer, name, None)
        if value is not None:
            values.add(int(value))
    return values


def _token_digest(token_ids: list[int]) -> str:
    payload = ",".join(str(token_id) for token_id in token_ids).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _require_timestamp(metadata: dict[str, Any], key: str) -> float:
    value = metadata.get(key)
    if value is None:
        raise RuntimeError(
            f"Missing {key}; apply benchmarking/setup/patch_vllm_queue_metrics.py "
            "to the vLLM environment before running this study"
        )
    return float(value)


def _barrier_step_count() -> int | None:
    path_value = os.getenv("HEADROOM_1_BARRIER_LOG")
    if not path_value:
        return None
    path = Path(path_value)
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _validate_turn_runtime(*, rows: list[dict[str, Any]], condition: str) -> None:
    for row in rows:
        if int(row["prompt_tokens"]) != int(row["output_tokens"]):
            raise RuntimeError(
                "Headroom 1 invariant failed: total prefill tokens do not equal decode tokens"
            )
        reusable = int(row["reusable_tokens"])
        cached = int(row["num_cached_tokens"])
        if int(row["turn"]) == 1:
            if cached != 0:
                raise RuntimeError("Headroom 1 invariant failed: turn 1 had a cache hit")
            continue
        required = max(0, reusable - 16)
        if cached > reusable:
            raise RuntimeError("Headroom 1 invariant failed: cache hit exceeds reusable history")
        if condition == "lmcache":
            if int(row["dram_hit_tokens"]) < required or int(row["hbm_hit_tokens"]) != 0:
                raise RuntimeError(
                    "Headroom 1 invariant failed: LMCache did not retrieve the complete "
                    "reusable history from DRAM"
                )
        elif int(row["hbm_hit_tokens"]) < required or int(row["dram_hit_tokens"]) != 0:
            raise RuntimeError(
                "Headroom 1 invariant failed: oracle reusable history was not resident in HBM"
            )


def _cohort_measurement(
    *,
    metrics: list[dict[str, Any]],
    release_ts: float,
    condition: str,
    batch_size: int,
    repetition: int,
    shape: Any,
) -> dict[str, Any]:
    metadata = [dict(row.get("measurement_metadata", {}) or {}) for row in metrics]
    admissions = [_require_timestamp(item, "scheduler_scheduled_ts") for item in metadata]
    first_tokens = [_require_timestamp(item, "headroom_scheduler_first_token_ts") for item in metadata]
    completions = [_require_timestamp(item, "headroom_scheduler_last_token_ts") for item in metadata]
    prefill_barrier_ts = max(first_tokens)
    completion_barrier_ts = max(completions)
    if not release_ts <= min(admissions) <= prefill_barrier_ts <= completion_barrier_ts:
        raise RuntimeError("Non-monotonic cohort timing boundaries")
    return {
        "condition": condition,
        "batch_size": batch_size,
        "repetition": repetition,
        "turn": shape.turn,
        "new_input_tokens": shape.new_input_tokens,
        "output_tokens": shape.output_tokens,
        "prompt_tokens_per_request": shape.prompt_tokens,
        "reusable_tokens_per_request": shape.reusable_tokens,
        "reusable_blocks_per_conversation": shape.reusable_blocks,
        "batch_release_ts": release_ts,
        "batch_admission_ts": min(admissions),
        "prefill_barrier_ts": prefill_barrier_ts,
        "completion_barrier_ts": completion_barrier_ts,
        "end_to_end_prefill_makespan_ms": (prefill_barrier_ts - release_ts) * 1000.0,
        "engine_prefill_makespan_ms": (prefill_barrier_ts - min(admissions)) * 1000.0,
        "whole_batch_decode_ms": (completion_barrier_ts - prefill_barrier_ts) * 1000.0,
        "per_request_prefill_latency_ms": [
            (timestamp - release_ts) * 1000.0 for timestamp in first_tokens
        ],
    }


def _run_sequence(
    *,
    adapter: BaseAdapter,
    condition: str,
    batch_size: int,
    repetition: int,
    prefill_schedule: tuple[int, ...],
    seed: int,
    measured: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tokenizer = adapter.get_tokenizer()
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
    forbidden = _special_token_ids(tokenizer)
    conversations = [Conversation(f"conversation_{index:02d}", []) for index in range(batch_size)]
    request_rows: list[dict[str, Any]] = []
    cohort_rows: list[dict[str, Any]] = []

    for shape in turn_shapes(prefill_schedule):
        phase = "measured" if measured else "warmup"
        print(
            f"[headroom-1] phase={phase} condition={condition} batch={batch_size} "
            f"repetition={repetition} turn={shape.turn} total_prefill={shape.prompt_tokens} "
            f"decode={shape.output_tokens} new_input={shape.new_input_tokens} "
            f"reusable={shape.reusable_tokens}",
            flush=True,
        )
        prompts: list[list[int]] = []
        histories = [list(conversation.token_ids) for conversation in conversations]
        for conversation_index, conversation in enumerate(conversations):
            new_tokens = deterministic_input_tokens(
                batch_size=batch_size,
                turn=shape.turn,
                conversation_index=conversation_index,
                run_index=1 if measured else 0,
                count=shape.new_input_tokens,
                vocab_size=vocab_size,
                seed=seed,
                forbidden_token_ids=forbidden,
            )
            prompts.append(conversation.prompt_for_turn(new_tokens))
        validate_disjoint_first_blocks(prompts)

        # vLLM's queued/scheduled/first-token/last-token timestamps use the
        # process monotonic clock. Keep the client boundary in that domain.
        barrier_steps_before = _barrier_step_count()
        release_ts = time.monotonic()
        metrics = adapter.measure_batch(
            [{"prompt_token_ids": prompt} for prompt in prompts],
            max_tokens=shape.output_tokens,
            ignore_eos=True,
            seed=seed,
        )
        if len(metrics) != batch_size:
            raise RuntimeError(f"Expected {batch_size} outputs, received {len(metrics)}")

        print(
            f"[headroom-1] completed condition={condition} batch={batch_size} "
            f"repetition={repetition} turn={shape.turn} requests={len(metrics)}",
            flush=True,
        )

        turn_request_rows: list[dict[str, Any]] = []
        for index, (conversation, history, prompt, metric) in enumerate(
            zip(conversations, histories, prompts, metrics, strict=True)
        ):
            output_token_ids = [int(token_id) for token_id in metric["output_token_ids"]]
            validate_turn_transition(
                previous_conversation_tokens=history,
                prompt_token_ids=prompt,
                output_token_ids=output_token_ids,
                shape=shape,
            )
            conversation.finish_turn(prompt_token_ids=prompt, output_token_ids=output_token_ids)
            metadata = dict(metric.get("measurement_metadata", {}) or {})
            cached_tokens = int(metric.get("num_cached_tokens") or 0)
            materialized_tokens = lmcache_materialized_tokens(metric)
            dram_tokens = materialized_tokens if condition == "lmcache" else 0
            turn_request_rows.append(
                {
                    "measured": measured,
                    "condition": condition,
                    "batch_size": batch_size,
                    "repetition": repetition,
                    "turn": shape.turn,
                    "conversation_id": conversation.conversation_id,
                    "prompt_token_sha256": _token_digest(prompt),
                    "output_token_sha256": _token_digest(output_token_ids),
                    "first_kv_block": prompt[:16],
                    "prompt_tokens": len(prompt),
                    "output_tokens": len(output_token_ids),
                    "new_input_tokens": shape.new_input_tokens,
                    "reusable_tokens": shape.reusable_tokens,
                    "reusable_blocks": shape.reusable_blocks,
                    "num_cached_tokens": cached_tokens,
                    "lmcache_materialized_tokens": materialized_tokens,
                    "dram_hit_tokens": dram_tokens,
                    "hbm_hit_tokens": max(0, cached_tokens - dram_tokens),
                    "wall_time_ms": float(metric["wall_time_ms"]),
                    "prefill_time_ms": metric.get("prefill_time_ms"),
                    "decode_time_ms": metric.get("decode_time_ms"),
                    "ttft_ms": metric.get("ttft_ms"),
                    "batch_release_ts": release_ts,
                    **metadata,
                }
            )
        cohort_row = {
            "measured": measured,
            **_cohort_measurement(
                metrics=metrics,
                release_ts=release_ts,
                condition=condition,
                batch_size=batch_size,
                repetition=repetition,
                shape=shape,
            ),
        }
        barrier_steps_after = _barrier_step_count()
        if barrier_steps_before is not None and (
            barrier_steps_after is None or barrier_steps_after <= barrier_steps_before
        ):
            raise RuntimeError(
                "Headroom 1 invariant failed: cohort barrier instrumentation emitted no steps"
            )
        _validate_turn_runtime(rows=turn_request_rows, condition=condition)
        request_rows.extend(turn_request_rows)
        cohort_rows.append(cohort_row)
        print(
            f"[headroom-1] invariants passed condition={condition} batch={batch_size} "
            f"repetition={repetition} turn={shape.turn}",
            flush=True,
        )
    return request_rows, cohort_rows


def _validate_run(
    *,
    request_rows: list[dict[str, Any]],
    cohort_rows: list[dict[str, Any]],
    barrier_log: Path,
    condition: str,
) -> dict[str, Any]:
    barrier_rows = [
        json.loads(line)
        for line in barrier_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if barrier_log.exists() else []
    measured_requests = [row for row in request_rows if row["measured"]]
    measured_cohorts = [row for row in cohort_rows if row["measured"]]
    checks = [
        {
            "name": "total_prefill_equals_forced_decode",
            "observed": all(row["output_tokens"] == row["prompt_tokens"] for row in measured_requests),
            "passed": all(row["output_tokens"] == row["prompt_tokens"] for row in measured_requests),
        },
        {
            "name": "cohort_timestamps_monotonic",
            "observed": len(measured_cohorts),
            "passed": all(
                row["batch_release_ts"] <= row["batch_admission_ts"] <= row["prefill_barrier_ts"] <= row["completion_barrier_ts"]
                for row in measured_cohorts
            ),
        },
        {
            "name": "no_decode_before_prefill_barrier",
            "observed": sum(bool(row.get("violation")) for row in barrier_rows),
            "tolerance": 0,
            "passed": bool(barrier_rows) and not any(row.get("violation") for row in barrier_rows),
        },
        {
            "name": "turn_one_has_no_cache_hits",
            "observed": max((row["num_cached_tokens"] for row in measured_requests if row["turn"] == 1), default=0),
            "tolerance": 0,
            "passed": all(row["num_cached_tokens"] == 0 for row in measured_requests if row["turn"] == 1),
        },
    ]
    if condition == "hbm_oracle":
        checks.append(
            {
                "name": "oracle_reusable_prefix_resident_in_hbm",
                "observed": [row["hbm_hit_tokens"] for row in measured_requests if row["turn"] > 1],
                "tolerance": "one 16-token terminal block",
                "passed": all(
                    row["hbm_hit_tokens"] >= max(0, row["reusable_tokens"] - 16)
                    and row["dram_hit_tokens"] == 0
                    for row in measured_requests
                    if row["turn"] > 1
                ),
            }
        )
    else:
        checks.append(
            {
                "name": "lmcache_complete_history_retrieved_from_dram",
                "observed": [
                    row["dram_hit_tokens"] for row in measured_requests if row["turn"] > 1
                ],
                "tolerance": "one 16-token terminal block",
                "passed": all(
                    row["dram_hit_tokens"] >= max(0, row["reusable_tokens"] - 16)
                    and row["hbm_hit_tokens"] == 0
                    for row in measured_requests
                    if row["turn"] > 1
                ),
            }
        )
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


def main() -> None:
    args = parse_args()
    allowed_batches = PILOT_BATCH_SIZES if args.pilot else FULL_BATCH_SIZES
    if args.batch_size not in allowed_batches:
        raise ValueError(f"batch size must be one of {allowed_batches}")
    base_unit = args.base_unit or (64 if args.pilot else 256)
    schedule = scaled_prefill_schedule(base_unit, turns=3 if args.pilot else 5)
    repetitions = args.repetitions or (5 if args.pilot else 3)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    barrier_log = output_root / "raw" / "scheduler_barrier.jsonl"
    barrier_log.parent.mkdir(parents=True, exist_ok=True)
    for stale_path in (
        barrier_log,
        output_root / "raw" / "requests.jsonl",
        output_root / "raw" / "cohorts.jsonl",
    ):
        if stale_path.exists():
            stale_path.unlink()

    manifest = {
        "study": "headroom_1",
        "pilot": args.pilot,
        "model": args.model,
        "model_revision": args.model_revision,
        "tokenizer_revision": args.model_revision,
        "dtype": "bfloat16",
        "condition": args.condition,
        "batch_size": args.batch_size,
        "turn_shapes": [asdict(shape) for shape in turn_shapes(schedule)],
        "base_unit_tokens": base_unit,
        "repetitions": repetitions,
        "warmup": not args.skip_warmup,
        "seed": args.seed,
        "scheduler_cls": SCHEDULER_CLASS,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "lmcache_cpu_gb": args.lmcache_cpu_gb,
        "lmcache_save_decode_cache": args.condition == "lmcache",
        "uses_lmcache_connector": args.condition == "lmcache",
        "host": platform.node(),
        "python": platform.python_version(),
        "graphs_generated_on_gpu": False,
    }
    _write_json(output_root / "run_manifest.json", manifest)
    if args.dry_run:
        return

    os.environ["HEADROOM_1_BARRIER_LOG"] = str(barrier_log)
    config = AdapterConfig(
        model=args.model,
        model_revision=args.model_revision,
        tokenizer_revision=args.model_revision,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_tokens=max(schedule),
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
        scheduler_cls=SCHEDULER_CLASS,
        enable_prefix_caching=args.condition == "hbm_oracle",
    )
    all_request_rows: list[dict[str, Any]] = []
    all_cohort_rows: list[dict[str, Any]] = []
    adapter_context: BaseAdapter
    if args.condition == "lmcache":
        adapter_context = LMCacheExactAdapter(
            config,
            local_cpu_gb=args.lmcache_cpu_gb,
            save_decode_cache=True,
        )
    else:
        adapter_context = VllmApcAdapter(config)
    with adapter_context as adapter:
        manifest["runtime"] = runtime_fingerprint(ROOT)
        _write_json(output_root / "run_manifest.json", manifest)
        if not args.skip_warmup:
            warmup_requests, warmup_cohorts = _run_sequence(
                adapter=adapter,
                condition=args.condition,
                batch_size=args.batch_size,
                repetition=0,
                prefill_schedule=schedule,
                seed=args.seed,
                measured=False,
            )
            all_request_rows.extend(warmup_requests)
            all_cohort_rows.extend(warmup_cohorts)
            adapter.clear_state()
        for repetition in range(1, repetitions + 1):
            request_rows, cohort_rows = _run_sequence(
                adapter=adapter,
                condition=args.condition,
                batch_size=args.batch_size,
                repetition=repetition,
                prefill_schedule=schedule,
                seed=args.seed,
                measured=True,
            )
            all_request_rows.extend(request_rows)
            all_cohort_rows.extend(cohort_rows)
            _append_jsonl(output_root / "raw" / "requests.jsonl", request_rows)
            _append_jsonl(output_root / "raw" / "cohorts.jsonl", cohort_rows)
            adapter.clear_state()

    validation = _validate_run(
        request_rows=all_request_rows,
        cohort_rows=all_cohort_rows,
        barrier_log=barrier_log,
        condition=args.condition,
    )
    _write_json(output_root / "pilot_validation.json", validation)
    measured = [row for row in all_cohort_rows if row["measured"]]
    summary = {
        "study": "headroom_1",
        "condition": args.condition,
        "batch_size": args.batch_size,
        "validation_passed": validation["passed"],
        "turns": [
            {
                "turn": turn,
                "reusable_blocks_per_conversation": rows[0]["reusable_blocks_per_conversation"],
                **{
                    f"{field}_{stat}": reducer([float(row[field]) for row in rows])
                    for field in (
                        "end_to_end_prefill_makespan_ms",
                        "engine_prefill_makespan_ms",
                        "whole_batch_decode_ms",
                    )
                    for stat, reducer in (
                        ("median", statistics.median),
                        ("min", min),
                        ("max", max),
                    )
                },
            }
            for turn in sorted({row["turn"] for row in measured})
            for rows in [[row for row in measured if row["turn"] == turn]]
        ],
    }
    _write_json(output_root / "summary.json", summary)
    if not validation["passed"]:
        raise RuntimeError("Headroom 1 validation failed; inspect pilot_validation.json")


if __name__ == "__main__":
    main()
