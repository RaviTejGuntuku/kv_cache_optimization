#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.headroom_empirical.adapters import _extract_request_metrics
from benchmarking.workload_lab.schema import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay workload-lab requests online at their declared arrival times."
    )
    parser.add_argument(
        "--system", required=True, choices=["lmcache_exact", "lmcache_cacheblend"]
    )
    parser.add_argument("--workload-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--request-limit", type=int)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    parser.add_argument("--keep-disk-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def tier(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    return next(item for item in manifest["tiers"] if item["name"] == name)


def reusable_blocks(request: dict[str, Any]) -> int:
    return sum(
        len(segment.get("page_ids", []))
        for segment in request.get("segments", [])
        if segment.get("cache_candidate", True)
    )


def configure_lmcache(
    *, system: str, manifest: dict[str, Any], disk_path: Path
) -> dict[str, str]:
    dram_gib = int(tier(manifest, "DRAM")["kv_bytes"]) / 1024**3
    ssd_gib = int(tier(manifest, "SSD")["kv_bytes"]) / 1024**3
    env = {
        "LMCACHE_CHUNK_SIZE": str(manifest["page_tokens"]),
        "LMCACHE_ENABLE_ASYNC_LOADING": "True",
        "LMCACHE_LOCAL_CPU": "True",
        "LMCACHE_MAX_LOCAL_CPU_SIZE": str(dram_gib),
        "LMCACHE_LOCAL_DISK": str(disk_path),
        "LMCACHE_MAX_LOCAL_DISK_SIZE": str(ssd_gib),
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
    }
    if system == "lmcache_cacheblend":
        env.update(
            {
                "LMCACHE_ENABLE_BLENDING": "True",
                "LMCACHE_BLEND_SPECIAL_STR": " # # ",
                "LMCACHE_USE_LAYERWISE": "True",
                "LMCACHE_BLEND_CHECK_LAYERS": "1",
                "LMCACHE_BLEND_RECOMPUTE_RATIOS": "0.15",
                "LMCACHE_BLEND_MIN_TOKENS": str(manifest["page_tokens"]),
            }
        )
    os.environ.update(env)
    os.environ.setdefault("PYTHONHASHSEED", "0")
    return env


def make_engine_args(args: argparse.Namespace, manifest: dict[str, Any]):
    from vllm import AsyncEngineArgs
    from vllm.config import KVTransferConfig

    if args.system == "lmcache_exact":
        transfer = KVTransferConfig(
            kv_connector="LMCacheConnectorV1Dynamic",
            kv_role="kv_both",
            kv_connector_module_path="lmcache.integration.vllm.lmcache_connector_v1",
        )
    else:
        transfer = KVTransferConfig(
            kv_connector="LMCacheConnectorV1", kv_role="kv_both"
        )
    return AsyncEngineArgs(
        model=args.model or manifest["model"]["model_id"],
        kv_transfer_config=transfer,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs or int(manifest["concurrency"]),
        kv_cache_memory_bytes=int(tier(manifest, "HBM")["kv_bytes"]),
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False,
        enforce_eager=True,
        disable_log_stats=False,
    )


async def consume_request(
    *,
    engine,
    sampling_params,
    request: dict[str, Any],
    start_time: float,
    page_bytes: int,
    system: str,
) -> dict[str, Any]:
    target_arrival = float(request["arrival_time_s"])
    await asyncio.sleep(max(0.0, start_time + target_arrival - time.perf_counter()))
    submitted = time.perf_counter()
    first_output = None
    final_output = None
    async for output in engine.generate(
        request.get("_runtime_prompt", request["prompt"]),
        sampling_params,
        request_id=request["request_id"],
    ):
        if first_output is None:
            first_output = time.perf_counter()
        final_output = output
    completed = time.perf_counter()
    if final_output is None:
        raise RuntimeError(f"No output returned for {request['request_id']}")
    metrics = _extract_request_metrics(final_output)
    metadata = dict(metrics.pop("measurement_metadata", {}) or {})
    blocks = reusable_blocks(request)
    return {
        "system": system,
        "request_id": request["request_id"],
        "sequence_index": request["sequence_index"],
        "declared_arrival_time_s": target_arrival,
        "actual_submit_time_s": submitted - start_time,
        "submit_lag_ms": (submitted - start_time - target_arrival) * 1000.0,
        "client_ttft_ms": ((first_output or completed) - submitted) * 1000.0,
        "client_e2e_ms": (completed - submitted) * 1000.0,
        "num_cached_tokens": metrics.get("num_cached_tokens"),
        "runtime_prompt_tokens": request.get("runtime_prompt_tokens"),
        "reusable_blocks": blocks,
        "reusable_bytes": blocks * page_bytes,
        "phase": request.get("metadata", {}).get("phase"),
        "repetition": request.get("metadata", {}).get("repetition"),
        **metadata,
    }


def encode(tokenizer, text: str) -> list[int]:
    try:
        return [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]
    except TypeError:
        return [int(token) for token in tokenizer.encode(text)]


def exact_length_tokens(tokenizer, text: str, length: int) -> list[int]:
    source = encode(tokenizer, text)
    if not source:
        raise RuntimeError("Tokenizer returned no tokens for a workload segment")
    repeats = (length + len(source) - 1) // len(source)
    return (source * repeats)[:length]


def materialize_runtime_prompts(
    requests: list[dict[str, Any]], *, tokenizer, system: str
) -> None:
    separator = encode(tokenizer, " # # ") if system == "lmcache_cacheblend" else []
    for request in requests:
        prompt_token_ids: list[int] = []
        segments = list(request.get("segments", []))
        if system == "lmcache_cacheblend":
            segments.sort(key=lambda segment: segment.get("cache_candidate", True))
        for index, segment in enumerate(segments):
            if index and separator:
                prompt_token_ids.extend(separator)
            token_length = int(segment["token_end"]) - int(segment["token_start"])
            prompt_token_ids.extend(
                exact_length_tokens(tokenizer, segment["text"], token_length)
            )
        request["_runtime_prompt"] = {"prompt_token_ids": prompt_token_ids}
        request["runtime_prompt_tokens"] = len(prompt_token_ids)


async def run(args: argparse.Namespace) -> None:
    manifest_path = args.workload_root / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    requests = read_jsonl(args.workload_root / "requests.jsonl")
    if args.request_limit is not None:
        requests = requests[: args.request_limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    disk_path = Path(
        tempfile.mkdtemp(prefix=f"lmcache-{manifest['workload_id']}-", dir="/tmp")
    )
    env = configure_lmcache(system=args.system, manifest=manifest, disk_path=disk_path)
    run_manifest = {
        "experiment": "online_prefetch_workload",
        "system": args.system,
        "workload_id": manifest["workload_id"],
        "workload_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "workload_root": str(args.workload_root),
        "model": args.model or manifest["model"]["model_id"],
        "request_count": len(requests),
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs or int(manifest["concurrency"]),
        "page_tokens": manifest["page_tokens"],
        "page_bytes": manifest["page_bytes"],
        "hbm_kv_bytes": tier(manifest, "HBM")["kv_bytes"],
        "dram_kv_bytes": tier(manifest, "DRAM")["kv_bytes"],
        "ssd_kv_bytes": tier(manifest, "SSD")["kv_bytes"],
        "arrival_pattern": manifest.get("metadata", {}).get("arrival_pattern"),
        "lmcache_env": env,
    }
    (args.output_root / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    if args.dry_run:
        print(json.dumps(run_manifest, indent=2, sort_keys=True))
        if not args.keep_disk_cache:
            shutil.rmtree(disk_path)
        return

    from vllm import SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM

    engine = AsyncLLM.from_engine_args(make_engine_args(args, manifest))
    sampling_params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1)
    try:
        materialize_runtime_prompts(
            requests, tokenizer=await engine.get_tokenizer(), system=args.system
        )
        start_time = time.perf_counter() + 0.25
        tasks = [
            asyncio.create_task(
                consume_request(
                    engine=engine,
                    sampling_params=sampling_params,
                    request=request,
                    start_time=start_time,
                    page_bytes=int(manifest["page_bytes"]),
                    system=args.system,
                )
            )
            for request in requests
        ]
        rows = await asyncio.gather(*tasks)
    finally:
        engine.shutdown()
        if not args.keep_disk_cache:
            shutil.rmtree(disk_path, ignore_errors=True)

    rows.sort(key=lambda row: int(row["sequence_index"]))
    write_jsonl(args.output_root / "request_metrics.jsonl", rows)
    queue_ms = [
        float(row["queue_residence_ms"])
        for row in rows
        if row.get("queue_residence_ms") is not None
    ]
    target_rows = [row for row in rows if row.get("phase") == "target"]
    ttft_ms = [float(row["client_ttft_ms"]) for row in rows]
    summary = {
        "request_count": len(rows),
        "queue_timestamp_count": len(queue_ms),
        "queue_timestamp_coverage": len(queue_ms) / len(rows) if rows else 0.0,
        "queue_residence_ms_p50": statistics.median(queue_ms) if queue_ms else None,
        "queue_residence_ms_p90": percentile(queue_ms, 0.90),
        "queue_residence_ms_max": max(queue_ms) if queue_ms else None,
        "client_ttft_ms_p50": statistics.median(ttft_ms) if ttft_ms else None,
        "client_ttft_ms_p90": percentile(ttft_ms, 0.90),
        "cached_tokens_total": sum(
            int(row.get("num_cached_tokens") or 0) for row in rows
        ),
        "target_request_count": len(target_rows),
        "target_cached_tokens_total": sum(
            int(row.get("num_cached_tokens") or 0) for row in target_rows
        ),
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
