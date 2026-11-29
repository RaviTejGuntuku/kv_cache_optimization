#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.asap_prefetch.workload import (
    PAGE_TOKENS,
    SERVERS,
    TARGET_REUSE_FRACTION,
    big_small_big_k_values,
    fresh_blocks,
    fresh_tokens as workload_fresh_tokens,
    k_values,
)


PAGE_SIZE = PAGE_TOKENS
LMCACHE_CHUNK_TOKENS = 256
MAX_NEW_TOKENS = 1
VOCAB_LOW = 1000
VOCAB_HIGH = 30000
JIT_SERVER = "jit_sglang_hicache"
RUNNER_SERVERS = (*SERVERS, JIT_SERVER)


def stable_seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")


def fabricate_tokens(label: str, length: int) -> list[int]:
    if length < 1:
        raise ValueError("token sequence must be non-empty")
    rng = random.Random(stable_seed(label))
    span = VOCAB_HIGH - VOCAB_LOW
    marker = stable_seed("marker:" + label)
    header = [VOCAB_LOW + (marker // (span**power)) % span for power in range(4)]
    return (header + [rng.randrange(VOCAB_LOW, VOCAB_HIGH) for _ in range(length)])[
        :length
    ]


def request_id(
    *, server: str, sweep: str, batch_size: int, k: int, repetition: int,
    lane: int, phase: str, ordinal: int, fresh_block_count: int,
    sequence_position: int | None = None,
) -> str:
    value = (
        f"asap|server={server}|sweep={sweep}|b={batch_size}|k={k}|"
        f"f={fresh_block_count}|rep={repetition}|lane={lane}|phase={phase}|"
        f"ordinal={ordinal}"
    )
    if sequence_position is not None:
        value += f"|position={sequence_position}"
    return value


def point_payload(
    *, server: str, sweep: str, batch_size: int, k: int, repetition: int,
    phase: str, sequence_position: int | None = None,
) -> dict[str, Any]:
    point_fresh_blocks = fresh_blocks(k)
    point_fresh_tokens = workload_fresh_tokens(k)
    input_ids = []
    rids = []
    for lane in range(batch_size):
        position_label = "" if sequence_position is None else f":P{sequence_position}"
        object_label = (
            f"{sweep}:B{batch_size}:K{k}:R{repetition}:L{lane}{position_label}"
        )
        prefix = fabricate_tokens(object_label, k * PAGE_SIZE)
        suffix = fabricate_tokens(f"{object_label}:{phase}", point_fresh_tokens)
        # Make the seed/reuse boundary diverge deterministically so the radix
        # match cannot extend into a coincidentally equal first fresh token.
        boundary_marker = stable_seed(f"fresh-boundary:{object_label}") % (
            VOCAB_HIGH - VOCAB_LOW - 1
        )
        suffix[0] = VOCAB_LOW + boundary_marker + (1 if phase == "reuse" else 0)
        input_ids.append(prefix + suffix)
        rids.append(
            request_id(
                server=server,
                sweep=sweep,
                batch_size=batch_size,
                k=k,
                repetition=repetition,
                lane=lane,
                phase=phase,
                ordinal=repetition * batch_size + lane,
                fresh_block_count=point_fresh_blocks,
                sequence_position=sequence_position,
            )
        )
    return {
        "input_ids": input_ids,
        "rid": rids,
        "sampling_params": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": 0,
            "ignore_eos": True,
        },
        "return_logprob": False,
        "stream": False,
    }


def post_json(url: str, payload: dict[str, Any], timeout: float) -> tuple[Any, float]:
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start_ns = time.monotonic_ns()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError(f"{url} returned HTTP {error.code}: {detail}") from error
    return result, (time.monotonic_ns() - start_ns) / 1_000_000


def get_json(url: str, timeout: float) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def trace_offset(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def check_runtime_measurement(payload: dict, *, offset: int, fresh_tokens: int) -> None:
    """Fail the cohort immediately on incorrect boundaries, kernel, or work."""
    if not os.environ.get("ASAP_COMPARISON_CONTRACT"):
        return
    from benchmarking.asap_prefetch.measurement import validate_completion

    expected = set(payload["rid"])
    deadline = time.monotonic() + 2
    while True:
        events = []
        with trace_path().open() as stream:
            stream.seek(offset)
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A concurrent collector can have a partial final line.
                if (event.get("event") in {"prefill_admitted", "prefill_completed"}
                        and set(event.get("request_ids", [])) & expected):
                    if set(event["request_ids"]) != expected:
                        raise RuntimeError("measured cohort was split or merged at runtime")
                    events.append(event)
        if any(e["event"] == "prefill_completed" for e in events) or time.monotonic() >= deadline:
            break
        time.sleep(0.001)
    validate_completion(events, batch_size=len(expected), fresh_tokens=fresh_tokens)


def wait_for_layer_zero(
    path: Path,
    request_ids: list[str],
    *,
    offset: int,
    timeout: float,
) -> None:
    """Wait until one exact request cohort reaches layer zero."""
    expected = set(request_ids)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            with path.open(encoding="utf-8") as trace_file:
                trace_file.seek(offset)
                for line in trace_file:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (
                        event.get("event") == "layer_compute"
                        and int(event.get("layer", -1)) == 0
                        and set(event.get("request_ids", [])) == expected
                    ):
                        return
        time.sleep(0.01)
    raise RuntimeError(
        "timed out waiting for the first queued cohort to reach layer zero: "
        f"request_ids={request_ids} trace={path}"
    )


def trace_path() -> Path:
    value = os.environ.get("SGLANG_ASAP_TRACE_PATH")
    if not value:
        raise RuntimeError(
            "SGLANG_ASAP_TRACE_PATH is required for deterministic request admission"
        )
    return Path(value)


def flatten_response(response: Any) -> list[dict[str, Any]]:
    if isinstance(response, list):
        return response
    if isinstance(response, dict):
        if isinstance(response.get("data"), list):
            return response["data"]
        return [response]
    raise ValueError(f"unexpected response type: {type(response).__name__}")


def response_semantics(response: Any) -> list[dict[str, Any]]:
    """Keep the small semantic payload needed to diagnose digest mismatches."""
    semantic = []
    for item in flatten_response(response):
        semantic.append(
            {
                "text": item.get("text"),
                "token_ids": item.get("output_ids")
                or item.get("meta_info", {}).get("output_token_logprobs"),
                "finish_reason": item.get("meta_info", {}).get("finish_reason"),
            }
        )
    return semantic


def response_digest(response: Any) -> str:
    """Hash semantic output fields for cross-server equivalence checks."""
    semantic = response_semantics(response)
    encoded = json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def payload_audit(payload: dict[str, Any], reusable_tokens: int) -> dict[str, Any]:
    prefixes = [
        hashlib.sha256(
            json.dumps(tokens[:reusable_tokens], separators=(",", ":")).encode()
        ).hexdigest()
        for tokens in payload["input_ids"]
    ]
    return {
        "request_ids": list(payload["rid"]),
        "reusable_prefix_sha256": prefixes,
        "no_intra_batch_sharing": len(prefixes) == len(set(prefixes)),
        "duplicate_prefix_count": len(prefixes) - len(set(prefixes)),
    }


def cache_sources(item: dict[str, Any]) -> tuple[int, int]:
    details = item.get("meta_info", {}).get("cached_tokens_details") or {}
    return int(details.get("device", 0)), int(details.get("host", 0))


def validate_cache_source(
    response: Any, *, server: str, expected_tokens: int, batch_size: int
) -> list[dict[str, int]]:
    items = flatten_response(response)
    if len(items) != batch_size:
        raise RuntimeError(
            f"expected {batch_size} batch outputs, received {len(items)}"
        )
    sources = []
    for item in items:
        device_tokens, host_tokens = cache_sources(item)
        if server == "hbm_oracle":
            valid = device_tokens == expected_tokens and host_tokens == 0
            expected_retrievable = expected_tokens
        elif server == "jit_sglang_hicache":
            expected_retrievable = expected_tokens
            valid = 0 <= device_tokens + host_tokens <= expected_tokens
        elif server == "lmcache":
            expected_retrievable = (
                expected_tokens // LMCACHE_CHUNK_TOKENS * LMCACHE_CHUNK_TOKENS
            )
            valid = (
                device_tokens + host_tokens == expected_retrievable
            )
        else:
            expected_retrievable = expected_tokens
            valid = host_tokens == expected_tokens and device_tokens == 0
        if not valid:
            raise RuntimeError(
                "cache-source invariant failed: "
                f"server={server} expected_tokens={expected_tokens} "
                f"device={device_tokens} host={host_tokens}"
            )
        sources.append(
            {
                "device_tokens": device_tokens,
                "host_tokens": host_tokens,
                "expected_retrievable_tokens": expected_retrievable,
            }
        )
    return sources


def workload_measurements(
    *, k: int, batch_size: int, client_ms: float,
    sources: list[dict[str, int]],
) -> dict[str, Any]:
    f = fresh_blocks(k)
    fresh_token_count = workload_fresh_tokens(k)
    total_tokens_per_request = (k + f) * PAGE_SIZE
    cache_hit_tokens = sum(
        min(
            k * PAGE_SIZE,
            int(source["device_tokens"]) + int(source["host_tokens"]),
        )
        for source in sources
    )
    total_prompt_tokens = batch_size * total_tokens_per_request
    fresh_computed_tokens = total_prompt_tokens - cache_hit_tokens
    duration_seconds = client_ms / 1000
    return {
        "K": k,
        "K_reuse_blocks": k,
        "F": f,
        "F_new_blocks": f,
        "T_total_blocks": k + f,
        "rho_prompt": k / (k + f),
        "logical_tokens": total_prompt_tokens,
        "reusable_tokens": batch_size * k * PAGE_SIZE,
        "fresh_tokens": batch_size * fresh_token_count,
        "K_cache_hit_tokens": cache_hit_tokens,
        "F_computed_tokens": fresh_computed_tokens,
        "rho_cache_hit": cache_hit_tokens / total_prompt_tokens,
        "client_logical_tokens_per_s": total_prompt_tokens / duration_seconds,
        "client_reused_tokens_per_s": cache_hit_tokens / duration_seconds,
        "client_fresh_tokens_per_s": fresh_computed_tokens / duration_seconds,
    }


def flush_cache(base_url: str, timeout: float) -> None:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/flush_cache?timeout=30", data=b"", method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError("cache flush failed")


def evict_device_cache(base_url: str, timeout: float, *, retain_device: bool = False,
                       finalize_trace: bool = False) -> int:
    if finalize_trace and not retain_device:
        raise ValueError("trace finalization must retain device KV")
    deadline = time.monotonic() + timeout
    while True:
        request = urllib.request.Request(
            base_url.rstrip("/") + "/asap_evict_device_cache"
            + ("?retain_device=true" if retain_device else "")
            + ("&finalize_trace=true" if finalize_trace else ""),
            data=b"",
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read())
        if result.get("success"):
            return int(result["num_tokens_evicted"])
        message = result.get("message") or "research device KV eviction failed"
        if "requires an idle scheduler" not in message:
            raise RuntimeError(message)
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"timed out waiting to demote idle device KV: {message}"
            )
        time.sleep(0.05)


def apply_pressure(
    *, base_url: str, total_tokens: int, max_context: int, batch_size: int,
    timeout: float, label: str,
) -> int:
    if total_tokens <= 0:
        raise ValueError("non-oracle variants require positive demotion pressure")
    chunk = max(PAGE_SIZE, (max_context - 2 * PAGE_SIZE) // PAGE_SIZE * PAGE_SIZE)
    moved = 0
    sequence = 0
    while moved < total_tokens:
        lengths = [min(chunk, total_tokens - moved - lane * chunk) for lane in range(batch_size)]
        lengths = [length for length in lengths if length > 0]
        payload = {
            "input_ids": [
                fabricate_tokens(f"pressure:{label}:{sequence}:{lane}", length)
                for lane, length in enumerate(lengths)
            ],
            "rid": [f"pressure-{label}-{sequence}-{lane}" for lane in range(len(lengths))],
            "sampling_params": {"max_new_tokens": 1, "temperature": 0, "ignore_eos": True},
            "stream": False,
        }
        post_json(base_url.rstrip("/") + "/generate", payload, timeout)
        moved += sum(lengths)
        sequence += 1
    return moved


def prepare_point(
    args: argparse.Namespace, k: int, repetitions: list[int]
) -> int:
    flush_cache(args.base_url, args.timeout)
    endpoint = args.base_url.rstrip("/") + "/generate"
    for repetition in repetitions:
        seed = point_payload(
            server=args.server,
            sweep=args.sweep,
            batch_size=args.batch_size,
            k=k,
            repetition=repetition,
            phase="seed",
        )
        post_json(endpoint, seed, args.timeout)

    if args.server == "hbm_oracle":
        if os.environ.get("ASAP_COMPARISON_CONTRACT"):
            evict_device_cache(args.base_url, args.timeout, retain_device=True)
        return 0
    if args.demotion_method == "device_evict":
        return evict_device_cache(args.base_url, args.timeout)
    return apply_pressure(
        base_url=args.base_url,
        total_tokens=args.demotion_tokens,
        max_context=args.max_context,
        batch_size=args.pressure_batch_size,
        timeout=args.timeout,
        label=f"{args.server}-{args.sweep}-b{args.batch_size}-k{k}-{repetitions[0]}",
    )


def measure_group(
    args: argparse.Namespace,
    k: int,
    repetitions: list[int],
    pressure_tokens: int,
) -> list[dict]:
    endpoint = args.base_url.rstrip("/") + "/generate"

    payloads = [
        point_payload(
            server=args.server,
            sweep=args.sweep,
            batch_size=args.batch_size,
            k=k,
            repetition=repetition,
            phase="reuse",
        )
        for repetition in repetitions
    ]
    combined_payload = dict(payloads[0])
    combined_payload["input_ids"] = [
        tokens for payload in payloads for tokens in payload["input_ids"]
    ]
    combined_payload["rid"] = [rid for payload in payloads for rid in payload["rid"]]
    offset = trace_offset(trace_path()) if os.environ.get("ASAP_COMPARISON_CONTRACT") else 0
    response, group_client_ms = post_json(endpoint, combined_payload, args.timeout)
    response_items = flatten_response(response)
    expected_items = args.batch_size * len(repetitions)
    if len(response_items) != expected_items:
        raise RuntimeError(
            f"expected {expected_items} grouped outputs, received {len(response_items)}"
        )

    rows = []
    for index, (repetition, payload) in enumerate(zip(repetitions, payloads)):
        check_runtime_measurement(payload, offset=offset,
                                  fresh_tokens=args.batch_size * fresh_blocks(k) * PAGE_SIZE)
        start = index * args.batch_size
        items = response_items[start : start + args.batch_size]
        e2e_values = [
            float(item.get("meta_info", {}).get("e2e_latency", 0.0)) * 1000
            for item in items
        ]
        client_ms = max(e2e_values, default=group_client_ms)
        sources = validate_cache_source(
            items,
            server=args.server,
            expected_tokens=k * PAGE_SIZE,
            batch_size=args.batch_size,
        )
        rows.append({
            "schema_version": "asap_prefetch_client.v3",
            "server": args.server,
            "sweep": args.sweep,
            "B": args.batch_size,
            "repetition": repetition,
            "retained": repetition >= 0,
            "client_batch_ms": client_ms,
            "request_e2e_ms": e2e_values,
            **workload_measurements(
                k=k,
                batch_size=args.batch_size,
                client_ms=client_ms,
                sources=sources,
            ),
            "cache_sources": sources,
            "demotion_method": args.demotion_method,
            "pressure_tokens": (
                pressure_tokens if args.demotion_method == "pressure" else 0
            ),
            "device_evicted_tokens": (
                pressure_tokens if args.demotion_method == "device_evict" else 0
            ),
            "response_semantics": response_semantics(items),
            "response_sha256": response_digest(items),
            **payload_audit(payload, k * PAGE_SIZE),
        })
        rows[-1]["has_lookahead_predecessor"] = index > 0
        rows[-1]["lookahead_predecessor_repetition"] = (
            repetitions[index - 1] if index > 0 else None
        )
    return rows


def run_transition_sequence(
    args: argparse.Namespace, sequence: list[int], repetitions: list[int]
) -> list[dict]:
    """Seed once, then preserve the ordered large/small transition stream."""
    endpoint = args.base_url.rstrip("/") + "/generate"
    rows = []
    repetition_cohorts = [[repetition] for repetition in repetitions]
    for cohort in repetition_cohorts:
        flush_cache(args.base_url, args.timeout)
        for repetition in cohort:
            for position, k in enumerate(sequence):
                seed = point_payload(
                    server=args.server,
                    sweep="big_small_big",
                    batch_size=args.batch_size,
                    k=k,
                    repetition=repetition,
                    phase="seed",
                    sequence_position=position,
                )
                post_json(endpoint, seed, args.timeout)
        pressure_tokens = 0
        if args.server == "hbm_oracle" and os.environ.get("ASAP_COMPARISON_CONTRACT"):
            evict_device_cache(args.base_url, args.timeout, retain_device=True)
        if args.server != "hbm_oracle":
            if args.demotion_method == "device_evict":
                pressure_tokens = evict_device_cache(args.base_url, args.timeout)
            else:
                pressure_tokens = apply_pressure(
                    base_url=args.base_url,
                    total_tokens=args.demotion_tokens,
                    max_context=args.max_context,
                    batch_size=args.pressure_batch_size,
                    timeout=args.timeout,
                    label=(
                        f"{args.server}-big-small-big-b{args.batch_size}-"
                        f"cohort{cohort[0]}-{cohort[-1]}"
                    ),
                )
        for repetition in cohort:
            def measure_position(position: int) -> dict:
                k = sequence[position]
                payload = point_payload(
                    server=args.server,
                    sweep="big_small_big",
                    batch_size=args.batch_size,
                    k=k,
                    repetition=repetition,
                    phase="reuse",
                    sequence_position=position,
                )
                offset = trace_offset(trace_path()) if os.environ.get("ASAP_COMPARISON_CONTRACT") else 0
                response, client_ms = post_json(endpoint, payload, args.timeout)
                check_runtime_measurement(payload, offset=offset,
                                          fresh_tokens=args.batch_size * fresh_blocks(k) * PAGE_SIZE)
                sources = validate_cache_source(
                    response,
                    server=args.server,
                    expected_tokens=k * PAGE_SIZE,
                    batch_size=args.batch_size,
                )
                previous_k = sequence[position - 1] if position else None
                if previous_k is None:
                    transition = "start"
                elif k > previous_k:
                    transition = "small_to_large"
                elif k < previous_k:
                    transition = "large_to_small"
                else:
                    transition = "same"
                return {
                        "schema_version": "asap_prefetch_client.v3",
                        "server": args.server,
                        "sweep": "big_small_big",
                        "B": args.batch_size,
                        "sequence_position": position,
                        "transition": transition,
                        "repetition": repetition,
                        "retained": repetition >= 0,
                        "has_lookahead_predecessor": (
                            position > 0
                        ),
                        "lookahead_predecessor_position": (
                            position - 1
                            if position > 0
                            else None
                        ),
                        "client_batch_ms": client_ms,
                        "request_e2e_ms": [
                            float(
                                item.get("meta_info", {}).get(
                                    "e2e_latency", client_ms / 1000
                                )
                            )
                            * 1000
                            for item in flatten_response(response)
                        ],
                        **workload_measurements(
                            k=k,
                            batch_size=args.batch_size,
                            client_ms=client_ms,
                            sources=sources,
                        ),
                        "cache_sources": sources,
                        "demotion_method": args.demotion_method,
                        "pressure_tokens": (
                            pressure_tokens
                            if args.demotion_method == "pressure"
                            else 0
                        ),
                        "device_evicted_tokens": (
                            pressure_tokens
                            if args.demotion_method == "device_evict"
                            else 0
                        ),
                        "response_semantics": response_semantics(response),
                        "response_sha256": response_digest(response),
                        **payload_audit(payload, k * PAGE_SIZE),
                    }

            # Admit the first cohort before queueing its successor. Together
            # with max_running_requests=B this preserves homogeneous FCFS
            # cohorts while keeping one r+B batch available for lookahead.
            with ThreadPoolExecutor(max_workers=2) as executor:
                admission_trace = trace_path()
                offset = trace_offset(admission_trace)
                pending = {0: executor.submit(measure_position, 0)}
                if len(sequence) > 1:
                    first_payload = point_payload(
                        server=args.server,
                        sweep="big_small_big",
                        batch_size=args.batch_size,
                        k=sequence[0],
                        repetition=repetition,
                        phase="reuse",
                        sequence_position=0,
                    )
                    wait_for_layer_zero(
                        admission_trace,
                        first_payload["rid"],
                        offset=offset,
                        timeout=args.timeout,
                    )
                    pending[1] = executor.submit(measure_position, 1)
                next_position = len(pending)
                for position in range(len(sequence)):
                    rows.append(pending.pop(position).result())
                    if next_position < len(sequence):
                        pending[next_position] = executor.submit(
                            measure_position, next_position
                        )
                        next_position += 1
    return rows


def run_group(args: argparse.Namespace, k: int, repetitions: list[int]) -> list[dict]:
    pressure_tokens = prepare_point(args, k, repetitions)
    return measure_group(args, k, repetitions, pressure_tokens)


def chunks(values: list[int], size: int) -> list[list[int]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def infer_hbm_token_capacity(server_info: dict[str, Any]) -> int:
    for field in ("max_total_num_tokens", "max_total_tokens"):
        value = server_info.get(field)
        if isinstance(value, int) and value > 0:
            return value
    for state in server_info.get("internal_states", []):
        for field in ("max_total_num_tokens", "max_total_tokens"):
            value = state.get(field) if isinstance(state, dict) else None
            if isinstance(value, int) and value > 0:
                return value
    raise RuntimeError("server_info did not expose the HBM KV token capacity")


def infer_kv_cache_gb(server_info: dict[str, Any]) -> float:
    candidates = [server_info, *server_info.get("internal_states", [])]
    for candidate in candidates:
        memory_usage = candidate.get("memory_usage", {})
        value = memory_usage.get("kvcache") if isinstance(memory_usage, dict) else None
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    raise RuntimeError("server_info did not expose the HBM KV cache size")


def host_seed_token_budget(
    server_info: dict[str, Any], *, host_cache_gb: float, demotion_tokens: int
) -> int:
    hbm_tokens = infer_hbm_token_capacity(server_info)
    kv_cache_gb = infer_kv_cache_gb(server_info)
    host_tokens = math.floor(host_cache_gb / kv_cache_gb * hbm_tokens)
    return max(0, math.floor(0.90 * host_tokens) - demotion_tokens)


def host_limited_maximum_k(
    seed_token_budget: int,
    *,
    sweep: str,
    preparation_cohort_size: int,
    batch_size: int,
) -> int:
    large_values_per_repetition = 2 if sweep == "big_small_big" else 1
    preparation_repetitions = 1 if sweep == "big_small_big" else preparation_cohort_size
    per_request_token_budget = math.floor(
        seed_token_budget
        / (
            large_values_per_repetition
            * preparation_repetitions
            * batch_size
        )
    )
    return maximum_k_for_prompt_budget(per_request_token_budget)


def maximum_k_for_prompt_budget(token_budget: int) -> int:
    """Largest 16-block-aligned K whose derived-F prompt fits token_budget."""
    candidate = token_budget // PAGE_SIZE // 16 * 16
    while candidate >= 16:
        prompt_tokens = (candidate + fresh_blocks(candidate)) * PAGE_SIZE
        if prompt_tokens + MAX_NEW_TOKENS <= token_budget:
            return candidate
        candidate -= 16
    return 0


def four_hour_k_values(maximum_k: int) -> list[int]:
    """Log-spaced monotonic anchors for the four-hour full-study profile."""
    return sorted({16, min(64, maximum_k), min(256, maximum_k), maximum_k})


def pack_measurement_groups(
    groups: list[list[int]], preparation_cohort_size: int
) -> list[list[list[int]]]:
    cohorts: list[list[list[int]]] = []
    for group in groups:
        if (
            not cohorts
            or sum(len(item) for item in cohorts[-1]) + len(group)
            > preparation_cohort_size
        ):
            cohorts.append([])
        cohorts[-1].append(group)
    return cohorts


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one isolated ASAP prefetch study server.")
    parser.add_argument("--server", choices=RUNNER_SERVERS, required=True)
    parser.add_argument(
        "--sweep", choices=("monotonic", "big_small_big"), required=True
    )
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument(
        "--maximum-k", type=int, default=-1,
        help="Terminal K; -1 derives it from context and 85%% of HBM KV capacity",
    )
    parser.add_argument("--k-values", help="Comma-separated override")
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--preparation-cohort-size", type=int, default=2)
    parser.add_argument("--host-cache-gb", type=float, default=80)
    parser.add_argument(
        "--demotion-tokens", type=int, default=-1,
        help="Pressure tokens; -1 derives 110%% of the server HBM KV capacity",
    )
    parser.add_argument("--pressure-batch-size", type=int, default=4)
    parser.add_argument(
        "--demotion-method",
        choices=("pressure", "device_evict"),
        default="pressure",
    )
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument(
        "--max-batch-prefill-tokens",
        type=int,
        default=131072,
        help="Activation-safe total prompt-token cap for one exact cohort.",
    )
    parser.add_argument("--hbm-safe-fraction", type=float, default=0.85)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--jit-two-hour-profile",
        action="store_true",
        help="Use K={16,256,Kmax} and the short Kmax,16,Kmax transition.",
    )
    parser.add_argument(
        "--allow-page-granular-k",
        action="store_true",
        help="Allow any positive K for JIT calibration; evaluation remains 16-block aligned.",
    )
    parser.add_argument(
        "--four-hour-profile",
        action="store_true",
        help="Use monotonic K={16,64,256,Kmax}; transition remains Kmax,16,Kmax.",
    )
    parser.add_argument(
        "--short-transition",
        action="store_true",
        help="Use Kmax,16,Kmax without reducing the monotonic K ladder.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if (
        args.server != "hbm_oracle"
        and args.demotion_method == "pressure"
        and args.demotion_tokens == 0
    ):
        parser.error("DRAM variants require nonzero --demotion-tokens")
    if args.group_size < 2:
        parser.error("--group-size must be at least 2 to exercise cross-request lookahead")
    if args.preparation_cohort_size < args.group_size:
        parser.error("--preparation-cohort-size must be at least --group-size")
    args.output.mkdir(parents=True, exist_ok=True)
    server_info = None
    host_seed_budget = None
    if not args.dry_run:
        server_info = get_json(args.base_url.rstrip("/") + "/server_info", args.timeout)
        if os.environ.get("ASAP_COMPARISON_CONTRACT"):
            from benchmarking.asap_prefetch.contract import (
                CONTRACT_ID, validate_runtime_settings,
            )
            if os.environ["ASAP_COMPARISON_CONTRACT"] != CONTRACT_ID:
                parser.error("unknown comparison contract")
            validate_runtime_settings(server_info)
        comparison_pressure_tokens = math.ceil(
            1.10 * infer_hbm_token_capacity(server_info)
        )
        if args.server != "hbm_oracle" and args.demotion_method == "device_evict":
            args.demotion_tokens = 0
        elif args.server != "hbm_oracle" and args.demotion_tokens < 0:
            args.demotion_tokens = comparison_pressure_tokens
        elif args.server == "hbm_oracle":
            args.demotion_tokens = 0
        if args.maximum_k < 0:
            capacity = infer_hbm_token_capacity(server_info)
            active_token_budget = math.floor(
                args.hbm_safe_fraction
                * capacity
                / (args.group_size * args.batch_size)
            )
            active_limit = maximum_k_for_prompt_budget(active_token_budget)
            context_limit = maximum_k_for_prompt_budget(args.max_context)
            batch_prefill_limit = maximum_k_for_prompt_budget(
                args.max_batch_prefill_tokens // args.batch_size
                + MAX_NEW_TOKENS
            )
            args.maximum_k = min(
                active_limit,
                context_limit,
                batch_prefill_limit,
            )
        host_seed_budget = host_seed_token_budget(
            server_info,
            host_cache_gb=args.host_cache_gb,
            demotion_tokens=(
                comparison_pressure_tokens
                if args.demotion_method == "pressure"
                else 0
            ),
        )
        host_limit = host_limited_maximum_k(
            host_seed_budget,
            sweep=args.sweep,
            preparation_cohort_size=args.preparation_cohort_size,
            batch_size=args.batch_size,
        )
        args.maximum_k = min(args.maximum_k, host_limit)
    elif args.maximum_k < 0:
        parser.error("--dry-run requires an explicit --maximum-k")

    requested_k = (
        [int(value) for value in args.k_values.split(",")]
        if args.k_values
        else (
            big_small_big_k_values(
                args.maximum_k,
                pilot=(
                    args.pilot
                    or args.short_transition
                    or args.jit_two_hour_profile
                ),
            )
            if args.sweep == "big_small_big"
            else (
                sorted({16, min(256, args.maximum_k), args.maximum_k})
                if args.pilot or args.jit_two_hour_profile
                else (
                    four_hour_k_values(args.maximum_k)
                    if args.four_hour_profile
                    else k_values(args.sweep, args.maximum_k)
                )
            )
        )
    )
    valid_k = [
        k
        for k in requested_k
        if k >= (1 if args.allow_page_granular_k else 16)
        and (args.allow_page_granular_k or k % 16 == 0)
        and (k + fresh_blocks(k)) * PAGE_SIZE + MAX_NEW_TOKENS <= args.max_context
    ]
    if args.sweep != "big_small_big":
        valid_k = sorted(set(valid_k))
    if not valid_k:
        parser.error("no K value fits the configured model context and HBM budget")
    if server_info and os.environ.get("ASAP_COMPARISON_CONTRACT"):
        # Both arms seed the entire transition before measurement. Budget all
        # prefixes, fresh suffixes, and decode tails so the Oracle never needs
        # to evict a future prefix to serve an earlier cohort.
        cohort_k = sum(valid_k) if args.sweep == "big_small_big" else (
            max(valid_k) * args.preparation_cohort_size
        )
        cohort_count = len(valid_k) if args.sweep == "big_small_big" else (
            args.preparation_cohort_size
        )
        resident_tokens = args.batch_size * (
            2 * cohort_k * PAGE_SIZE + cohort_count * MAX_NEW_TOKENS
        )
        if resident_tokens > args.hbm_safe_fraction * infer_hbm_token_capacity(server_info):
            parser.error("paired seeded workload exceeds safe Oracle HBM capacity")
    manifest = {
        "comparison_contract": os.environ.get("ASAP_COMPARISON_CONTRACT"),
        "schema_version": "asap_prefetch_run.v3",
        "server": args.server,
        "sweep": args.sweep,
        "B": args.batch_size,
        "K_values": valid_k,
        "F_values": [fresh_blocks(k) for k in valid_k],
        "target_reuse_fraction": TARGET_REUSE_FRACTION,
        "fresh_blocks_rule": "K",
        "study_profile": (
            "jit_two_hour"
            if args.jit_two_hour_profile
            else ("four_hour" if args.four_hour_profile else "default")
        ),
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "group_size": args.group_size,
        "comparison_host_cache_gb": args.host_cache_gb,
        "host_seed_token_budget": host_seed_budget,
        "demotion_tokens": args.demotion_tokens,
        "demotion_method": args.demotion_method,
        "max_context": args.max_context,
        "max_batch_prefill_tokens": args.max_batch_prefill_tokens,
        "page_size": PAGE_SIZE,
        "cache_backend": args.server,
        "lmcache_chunk_tokens": (
            LMCACHE_CHUNK_TOKENS if args.server == "lmcache" else None
        ),
        "started_monotonic_ns": time.monotonic_ns(),
    }
    manifest_path = args.output / "run_manifest.json"
    write_manifest(manifest_path, manifest)
    if args.dry_run:
        print(json.dumps(manifest, indent=2), flush=True)
        return

    assert server_info is not None
    (args.output / "server_info.json").write_text(
        json.dumps(server_info, indent=2, sort_keys=True, default=str) + "\n"
    )
    rows_path = args.output / "client_measurements.jsonl"
    print(
        "Server trace: "
        f"{os.environ.get('SGLANG_ASAP_TRACE_PATH', 'not configured')}",
        flush=True,
    )

    with rows_path.open("w") as rows_file:
        if args.sweep == "big_small_big":
            warmup_rows = run_transition_sequence(
                args, valid_k, list(range(-args.warmups, 0))
            )
            retained_rows = run_transition_sequence(
                args, valid_k, list(range(args.repetitions))
            )
            for row in warmup_rows + retained_rows:
                rows_file.write(json.dumps(row, sort_keys=True) + "\n")
            rows_file.flush()
            print(
                f"Completed {args.server}/{args.sweep}/B={args.batch_size}: {args.output}"
            )
            manifest["completed_monotonic_ns"] = time.monotonic_ns()
            manifest["status"] = "complete"
            write_manifest(manifest_path, manifest)
            return
        warmups = list(range(-args.warmups, 0))
        retained = list(range(args.repetitions))
        retained_for_measurement = list(retained)
        if len(retained_for_measurement) % args.group_size == 1:
            retained_for_measurement.append(args.repetitions)
        measurement_groups = chunks(warmups, args.group_size) + chunks(
            retained_for_measurement, args.group_size
        )
        cohort_groups = pack_measurement_groups(
            measurement_groups, args.preparation_cohort_size
        )
        preparation_index = 0
        for k in valid_k:
            for groups in cohort_groups:
                preparation_index += 1
                cohort = [repetition for group in groups for repetition in group]
                print(
                    f"[{preparation_index}] seed K={k} repetitions={cohort}; "
                    "prepare matched cache residency",
                    flush=True,
                )
                pressure_tokens = prepare_point(args, k, cohort)
                for group in groups:
                    for row in measure_group(args, k, group, pressure_tokens):
                        if row["repetition"] >= args.repetitions:
                            continue
                        row["retained"] = row["repetition"] >= 0
                        rows_file.write(json.dumps(row, sort_keys=True) + "\n")
                    rows_file.flush()
        manifest["completed_monotonic_ns"] = time.monotonic_ns()
        manifest["status"] = "complete"
        write_manifest(manifest_path, manifest)
        print(f"Completed {args.server}/{args.sweep}/B={args.batch_size}: {args.output}")
        return

if __name__ == "__main__":
    main()
