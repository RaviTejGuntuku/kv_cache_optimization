#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
import statistics
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.asap_prefetch.accounting import causally_order_read_events
from benchmarking.asap_prefetch.raw import load_raw, read_jsonl
from benchmarking.asap_prefetch.workload import SERVERS, fresh_blocks
from benchmarking.asap_prefetch.contract import CONTRACT_ID, validate_runtime_settings
from benchmarking.asap_prefetch.measurement import prefill_latency_ms, validate_completion


COMPARISON_SERVER_FIELDS = (
    "model_path",
    "dtype",
    "kv_cache_dtype",
    "attention_backend",
    "prefill_attention_backend",
    "decode_attention_backend",
    "page_size",
    "schedule_policy",
    "mem_fraction_static",
    "context_length",
    "chunked_prefill_size",
    "max_prefill_tokens",
    "disable_piecewise_cuda_graph",
    "random_seed",
    "max_running_requests",
    "enable_hierarchical_cache",
    "enable_lmcache",
    "hicache_size",
    "hicache_write_policy",
    "hicache_io_backend",
    "hicache_mem_layout",
    "radix_eviction_policy",
)


def server_signature(info: dict) -> dict:
    internal = next(
        (row for row in info.get("internal_states", []) if isinstance(row, dict)),
        {},
    )
    return {
        field: internal.get(field, info.get(field))
        for field in COMPARISON_SERVER_FIELDS
    }


def validate_server_configurations(
    root: Path, clients: list[dict], servers: tuple[str, ...] = SERVERS
) -> list[dict]:
    observed: dict[tuple[str, int], dict] = {}
    for path in root.rglob("server_info.json"):
        directory = path.parent.parent.name
        match = re.fullmatch(r"(.+)__b(\d+)", directory)
        if not match:
            continue
        observed[(match.group(1), int(match.group(2)))] = server_signature(
            json.loads(path.read_text())
        )
    failures = []
    for batch_size in sorted({int(row["B"]) for row in clients}):
        expected = observed.get(("hbm_oracle", batch_size))
        if expected is None:
            failures.append(
                {
                    "invariant": "server_configuration_present",
                    "server": "hbm_oracle",
                    "B": batch_size,
                }
            )
            continue
        for server in servers:
            signature = observed.get((server, batch_size))
            if signature is None:
                failures.append(
                    {
                        "invariant": "server_configuration_present",
                        "server": server,
                        "B": batch_size,
                    }
                )
            elif signature != expected:
                failures.append(
                    {
                        "invariant": "matched_server_configuration",
                        "server": server,
                        "B": batch_size,
                        "mismatches": {
                            field: {"oracle": expected[field], "observed": signature[field]}
                            for field in COMPARISON_SERVER_FIELDS
                            if signature[field] != expected[field]
                        },
                    }
                )
    return failures


def trial_key(row: dict) -> tuple:
    return (
        row["server"], row["sweep"], int(row["B"]), int(row["K"]),
        int(row["repetition"]), row.get("sequence_position"),
    )


def point_key(row: dict) -> tuple:
    return (
        row["sweep"], int(row["B"]), int(row["K"]),
        row.get("sequence_position"), int(row["repetition"]),
    )


def request_fields(request_id: str) -> dict[str, object]:
    fields: dict[str, object] = {"request_id": request_id}
    if not request_id.startswith("asap|"):
        return fields
    for item in request_id.split("|")[1:]:
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        fields[key] = int(value) if key in {
            "b", "k", "f", "rep", "lane", "ordinal", "position"
        } else value
    return fields


def validate_layer_zero_batches(
    clients: list[dict], all_events: list[dict]
) -> list[dict]:
    failures: list[dict] = []
    expected_by_ids = {
        frozenset(row["request_ids"]): row
        for row in clients
        if row.get("request_ids")
    }
    seen: set[frozenset[str]] = set()
    transition_order: dict[tuple, list[int]] = defaultdict(list)
    for event in all_events:
        if event.get("event") != "layer_compute" or int(event.get("layer", -1)) != 0:
            continue
        request_ids = list(event.get("request_ids", []))
        if not request_ids or any(
            not request_id.startswith("asap|") for request_id in request_ids
        ):
            continue
        identity = frozenset(request_ids)
        parsed = [request_fields(request_id) for request_id in request_ids]
        if any(item.get("phase") != "reuse" for item in parsed):
            continue
        signatures = {
            tuple(item.get(field) for field in ("server", "sweep", "b", "k", "rep", "position"))
            for item in parsed
        }
        lanes = {item.get("lane") for item in parsed}
        batch_size = parsed[0].get("b") if parsed else None
        if (
            len(signatures) != 1
            or not isinstance(batch_size, int)
            or len(request_ids) != batch_size
            or lanes != set(range(batch_size))
        ):
            failures.append(
                {
                    "invariant": "homogeneous_layer0_batch",
                    "request_ids": request_ids,
                }
            )
            continue
        if identity in expected_by_ids:
            seen.add(identity)
        signature = next(iter(signatures))
        server, sweep, b_value, _k, repetition, position = signature
        if sweep == "big_small_big" and isinstance(position, int):
            order = transition_order[(server, b_value, repetition)]
            if not order or order[-1] != position:
                order.append(position)

    for identity, row in expected_by_ids.items():
        if identity not in seen:
            failures.append(
                {
                    "invariant": "exact_layer0_cohort",
                    "trial": trial_key(row),
                    "request_ids": sorted(identity),
                }
            )
    expected_order: dict[tuple, list[int]] = defaultdict(list)
    for row in clients:
        if row.get("sweep") == "big_small_big":
            expected_order[(row["server"], int(row["B"]), int(row["repetition"]))].append(
                int(row["sequence_position"])
            )
    for identity, positions in expected_order.items():
        expected = sorted(positions)
        observed = transition_order.get(identity, [])
        if observed != expected:
            failures.append(
                {
                    "invariant": "transition_sequence_order",
                    "trial": identity,
                    "expected": expected,
                    "observed": observed,
                }
            )
    return failures


def validate(
    root: Path,
    *,
    max_full_seconds: float,
    observed_wall_seconds: float | None,
    enforce_full_projection: bool = True,
    projection_key: str = "B_1_4_16_32_full_transition",
) -> dict:
    clients, all_events = load_raw(root)
    clients = [row for row in clients if row.get("retained", True)]
    events = [
        row for row in all_events
        if row.get("event") == "trace_error"
        or (
            row.get("phase") == "reuse"
            and all(field in row for field in ("server", "sweep", "B", "K", "repetition"))
        )
    ]
    failures: list[dict] = []
    warnings: list[dict] = []
    sharing_diagnostics: list[dict] = []
    failures.extend(validate_layer_zero_batches(clients, all_events))
    failures.extend(validate_server_configurations(root, clients))
    manifests = [json.loads(path.read_text()) for path in root.rglob("run_manifest.json")]
    paired_contract = bool(manifests) and all(
        item.get("comparison_contract") == CONTRACT_ID for item in manifests
    )
    if paired_contract:
        if {row["server"] for row in clients} != set(SERVERS):
            failures.append({"invariant": "exact_comparison_arms"})
        for path in root.rglob("server_info.json"):
            try:
                validate_runtime_settings(json.loads(path.read_text()))
            except ValueError as error:
                failures.append({"invariant": "paired_runtime_contract", "detail": str(error)})
        for manifest in manifests:
            expected = {
                (manifest["server"], manifest["sweep"], int(manifest["B"]), int(k), rep,
                 pos if manifest["sweep"] == "big_small_big" else None)
                for pos, k in enumerate(manifest["K_values"])
                for rep in range(int(manifest["repetitions"]))
            }
            observed_trials = {trial_key(row) for row in clients
                               if (row["server"], row["sweep"], row["B"]) ==
                               (manifest["server"], manifest["sweep"], manifest["B"])}
            if expected != observed_trials or manifest.get("status") != "complete":
                failures.append({"invariant": "complete_declared_matrix",
                                 "server": manifest["server"], "B": manifest["B"],
                                 "sweep": manifest["sweep"],
                                 "missing": sorted(map(str, expected - observed_trials)),
                                 "extra": sorted(map(str, observed_trials - expected))})

    event_names: dict[tuple, set[str]] = defaultdict(set)
    event_backends: dict[tuple, set[str]] = defaultdict(set)
    events_by_trial: dict[tuple, list[dict]] = defaultdict(list)
    for event in events:
        if event.get("event") == "trace_error":
            failures.append({"invariant": "trace_error", "row": event})
            continue
        identity = trial_key(event)
        event_names[identity].add(str(event.get("event")))
        events_by_trial[identity].append(event)
        if event.get("backend"):
            event_backends[identity].add(str(event["backend"]))

    raw_occupancy: dict[str, int] = defaultdict(int)
    raw_write_occupancy: dict[str, int] = defaultdict(int)
    for path in root.rglob("server_events.jsonl"):
        raw_rows = read_jsonl(path)
        if paired_contract and (not raw_rows or raw_rows[-1].get("event") != "trace_finalized"
                                or raw_rows[-1].get("pending_cuda_events") != 0):
            failures.append({"invariant": "trace_finalized_before_shutdown", "event_log": str(path)})
        read_state_bytes: dict[str, int] = defaultdict(int)
        write_state_bytes = 0
        read_rows = [
            {
                **event,
                "timestamp_ns": int(event.get("timestamp_ns", 0)),
                "state": str(event.get("state")),
            }
            for event in raw_rows
            if event.get("event") == "read_buffer_delta"
        ]
        for event in causally_order_read_events(read_rows):
            raw_occupancy[str(path)] += int(event.get("delta_bytes", 0))
            state = str(event.get("state"))
            read_state_bytes[state] += int(event.get("delta_bytes", 0))
            if read_state_bytes[state] < 0:
                failures.append(
                    {
                        "invariant": "read_buffer_never_negative",
                        "event_log": str(path),
                        "state": state,
                        "timestamp_ns": event.get("timestamp_ns"),
                        "bytes": read_state_bytes[state],
                    }
                )
        for event in sorted(raw_rows, key=lambda row: int(row.get("timestamp_ns", 0))):
            if event.get("event") == "write_buffer_delta":
                raw_write_occupancy[str(path)] += int(event.get("delta_bytes", 0))
                write_state_bytes += int(event.get("delta_bytes", 0))
                if write_state_bytes < 0:
                    failures.append(
                        {
                            "invariant": "write_buffer_never_negative",
                            "event_log": str(path),
                            "timestamp_ns": event.get("timestamp_ns"),
                            "bytes": write_state_bytes,
                        }
                    )
    for path, final_bytes in raw_occupancy.items():
        if final_bytes != 0:
            failures.append(
                {
                    "invariant": "read_buffer_returns_to_zero",
                    "event_log": path,
                    "final_bytes": final_bytes,
                }
            )
    for path, final_bytes in raw_write_occupancy.items():
        if final_bytes != 0:
            failures.append(
                {
                    "invariant": "write_buffer_returns_to_zero",
                    "event_log": path,
                    "final_bytes": final_bytes,
                }
            )

    for row in clients:
        identity = trial_key(row)
        if row["server"] != "hbm_oracle" and not isinstance(
            row.get("has_lookahead_predecessor"), bool
        ):
            failures.append(
                {
                    "invariant": "lookahead_predecessor_declared",
                    "trial": identity,
                }
            )
        expected_logical_tokens = int(row["B"]) * (
            int(row["K"]) + int(row.get("F", row.get("F_new_blocks", -1)))
        ) * 16
        cache_sources = row.get("cache_sources", [])
        if len(cache_sources) != int(row["B"]):
            failures.append(
                {
                    "invariant": "cache_source_count",
                    "trial": identity,
                    "expected": int(row["B"]),
                    "observed": len(cache_sources),
                }
            )
        observed_hit_tokens = sum(
            min(
                int(row["K"]) * 16,
                int(source.get("device_tokens", 0))
                + int(source.get("host_tokens", 0)),
            )
            for source in cache_sources
        )
        token_mismatches = {
            field: {"expected": expected, "observed": row.get(field)}
            for field, expected in (
                ("logical_tokens", expected_logical_tokens),
                ("K_cache_hit_tokens", observed_hit_tokens),
                ("F_computed_tokens", expected_logical_tokens - observed_hit_tokens),
            )
            if int(row.get(field, -1)) != expected
        }
        if token_mismatches:
            failures.append(
                {
                    "invariant": "exact_token_denominators",
                    "trial": identity,
                    "mismatches": token_mismatches,
                }
            )
        prefixes = row.get("reusable_prefix_sha256", [])
        if (
            not row.get("no_intra_batch_sharing")
            or len(prefixes) != int(row["B"])
            or len(prefixes) != len(set(prefixes))
        ):
            diagnostic = {
                "invariant": "intra_batch_sharing_observed",
                "trial": identity,
                "batch_size": int(row["B"]),
                "distinct_prefixes": len(set(prefixes)),
                "duplicate_prefixes": max(0, len(prefixes) - len(set(prefixes))),
            }
            sharing_diagnostics.append(diagnostic)
            warnings.append(diagnostic)
        expected_f = fresh_blocks(int(row["K"]))
        if int(row.get("F", row.get("F_new_blocks", -1))) != expected_f:
            failures.append(
                {
                    "invariant": "derived_fresh_blocks",
                    "trial": identity,
                    "expected_F": expected_f,
                    "observed_F": row.get("F", row.get("F_new_blocks")),
                }
            )
        required = {"layer_compute", "prefill_admitted", "prefill_forward"}
        if paired_contract:
            required.add("prefill_completed")
            try:
                validate_completion(events_by_trial.get(identity, []),
                                    batch_size=int(row["B"]),
                                    fresh_tokens=int(row["F_computed_tokens"]))
            except (ValueError, KeyError, TypeError) as exc:
                failures.append({"invariant": "same_clock_prefill_latency",
                                 "trial": identity, "error": str(exc)})
            if any(e.get("clock") != "cuda" for e in events_by_trial.get(identity, [])
                   if e.get("event") in {"read_buffer_delta", "h2d_transfer", "kv_arrival_stall"}):
                failures.append({"invariant": "same_clock_transfer_accounting", "trial": identity})
            completed = [e for e in events_by_trial.get(identity, [])
                         if e.get("event") == "prefill_completed"]
            layers = {e.get("num_layers") for e in completed}
            if len(layers) == 1 and isinstance(next(iter(layers)), int):
                expected_layers = {(lane, layer) for lane in range(int(row["B"]))
                                   for layer in range(next(iter(layers)))}
                observed_layers = [(e.get("lane"), e.get("layer"))
                                   for e in events_by_trial.get(identity, [])
                                   if e.get("event") == "layer_compute"]
                if set(observed_layers) != expected_layers or len(observed_layers) != len(expected_layers):
                    failures.append({"invariant": "exact_layer_coverage", "trial": identity})
            else:
                failures.append({"invariant": "declared_model_layers", "trial": identity})
        requires_transfer = row["server"] != "hbm_oracle" and not (
            row["server"] == "lmcache" and int(row["K"]) * 16 < 256
        )
        if requires_transfer:
            required |= {
                "h2d_transfer", "kv_arrival_stall", "controller_submit",
                "read_buffer_delta",
            }
        absent = sorted(required - event_names.get(identity, set()))
        if absent:
            failures.append(
                {"invariant": "required_events", "trial": identity, "missing": absent}
            )
        if row["server"] == "hbm_oracle" and any(
            event.get("event") in {"h2d_transfer", "kv_arrival_stall"}
            for event in events_by_trial.get(identity, [])
        ):
            failures.append(
                {"invariant": "oracle_has_no_timed_transfer", "trial": identity}
            )
        prefill = [
            event
            for event in events_by_trial.get(identity, [])
            if event.get("event") == "prefill_forward"
        ]
        prefill_intervals = {
            (
                event.get("timestamp_ns"),
                event.get("end_timestamp_ns"),
                event.get("clock"),
                event.get("timing_scope"),
            )
            for event in prefill
        }
        admitted = [
            event
            for event in events_by_trial.get(identity, [])
            if event.get("event") == "prefill_admitted"
        ]
        admission_points = {
            (
                event.get("timestamp_ns"),
                event.get("clock"),
                event.get("timing_scope"),
            )
            for event in admitted
        }
        if len(admission_points) != 1 or next(iter(admission_points))[1:] != (
            "cpu_monotonic",
            "scheduler_admission",
        ):
            failures.append(
                {
                    "invariant": "exact_prefill_admission",
                    "trial": identity,
                    "admission_points": sorted(str(value) for value in admission_points),
                }
            )
        if len(prefill_intervals) != 1:
            failures.append(
                {
                    "invariant": "exact_prefill_interval",
                    "trial": identity,
                    "intervals": sorted(str(value) for value in prefill_intervals),
                }
            )
        elif next(iter(prefill_intervals))[2:] != (
            "cuda", "embedding_through_logits"
        ) or any(float(event.get("duration_ms", 0)) <= 0 for event in prefill):
            failures.append(
                {
                    "invariant": "gpu_timed_prefill_interval",
                    "trial": identity,
                }
            )
        elif prefill:
            start_ns, end_ns, _clock, _scope = next(iter(prefill_intervals))
            duration_ms = float(prefill[0]["duration_ms"])
            timestamp_duration_ms = (int(end_ns) - int(start_ns)) / 1_000_000
            layer_events = [
                event
                for event in events_by_trial.get(identity, [])
                if event.get("event") == "layer_compute"
            ]
            if (
                abs(duration_ms - timestamp_duration_ms) > 0.01
                or len(admission_points) != 1
                or (not paired_contract and int(next(iter(admission_points))[0]) > int(start_ns))
                or not layer_events
                or any(
                    event.get("timestamp_ns") is None
                    or event.get("end_timestamp_ns") is None
                    or int(event["timestamp_ns"]) < int(start_ns)
                    or int(event["end_timestamp_ns"]) > int(end_ns)
                    for event in layer_events
                )
            ):
                failures.append(
                    {
                        "invariant": "prefill_encloses_layer_compute",
                        "trial": identity,
                    }
                )
        if row.get("request_ids") and prefill and {
            request_id
            for event in prefill
            for request_id in event.get("request_ids", [])
        } != set(row["request_ids"]):
            failures.append(
                {
                    "invariant": "prefill_exact_cohort",
                    "trial": identity,
                }
            )
        if row.get("request_ids") and admitted and {
            request_id
            for event in admitted
            for request_id in event.get("request_ids", [])
        } != set(row["request_ids"]):
            failures.append(
                {
                    "invariant": "admission_exact_cohort",
                    "trial": identity,
                }
            )
        if requires_transfer:
            compute_demands = [
                (
                    int(event.get("lane", -1)),
                    int(event.get("layer", -1)),
                )
                for event in events_by_trial.get(identity, [])
                if event.get("event") == "layer_compute"
            ]
            kv_demands = [
                (
                    int(event.get("lane", -1)),
                    int(event.get("layer", -1)),
                )
                for event in events_by_trial.get(identity, [])
                if event.get("event") == "kv_arrival_stall"
            ]
            if sorted(compute_demands) != sorted(kv_demands):
                failures.append(
                    {
                        "invariant": "one_kv_demand_per_computed_layer",
                        "trial": identity,
                        "compute_demands": sorted(compute_demands),
                        "kv_demands": sorted(kv_demands),
                    }
                )
        for event in events_by_trial.get(identity, []):
            if event.get("event") != "kv_arrival_stall":
                continue
            required_bytes = event.get("required_bytes")
            transfer_matches = [
                candidate
                for candidate in events_by_trial.get(identity, [])
                if candidate.get("event") == "h2d_transfer"
                and int(candidate.get("transfer_id", -1))
                == int(event.get("transfer_id", -1))
                and int(candidate.get("layer", -1))
                == int(event.get("layer", -1))
                and int(candidate.get("lane", -1))
                == int(event.get("lane", -1))
                and candidate.get("end_timestamp_ns") is not None
            ]
            if not isinstance(required_bytes, int) or required_bytes <= 0:
                failures.append(
                    {
                        "invariant": "kv_demand_required_bytes",
                        "trial": identity,
                        "event": event,
                    }
                )
            elif len(transfer_matches) != 1:
                failures.append(
                    {
                        "invariant": "kv_demand_matching_transfer",
                        "trial": identity,
                        "event": event,
                        "matching_transfers": len(transfer_matches),
                    }
                )
        if requires_transfer and row["server"] == "lmcache" and (
            "lmcache" not in event_backends.get(identity, set())
        ):
            failures.append(
                {"invariant": "lmcache_backend_trace", "trial": identity}
            )
        expected = int(row["K"]) * 16
        for source in cache_sources:
            device, host = int(source["device_tokens"]), int(source["host_tokens"])
            expected_retrievable = int(
                source.get("expected_retrievable_tokens", expected)
            )
            if row["server"] == "hbm_oracle":
                pure = device == expected and host == 0
            elif row["server"] == "lmcache":
                pure = device + host == expected_retrievable
            else:
                pure = host == expected_retrievable and device == 0
            if not pure:
                failures.append(
                    {"invariant": "cache_source", "trial": identity, "source": source}
                )

    by_point: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in clients:
        if row["server"] in by_point[point_key(row)]:
            failures.append({"invariant": "duplicate_trial", "point": point_key(row),
                             "server": row["server"]})
        by_point[point_key(row)][row["server"]] = row
    for point, variants in sorted(by_point.items()):
        missing = sorted(set(SERVERS) - set(variants))
        if missing:
            failures.append(
                {"invariant": "paired_servers", "point": point, "missing": missing}
            )
            continue
        digests = {row.get("response_sha256") for row in variants.values()}
        if None in digests or len(digests) != 1:
            failures.append(
                {
                    "invariant": "output_equivalence",
                    "point": point,
                    "digests": {server: row.get("response_sha256") for server, row in variants.items()},
                }
            )

    oracle_bounds = []
    if paired_contract:
        differences = defaultdict(list)
        for point, variants in by_point.items():
            if set(variants) != set(SERVERS):
                continue
            try:
                oracle = prefill_latency_ms(events_by_trial[trial_key(variants["hbm_oracle"])])
                hicache = prefill_latency_ms(events_by_trial[trial_key(variants["instrumented_sglang_hicache"])])
            except (ValueError, KeyError, TypeError):
                continue
            differences[point[:-1]].append((oracle - hicache, oracle))
        for point, pairs in differences.items():
            deltas = [pair[0] for pair in pairs]
            # Conservative two-sided 95% Student-t bound for n >= 5 (df=4).
            uncertainty = (2.776 * statistics.stdev(deltas) / math.sqrt(len(deltas))
                           if len(deltas) >= 5 else float("inf"))
            tolerance = max(0.5, 0.03 * statistics.fmean(pair[1] for pair in pairs))
            reversed_bound = statistics.fmean(deltas) - uncertainty > tolerance
            check = {"point": point, "pairs": len(pairs),
                     "oracle_minus_hicache_ms": statistics.fmean(deltas),
                     "ci95_half_width_ms": uncertainty if math.isfinite(uncertainty) else None,
                     "tolerance_ms": tolerance, "reversed": reversed_bound}
            oracle_bounds.append(check)
            if len(pairs) < 5 or reversed_bound:
                failures.append({"invariant": "oracle_performance_bound", **check})

    bad_log_pattern = re.compile(r"(out of memory|traceback|fallback|retrying)", re.I)
    for log in root.rglob("server.log"):
        matches = [
            line.strip() for line in log.read_text(errors="replace").splitlines()
            if bad_log_pattern.search(line)
        ]
        if matches:
            failures.append(
                {"invariant": "no_oom_retry_fallback", "log": str(log), "matches": matches[:20]}
            )

    measured_seconds = sum(
        (
            max(
                int(event["end_timestamp_ns"])
                for event in rows
                if event.get("event") == "prefill_forward"
            )
            - min(
                int(event["timestamp_ns"])
                for event in rows
                if event.get("event") == "prefill_admitted"
            )
        )
        for rows in events_by_trial.values()
        if any(event.get("event") == "prefill_forward" for event in rows)
        and any(event.get("event") == "prefill_admitted" for event in rows)
    ) / 1_000_000_000
    if paired_contract:
        measured_seconds = 0.0
        for trial_events in events_by_trial.values():
            try:
                measured_seconds += prefill_latency_ms(trial_events) / 1000
            except (ValueError, KeyError, TypeError):
                pass  # The missing/invalid boundary is already a failing invariant.
    repetitions = max((int(row["repetition"]) for row in clients), default=-1) + 1
    full_multiplier = 10 / repetitions if repetitions else 0
    runner_seconds_by_sweep: dict[str, float] = defaultdict(float)
    for path in root.rglob("run_manifest.json"):
        manifest = json.loads(path.read_text())
        if "completed_monotonic_ns" in manifest:
            runner_seconds_by_sweep[str(manifest["sweep"])] += (
                int(manifest["completed_monotonic_ns"])
                - int(manifest["started_monotonic_ns"])
            ) / 1_000_000_000
    observed = observed_wall_seconds or sum(runner_seconds_by_sweep.values())
    startup_seconds = max(0.0, observed - sum(runner_seconds_by_sweep.values()))
    monotonic_seconds = runner_seconds_by_sweep.get("monotonic", 0.0)
    transition_seconds = runner_seconds_by_sweep.get("big_small_big", 0.0)
    pilot_batch_count = max(len({int(row["B"]) for row in clients}), 1)
    pilot_trial_count = max(repetitions + 1, 1)
    full_trial_scale = 12 / pilot_trial_count
    pilot_monotonic_points = max(
        len({int(row["K"]) for row in clients if row["sweep"] == "monotonic"}),
        1,
    )
    pilot_transition_positions = max(
        len(
            {
                int(row["sequence_position"])
                for row in clients
                if row["sweep"] == "big_small_big"
                and row.get("sequence_position") is not None
            }
        ),
        1,
    )

    def project(
        batch_count: int, transition_positions: int, monotonic_points: int = 8
    ) -> float:
        batch_scale = batch_count / pilot_batch_count
        monotonic_scale = monotonic_points / pilot_monotonic_points
        transition_scale = transition_positions / pilot_transition_positions
        workload = (
            monotonic_seconds * monotonic_scale
            + transition_seconds * transition_scale
        ) * batch_scale * full_trial_scale
        server_start_scale = batch_count / pilot_batch_count
        return workload + startup_seconds * server_start_scale

    projections = {
        "B_1_4_16_full_transition": project(3, 7),
        "B_1_4_16_short_transition": project(3, 3),
        "B_1_4_16_32_full_transition": project(4, 7),
        "B_1_4_16_32_short_transition": project(4, 3),
        "B_1_4_16_four_hour": project(3, 3, 4),
    }
    if projection_key not in projections:
        raise ValueError(f"unknown full projection profile: {projection_key}")
    full_projection_seconds = projections[projection_key]
    if enforce_full_projection and full_projection_seconds > max_full_seconds:
        failures.append(
            {
                "invariant": "full_runtime_projection",
                "projected_seconds": full_projection_seconds,
                "budget_seconds": max_full_seconds,
                "projection_profile": projection_key,
                "note": "The selected full-study profile exceeds its runtime budget.",
            }
        )
    elif not enforce_full_projection:
        warnings.append(
            {
                "invariant": "full_runtime_projection",
                "projected_seconds": full_projection_seconds,
                "budget_seconds": max_full_seconds,
                "note": "Diagnostic runs do not determine full-matrix eligibility.",
            }
        )

    passed = bool(clients) and not failures
    report = {
        "schema_version": "asap_prefetch_pilot_validation.v1",
        "comparison_contract": CONTRACT_ID if paired_contract else None,
        "servers": sorted({row["server"] for row in clients}),
        "batch_sizes": sorted({int(row["B"]) for row in clients}),
        "valid": passed,
        "passed": passed,
        "client_rows": len(clients),
        "event_rows": len(events),
        "measured_prefill_seconds": measured_seconds,
        "full_projection_profile": projection_key,
        "observed_pilot_wall_seconds": observed,
        "full_projection_seconds_by_batch_panel": projections,
        "full_projection_enforced": enforce_full_projection,
        "failures": failures,
        "warnings": warnings,
        "sharing_diagnostics": sharing_diagnostics,
        "oracle_bounds": oracle_bounds,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-side ASAP pilot invariants.")
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("--max-full-seconds", type=float, default=14_400)
    parser.add_argument("--observed-wall-seconds", type=float)
    parser.add_argument(
        "--projection-key",
        choices=(
            "B_1_4_16_full_transition",
            "B_1_4_16_short_transition",
            "B_1_4_16_32_full_transition",
            "B_1_4_16_32_short_transition",
            "B_1_4_16_four_hour",
        ),
        default="B_1_4_16_32_full_transition",
    )
    parser.add_argument(
        "--skip-full-projection",
        action="store_true",
        help="Use only for targeted correctness diagnostics, never pilot eligibility.",
    )
    args = parser.parse_args()
    report = validate(
        args.raw_root,
        max_full_seconds=args.max_full_seconds,
        observed_wall_seconds=args.observed_wall_seconds,
        enforce_full_projection=not args.skip_full_projection,
        projection_key=args.projection_key,
    )
    destination = args.raw_root / "pilot_validation.json"
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    summary = {
        "schema_version": "asap_prefetch_summary.v1",
        "valid": report["valid"],
        "client_rows": report["client_rows"],
        "event_rows": report["event_rows"],
        "observed_pilot_wall_seconds": report["observed_pilot_wall_seconds"],
        "full_projection_seconds_by_batch_panel": report[
            "full_projection_seconds_by_batch_panel"
        ],
    }
    (args.raw_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise SystemExit(f"Pilot invariant validation failed: {destination}")


if __name__ == "__main__":
    main()
