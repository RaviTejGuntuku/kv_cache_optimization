from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarking.asap_prefetch.accounting import causally_order_read_events
from benchmarking.asap_prefetch.raw import load_raw, read_jsonl
from benchmarking.setup.validate_asap_prefetch_results import (
    point_key,
    trial_key,
    validate_layer_zero_batches,
    validate_server_configurations,
)


JIT_SERVERS = (
    "hbm_oracle",
    "instrumented_sglang_hicache",
    "jit_sglang_hicache",
)
COMMON_EVENTS = {
    "layer_compute",
    "prefill_admitted",
    "prefill_workload",
    "prefill_forward",
}


def _actual_work(workload: dict[str, Any]) -> tuple[int, int, int]:
    logical = sum(int(value) for value in workload["logical_tokens_per_request"])
    computed = sum(int(value) for value in workload["computed_tokens_per_request"])
    reused = sum(int(value) for value in workload["reused_tokens_per_request"])
    return logical, computed, reused


def _runner_seconds(root: Path) -> float:
    total = 0.0
    for path in root.rglob("run_manifest.json"):
        manifest = json.loads(path.read_text())
        if "completed_monotonic_ns" in manifest:
            total += (
                int(manifest["completed_monotonic_ns"])
                - int(manifest["started_monotonic_ns"])
            ) / 1_000_000_000
    return total


def validate(
    root: Path,
    *,
    mode: str,
    observed_wall_seconds: float | None,
    max_measurement_seconds: float = 6_000,
) -> dict[str, Any]:
    evaluation_root = root / "evaluation" / "raw"
    clients, events = load_raw(evaluation_root)
    clients = [row for row in clients if row.get("retained", True)]
    failures: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    failures.extend(validate_layer_zero_batches(clients, events))
    failures.extend(
        validate_server_configurations(evaluation_root, clients, JIT_SERVERS)
    )

    events_by_trial: dict[tuple, list[dict]] = defaultdict(list)
    for event in events:
        if all(
            field in event
            for field in ("server", "sweep", "B", "K", "repetition")
        ) and event.get("phase") == "reuse":
            events_by_trial[trial_key(event)].append(event)
        if event.get("event") == "trace_error":
            failures.append({"invariant": "trace_error", "row": event})

    actual_work_by_trial: dict[tuple, dict[str, int]] = {}
    for client in clients:
        identity = trial_key(client)
        trial_events = events_by_trial.get(identity, [])
        event_names = {str(event.get("event")) for event in trial_events}
        expected_reuse_tokens = int(client["K"]) * 16
        sources = client.get("cache_sources", [])
        if len(sources) != int(client["B"]):
            failures.append(
                {
                    "invariant": "cache_source_count",
                    "trial": identity,
                    "expected": int(client["B"]),
                    "observed": len(sources),
                }
            )
        for source in sources:
            device = int(source.get("device_tokens", 0))
            host = int(source.get("host_tokens", 0))
            if client["server"] == "hbm_oracle":
                valid = device == expected_reuse_tokens and host == 0
            elif client["server"] == "instrumented_sglang_hicache":
                valid = host == expected_reuse_tokens and device == 0
            else:
                # JIT may preload only the deadline-feasible prefix and
                # recompute the remainder instead of stalling.
                valid = 0 <= device + host <= expected_reuse_tokens
            if not valid:
                failures.append(
                    {
                        "invariant": "exact_cache_source",
                        "trial": identity,
                        "source": source,
                    }
                )
        missing = sorted(COMMON_EVENTS - event_names)
        if client["server"] == "instrumented_sglang_hicache":
            missing.extend(
                sorted(
                    {
                        "h2d_transfer",
                        "kv_arrival_stall",
                        "controller_submit",
                        "read_buffer_delta",
                    }
                    - event_names
                )
            )
        if missing:
            failures.append(
                {"invariant": "required_events", "trial": identity, "missing": missing}
            )

        workloads = list(
            {
                (
                    int(event["timestamp_ns"]),
                    tuple(event.get("logical_tokens_per_request", [])),
                    tuple(event.get("computed_tokens_per_request", [])),
                    tuple(event.get("reused_tokens_per_request", [])),
                ): event
                for event in trial_events
                if event.get("event") == "prefill_workload"
            }.values()
        )
        if len(workloads) != 1:
            failures.append(
                {
                    "invariant": "exact_prefill_workload",
                    "trial": identity,
                    "count": len(workloads),
                }
            )
        else:
            logical, computed, reused = _actual_work(workloads[0])
            expected_logical = int(client["B"]) * 2 * int(client["K"]) * 16
            if logical != expected_logical or computed + reused != logical:
                failures.append(
                    {
                        "invariant": "backend_work_accounting",
                        "trial": identity,
                        "logical": logical,
                        "computed": computed,
                        "reused": reused,
                        "expected_logical": expected_logical,
                    }
                )
            expected_computed = int(client["B"]) * int(client["K"]) * 16
            if client["server"] != "jit_sglang_hicache" and computed != expected_computed:
                failures.append(
                    {
                        "invariant": "control_computed_tokens",
                        "trial": identity,
                        "expected": expected_computed,
                        "observed": computed,
                    }
                )
            if not expected_computed <= computed <= expected_logical:
                failures.append(
                    {
                        "invariant": "jit_computed_token_bounds",
                        "trial": identity,
                        "minimum": expected_computed,
                        "maximum": expected_logical,
                        "observed": computed,
                    }
                )
            actual_work_by_trial[identity] = {
                "logical_tokens": logical,
                "computed_tokens": computed,
                "reused_tokens": reused,
            }

        if client["server"] == "jit_sglang_hicache" and "kv_arrival_stall" in event_names:
            failures.append(
                {"invariant": "jit_never_waits_for_late_transfer", "trial": identity}
            )
        if client["server"] == "hbm_oracle" and any(
            event.get("event") == "h2d_transfer" for event in trial_events
        ):
            failures.append(
                {"invariant": "oracle_has_no_timed_transfer", "trial": identity}
            )

    by_point: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for client in clients:
        by_point[point_key(client)][client["server"]] = client
    for point, variants in sorted(by_point.items()):
        missing = sorted(set(JIT_SERVERS) - set(variants))
        if missing:
            failures.append(
                {"invariant": "paired_servers", "point": point, "missing": missing}
            )
            continue
        digests = {
            server: row.get("response_sha256") for server, row in variants.items()
        }
        if None in digests.values() or len(set(digests.values())) != 1:
            failures.append(
                {"invariant": "output_equivalence", "point": point, "digests": digests}
            )

    jit_raw_rows = []
    for path in evaluation_root.glob("jit_sglang_hicache__b*/server_events.jsonl"):
        jit_raw_rows.extend(read_jsonl(path))
    if not any(row.get("event") == "jit_prefetch_dispatch" for row in jit_raw_rows):
        failures.append({"invariant": "jit_dispatch_observed"})
    if not any(row.get("event") == "jit_need_observation" for row in jit_raw_rows):
        failures.append({"invariant": "jit_need_observation_present"})
    for row in jit_raw_rows:
        if row.get("event") == "h2d_transfer":
            contexts = row.get("contexts") or []
            if not contexts or any(
                context.get("policy") != "jit" for context in contexts
            ):
                failures.append(
                    {"invariant": "jit_h2d_transfer_provenance", "row": row}
                )
        if row.get("event") == "jit_eviction_decision" and int(
            row.get("active_candidates_evicted", 0)
        ) != 0:
            failures.append(
                {"invariant": "no_active_nodes_evicted", "row": row}
            )
        if row.get("event") == "jit_prefetch_complete":
            requested = int(row.get("requested_tokens", -1))
            published = int(row.get("published_tokens", -1))
            orphaned = bool(row.get("orphaned"))
            if requested <= 0 or (orphaned and published != 0) or (
                not orphaned and published != requested
            ):
                failures.append(
                    {"invariant": "atomic_jit_publication", "row": row}
                )

    for path in evaluation_root.rglob("server_events.jsonl"):
        state_bytes: dict[str, int] = defaultdict(int)
        read_rows = [
            row
            for row in read_jsonl(path)
            if row.get("event") == "read_buffer_delta"
        ]
        for row in causally_order_read_events(read_rows):
            state = str(row.get("state"))
            state_bytes[state] += int(row.get("delta_bytes", 0))
            if state_bytes[state] < 0:
                failures.append(
                    {
                        "invariant": "read_buffer_never_negative",
                        "event_log": str(path),
                        "state": state,
                        "bytes": state_bytes[state],
                    }
                )
        if sum(state_bytes.values()) != 0:
            failures.append(
                {
                    "invariant": "read_buffer_returns_to_zero",
                    "event_log": str(path),
                    "final_bytes": sum(state_bytes.values()),
                }
            )

    bad_log_pattern = re.compile(r"(out of memory|traceback|fallback|retrying)", re.I)
    for log in evaluation_root.rglob("server.log"):
        matches = [
            line.strip()
            for line in log.read_text(errors="replace").splitlines()
            if bad_log_pattern.search(line)
        ]
        if matches:
            failures.append(
                {
                    "invariant": "no_oom_retry_fallback",
                    "log": str(log),
                    "matches": matches[:20],
                }
            )

    calibration_profile = root / "calibration" / "jit_profile.json"
    calibration_config = root / "calibration" / "runtime_config.json"
    if not calibration_profile.is_file() or not calibration_config.is_file():
        failures.append({"invariant": "calibration_artifacts_present"})

    observed = observed_wall_seconds or _runner_seconds(root)
    if mode == "pilot":
        calibration_seconds = _runner_seconds(root / "calibration")
        evaluation_seconds = _runner_seconds(root / "evaluation")
        overhead_seconds = max(
            0.0, observed - calibration_seconds - evaluation_seconds
        )
        projected_seconds = (
            calibration_seconds + 2.0 * evaluation_seconds + overhead_seconds
        )
        if projected_seconds > max_measurement_seconds:
            failures.append(
                {
                    "invariant": "full_runtime_projection",
                    "projected_seconds": projected_seconds,
                    "budget_seconds": max_measurement_seconds,
                }
            )
    else:
        projected_seconds = observed
        if observed > max_measurement_seconds:
            failures.append(
                {
                    "invariant": "measurement_runtime_budget",
                    "observed_seconds": observed,
                    "budget_seconds": max_measurement_seconds,
                }
            )

    report = {
        "schema_version": "jit_prefetch_validation.v1",
        "mode": mode,
        "valid": bool(clients) and not failures,
        "client_rows": len(clients),
        "event_rows": len(events),
        "observed_wall_seconds": observed,
        "projected_full_seconds": projected_seconds,
        "max_measurement_seconds": max_measurement_seconds,
        "actual_work_by_trial": {
            "|".join(str(value) for value in identity): work
            for identity, work in actual_work_by_trial.items()
        },
        "failures": failures,
        "warnings": warnings,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the JIT headroom study.")
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--observed-wall-seconds", type=float)
    parser.add_argument("--max-measurement-seconds", type=float, default=6_000)
    args = parser.parse_args()
    report = validate(
        args.run_root,
        mode=args.mode,
        observed_wall_seconds=args.observed_wall_seconds,
        max_measurement_seconds=args.max_measurement_seconds,
    )
    destination = args.run_root / f"{args.mode}_validation.json"
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
