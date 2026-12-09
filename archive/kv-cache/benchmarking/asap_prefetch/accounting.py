from __future__ import annotations

import math
import statistics
from collections.abc import Iterable


READ_STATES = ("RESERVED", "IN_FLIGHT_H2D", "READY_NOT_CONSUMED")


def causally_order_read_events(events: Iterable[dict]) -> list[dict]:
    """Repair a producer/consumer logging race without changing byte counts.

    HiCache exposes a queued load to its worker immediately before emitting the
    CPU reservation event. A fast worker can therefore timestamp the first CUDA
    reservation debit a few microseconds before the corresponding CPU credit.
    Promote only a future, same-lane reservation credit when it is required to
    satisfy that debit. Its effective timestamp becomes the debit timestamp,
    the latest defensible time at which the reservation must already exist.
    """
    pending = sorted(events, key=lambda row: int(row["timestamp_ns"]))
    if all(row.get("clock") == "cuda" for row in pending):
        return pending  # v2 has one clock domain: never repair or clamp raw timing.
    ordered: list[dict] = []
    reserved_bytes = 0
    index = 0
    while index < len(pending):
        event = pending[index]
        state = str(event["state"])
        delta = int(event["delta_bytes"])
        if state == "RESERVED" and delta < 0 and reserved_bytes + delta < 0:
            lane = event.get("lane")
            promoted_index = next(
                (
                    candidate_index
                    for candidate_index in range(index + 1, len(pending))
                    if str(pending[candidate_index]["state"]) == "RESERVED"
                    and int(pending[candidate_index]["delta_bytes"]) > 0
                    and (
                        lane is None
                        or pending[candidate_index].get("lane") == lane
                    )
                ),
                None,
            )
            if promoted_index is not None:
                promoted = dict(pending.pop(promoted_index))
                promoted["timestamp_ns"] = int(event["timestamp_ns"])
                ordered.append(promoted)
                reserved_bytes += int(promoted["delta_bytes"])
                continue
        ordered.append(event)
        if state == "RESERVED":
            reserved_bytes += delta
        index += 1
    return ordered


def time_weighted_quantile(
    values_and_durations: Iterable[tuple[float, int]], quantile: float
) -> float:
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between zero and one")
    rows = sorted(
        (float(value), int(duration))
        for value, duration in values_and_durations
        if duration > 0
    )
    total_duration = sum(duration for _, duration in rows)
    if not total_duration:
        return 0.0
    threshold = quantile * total_duration
    elapsed = 0
    for value, duration in rows:
        elapsed += duration
        if elapsed >= threshold:
            return value
    return rows[-1][0]


def integrate_read_occupancy(
    events: Iterable[dict], *, interval_start_ns: int, interval_end_ns: int
) -> dict[str, float]:
    if interval_end_ns < interval_start_ns:
        raise ValueError("occupancy interval ends before it starts")
    ordered = causally_order_read_events(events)
    state_bytes = {state: 0 for state in READ_STATES}
    reservation_byte_ns = 0
    early_byte_ns = 0
    peak_bytes = 0
    state_byte_ns = {state: 0 for state in READ_STATES}
    state_peak_bytes = {state: 0 for state in READ_STATES}
    occupancy_durations: list[tuple[float, int]] = []
    cursor = interval_start_ns

    for event in ordered:
        timestamp = int(event["timestamp_ns"])
        if timestamp < interval_start_ns or timestamp > interval_end_ns:
            raise ValueError("occupancy event lies outside the measured interval")
        elapsed = timestamp - cursor
        reserved = sum(state_bytes.values())
        reservation_byte_ns += reserved * elapsed
        early_byte_ns += state_bytes["READY_NOT_CONSUMED"] * elapsed
        occupancy_durations.append((reserved, elapsed))
        for state in READ_STATES:
            state_byte_ns[state] += state_bytes[state] * elapsed
        state = str(event["state"])
        if state not in state_bytes:
            raise ValueError(f"unknown read-buffer state: {state}")
        state_bytes[state] += int(event["delta_bytes"])
        if state_bytes[state] < 0:
            raise ValueError(f"negative occupancy for {state}")
        state_peak_bytes[state] = max(state_peak_bytes[state], state_bytes[state])
        peak_bytes = max(peak_bytes, sum(state_bytes.values()))
        cursor = timestamp

    elapsed = interval_end_ns - cursor
    reservation_byte_ns += sum(state_bytes.values()) * elapsed
    early_byte_ns += state_bytes["READY_NOT_CONSUMED"] * elapsed
    occupancy_durations.append((sum(state_bytes.values()), elapsed))
    for state in READ_STATES:
        state_byte_ns[state] += state_bytes[state] * elapsed
    duration_ms = (interval_end_ns - interval_start_ns) / 1_000_000
    reservation_byte_ms = reservation_byte_ns / 1_000_000
    early_byte_ms = early_byte_ns / 1_000_000
    return {
        "duration_ms": duration_ms,
        "reservation_byte_ms": reservation_byte_ms,
        "early_resident_byte_ms": early_byte_ms,
        "mean_reserved_bytes": (
            reservation_byte_ms / duration_ms if duration_ms else 0.0
        ),
        "p95_reserved_bytes": time_weighted_quantile(occupancy_durations, 0.95),
        "peak_reserved_bytes": float(peak_bytes),
        "final_reserved_bytes": float(sum(state_bytes.values())),
        **{
            f"{state.lower()}_mean_bytes": (
                state_byte_ns[state] / (interval_end_ns - interval_start_ns)
                if interval_end_ns > interval_start_ns
                else 0.0
            )
            for state in READ_STATES
        },
        **{
            f"{state.lower()}_peak_bytes": float(state_peak_bytes[state])
            for state in READ_STATES
        },
    }


def integrate_write_occupancy(
    events: Iterable[dict], *, interval_start_ns: int, interval_end_ns: int
) -> dict[str, float]:
    if interval_end_ns < interval_start_ns:
        raise ValueError("occupancy interval ends before it starts")
    occupancy_bytes = 0
    byte_ns = 0
    peak_bytes = 0
    cursor = interval_start_ns
    occupancy_durations: list[tuple[float, int]] = []
    for event in sorted(events, key=lambda row: int(row["timestamp_ns"])):
        timestamp = int(event["timestamp_ns"])
        if timestamp < interval_start_ns or timestamp > interval_end_ns:
            raise ValueError("occupancy event lies outside the measured interval")
        elapsed = timestamp - cursor
        byte_ns += occupancy_bytes * elapsed
        occupancy_durations.append((occupancy_bytes, elapsed))
        if str(event["state"]) != "IN_FLIGHT_D2H":
            raise ValueError(f"unknown write-buffer state: {event['state']}")
        occupancy_bytes += int(event["delta_bytes"])
        if occupancy_bytes < 0:
            raise ValueError("negative write-buffer occupancy")
        peak_bytes = max(peak_bytes, occupancy_bytes)
        cursor = timestamp
    elapsed = interval_end_ns - cursor
    byte_ns += occupancy_bytes * elapsed
    occupancy_durations.append((occupancy_bytes, elapsed))
    duration_ns = interval_end_ns - interval_start_ns
    return {
        "write_buffer_byte_ms": byte_ns / 1_000_000,
        "mean_write_buffer_bytes": byte_ns / duration_ns if duration_ns else 0.0,
        "p95_write_buffer_bytes": time_weighted_quantile(
            occupancy_durations, 0.95
        ),
        "peak_write_buffer_bytes": float(peak_bytes),
        "final_write_buffer_bytes": float(occupancy_bytes),
    }


def nearest_rank(values: Iterable[float], quantile: float) -> float | None:
    rows = sorted(float(value) for value in values)
    if not rows:
        return None
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between zero and one")
    index = max(0, min(len(rows) - 1, math.ceil(quantile * len(rows)) - 1))
    return rows[index]


def summarize(values: Iterable[float]) -> dict[str, float | int | None]:
    rows = [float(value) for value in values]
    if not rows:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "stddev": None,
            "p10": None,
            "p90": None,
            "p95": None,
            "min": None,
            "max": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    mean = statistics.fmean(rows)
    stddev = statistics.stdev(rows) if len(rows) > 1 else 0.0
    half_width = 1.96 * stddev / math.sqrt(len(rows))
    return {
        "count": len(rows),
        "mean": mean,
        "median": statistics.median(rows),
        "stddev": stddev,
        "p10": nearest_rank(rows, 0.10),
        "p90": nearest_rank(rows, 0.90),
        "p95": nearest_rank(rows, 0.95),
        "min": min(rows),
        "max": max(rows),
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }
