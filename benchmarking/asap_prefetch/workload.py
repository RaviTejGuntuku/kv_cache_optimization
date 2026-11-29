from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


PAGE_TOKENS = 16
TARGET_REUSE_FRACTION = 0.50
PRIMARY_K_LADDER = (16, 32, 64, 128, 256, 512, 1024)
SERVERS = (
    "hbm_oracle",
    "instrumented_sglang_hicache",
)


def _append_terminal(values: list[int], maximum: int) -> list[int]:
    if maximum < 1:
        raise ValueError("maximum K must be positive")
    kept = [value for value in values if value <= maximum]
    if not kept or kept[-1] != maximum:
        kept.append(maximum)
    return kept


def fresh_blocks(reusable_blocks: int) -> int:
    if reusable_blocks < 1:
        raise ValueError("K must be positive")
    return reusable_blocks


def fresh_tokens(reusable_blocks: int) -> int:
    return fresh_blocks(reusable_blocks) * PAGE_TOKENS


def monotonic_k_values(maximum: int) -> list[int]:
    if maximum < PRIMARY_K_LADDER[0]:
        raise ValueError("maximum K must be at least 16")
    rounded_maximum = maximum // 16 * 16
    return _append_terminal(list(PRIMARY_K_LADDER), rounded_maximum)


def k_values(sweep: str, maximum: int) -> list[int]:
    if sweep == "monotonic":
        return monotonic_k_values(maximum)
    raise ValueError(f"unknown sweep: {sweep}")


def big_small_big_k_values(maximum: int, *, pilot: bool = False) -> list[int]:
    """Return the ordered transition workload; repeated K values are intentional."""
    maximum = maximum // 16 * 16
    if maximum < 16:
        raise ValueError("maximum K must be at least 16")
    if pilot:
        return [maximum, 16, maximum] if maximum > 16 else [maximum]
    values = [maximum]
    for small in (16, 64, 256):
        if small < maximum:
            values.extend((small, maximum))
    return values


@dataclass(frozen=True)
class RequestDescriptor:
    request_id: str
    request_ordinal: int
    phase: str
    lane: int
    reusable_object_id: str
    reusable_blocks: int
    fresh_blocks: int
    fresh_tokens: int


@dataclass(frozen=True)
class PointDescriptor:
    sweep: str
    batch_size: int
    reusable_blocks: int
    repetition: int
    requests: tuple[RequestDescriptor, ...]


def build_point(
    *, sweep: str, batch_size: int, reusable_blocks: int, repetition: int,
) -> PointDescriptor:
    if batch_size < 1 or reusable_blocks < 1 or repetition < 0:
        raise ValueError("B and K must be positive and repetition non-negative")
    requests: list[RequestDescriptor] = []
    for phase_index, phase in enumerate(("seed", "reuse")):
        for lane in range(batch_size):
            object_id = (
                f"{sweep}-b{batch_size}-k{reusable_blocks}-"
                f"rep{repetition}-lane{lane}"
            )
            ordinal = phase_index * batch_size + lane
            requests.append(
                RequestDescriptor(
                    request_id=f"{object_id}-{phase}",
                    request_ordinal=ordinal,
                    phase=phase,
                    lane=lane,
                    reusable_object_id=object_id,
                    reusable_blocks=reusable_blocks,
                    fresh_blocks=fresh_blocks(reusable_blocks),
                    fresh_tokens=fresh_tokens(reusable_blocks),
                )
            )
    return PointDescriptor(
        sweep=sweep,
        batch_size=batch_size,
        reusable_blocks=reusable_blocks,
        repetition=repetition,
        requests=tuple(requests),
    )


def validate_point(point: PointDescriptor) -> None:
    batch_size = point.batch_size
    seed = point.requests[:batch_size]
    reuse = point.requests[batch_size:]
    if len(seed) != batch_size or len(reuse) != batch_size:
        raise ValueError("point must contain one seed and one reuse batch")
    if len({request.reusable_object_id for request in seed}) != batch_size:
        raise ValueError("seed batch contains shared reusable objects")
    if len({request.reusable_object_id for request in reuse}) != batch_size:
        raise ValueError("reuse batch contains shared reusable objects")
    for seed_request, reuse_request in zip(seed, reuse):
        if seed_request.reusable_object_id != reuse_request.reusable_object_id:
            raise ValueError("reuse lane does not match its seed lane")
        if reuse_request.request_ordinal - seed_request.request_ordinal != batch_size:
            raise ValueError("reuse distance is not exactly B request positions")


def build_study_plan(
    *, sweeps: Iterable[str], batch_sizes: Iterable[int], maximum_k: int,
    repetitions: int,
) -> dict:
    points: list[dict] = []
    for sweep in sweeps:
        for batch_size in batch_sizes:
            for reusable_blocks in k_values(sweep, maximum_k):
                for repetition in range(repetitions):
                    point = build_point(
                        sweep=sweep,
                        batch_size=batch_size,
                        reusable_blocks=reusable_blocks,
                        repetition=repetition,
                    )
                    validate_point(point)
                    points.append(asdict(point))
    return {
        "schema_version": "asap_prefetch_workload.v3",
        "servers": list(SERVERS),
        "sweeps": list(sweeps),
        "batch_sizes": list(batch_sizes),
        "maximum_k": maximum_k,
        "repetitions": repetitions,
        "target_reuse_fraction": TARGET_REUSE_FRACTION,
        "fresh_blocks_rule": "K",
        "points": points,
    }
