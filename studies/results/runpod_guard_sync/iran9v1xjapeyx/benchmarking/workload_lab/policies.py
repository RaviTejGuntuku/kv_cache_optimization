from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from benchmarking.workload_lab.schema import PageAccess, Workload


@dataclass
class PolicyResult:
    policy: str
    total_accesses: int
    tier_hits: dict[str, int]
    misses: int
    hit_rate: float
    tier_hit_rate: dict[str, float]
    evictions: dict[str, int]


def _future_positions(trace: list[PageAccess]) -> dict[str, deque[int]]:
    positions: dict[str, deque[int]] = {}
    for idx, access in enumerate(trace):
        positions.setdefault(access.page_id, deque()).append(idx)
    return positions


def _choose_victim(policy: str, pages: list[str], meta: dict[str, int], future: dict[str, deque[int]]) -> str:
    if policy == "FIFO":
        return min(pages, key=lambda page: meta.get(page, 0))
    if policy == "RRIP":
        return max(pages, key=lambda page: (meta.get(page, 0), page))
    if policy == "OPT":
        def next_use(page: str) -> int:
            q = future.get(page)
            if not q:
                return 10**18
            return q[0]
        return max(pages, key=lambda page: (next_use(page), page))
    return min(pages, key=lambda page: meta.get(page, 0))


def _insert(
    tier_name: str,
    page: str,
    tiers: list[str],
    capacities: dict[str, int],
    contents: dict[str, set[str]],
    meta: dict[str, dict[str, int]],
    evictions: dict[str, int],
    policy: str,
    clock: int,
    future: dict[str, deque[int]],
) -> None:
    contents[tier_name].add(page)
    meta[tier_name][page] = 3 if policy == "RRIP" else clock
    while len(contents[tier_name]) > capacities[tier_name] and contents[tier_name]:
        victim = _choose_victim(policy, list(contents[tier_name]), meta[tier_name], future)
        contents[tier_name].remove(victim)
        meta[tier_name].pop(victim, None)
        evictions[tier_name] += 1
        next_idx = tiers.index(tier_name) + 1
        if next_idx < len(tiers) and capacities[tiers[next_idx]] > 0:
            _insert(tiers[next_idx], victim, tiers, capacities, contents, meta, evictions, policy, clock, future)


def simulate(workload: Workload, policy: str) -> PolicyResult:
    policy = policy.upper()
    if policy not in {"OPT", "LRU", "FIFO", "RRIP"}:
        raise ValueError(f"Unsupported policy: {policy}")
    page_bytes = workload.spec.page_bytes
    tiers = [tier.name for tier in workload.spec.tiers]
    capacities = {tier.name: tier.kv_pages(page_bytes) for tier in workload.spec.tiers}
    contents = {name: set() for name in tiers}
    meta = {name: {} for name in tiers}
    evictions = {name: 0 for name in tiers}
    hits = {name: 0 for name in tiers}
    misses = 0
    future = _future_positions(workload.page_trace)

    for clock, access in enumerate(workload.page_trace):
        q = future.get(access.page_id)
        if q and q[0] == clock:
            q.popleft()
        found_tier = None
        for name in tiers:
            if access.page_id in contents[name]:
                found_tier = name
                break
        if found_tier is None:
            misses += 1
        else:
            hits[found_tier] += 1
            contents[found_tier].remove(access.page_id)
            meta[found_tier].pop(access.page_id, None)
        if tiers and capacities[tiers[0]] > 0:
            _insert(tiers[0], access.page_id, tiers, capacities, contents, meta, evictions, policy, clock, future)
        if policy == "RRIP":
            for name in tiers:
                for page in list(meta[name]):
                    meta[name][page] = min(3, meta[name][page] + 1)

    total = len(workload.page_trace)
    return PolicyResult(
        policy=policy,
        total_accesses=total,
        tier_hits=hits,
        misses=misses,
        hit_rate=(sum(hits.values()) / total) if total else 0.0,
        tier_hit_rate={name: (hits[name] / total) if total else 0.0 for name in tiers},
        evictions=evictions,
    )


def simulate_many(workload: Workload, policies: list[str]) -> dict[str, dict]:
    results = {}
    for policy in policies:
        row = simulate(workload, policy)
        results[row.policy] = {
            "total_accesses": row.total_accesses,
            "tier_hits": row.tier_hits,
            "misses": row.misses,
            "hit_rate": row.hit_rate,
            "tier_hit_rate": row.tier_hit_rate,
            "evictions": row.evictions,
        }
    return results
