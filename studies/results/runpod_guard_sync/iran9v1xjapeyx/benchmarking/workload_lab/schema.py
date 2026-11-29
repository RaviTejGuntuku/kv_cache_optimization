from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "workload_lab.v1"


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes

    def kv_bytes_per_page(self, page_tokens: int) -> int:
        return self.kv_bytes_per_token * page_tokens


@dataclass(frozen=True)
class MemoryTierSpec:
    name: str
    total_bytes: int
    kv_fraction: float

    @property
    def kv_bytes(self) -> int:
        return int(self.total_bytes * self.kv_fraction)

    def kv_pages(self, page_bytes: int) -> int:
        if page_bytes <= 0:
            return 0
        return self.kv_bytes // page_bytes


@dataclass(frozen=True)
class WorkloadSpec:
    workload_id: str
    source_mode: str
    model: ModelProfile
    page_tokens: int
    tiers: list[MemoryTierSpec]
    request_count: int
    tenant_count: int
    arrival_rate_rps: float
    concurrency: int
    seed: int = 7
    output_len: int = 1
    target_reuse_distance_pages: int | None = None
    max_reuse_distance_pages: int | None = None
    object_pages: int = 4
    objects_per_request: int = 3
    unique_pages_per_request: int = 1
    policies: list[str] = field(default_factory=lambda: ["OPT", "LRU", "FIFO", "RRIP"])
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_bytes(self) -> int:
        return self.model.kv_bytes_per_page(self.page_tokens)


@dataclass(frozen=True)
class ReusableObject:
    object_id: str
    object_type: str
    page_ids: list[str]
    canonical_text: str
    provenance: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Segment:
    segment_id: str
    kind: str
    text: str
    token_start: int
    token_end: int
    page_ids: list[str]
    object_id: str | None = None
    cache_candidate: bool = True
    provenance: str = "synthetic"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Request:
    request_id: str
    tenant_id: str
    session_id: str
    sequence_index: int
    arrival_time_s: float
    prompt: str
    prompt_tokens: int
    output_len: int
    segments: list[Segment]
    reusable_object_ids: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PageAccess:
    request_id: str
    tenant_id: str
    sequence_index: int
    access_index: int
    page_id: str
    object_id: str | None
    segment_id: str
    page_offset_in_segment: int
    reuse_distance_pages: int | None
    first_touch: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Workload:
    spec: WorkloadSpec
    objects: list[ReusableObject]
    requests: list[Request]
    page_trace: list[PageAccess]
    audit: dict[str, Any] = field(default_factory=dict)


MODEL_PROFILES: dict[str, ModelProfile] = {
    "Qwen/Qwen2.5-0.5B-Instruct": ModelProfile(
        "Qwen/Qwen2.5-0.5B-Instruct", num_layers=24, num_kv_heads=2, head_dim=64
    ),
    "Qwen/Qwen2.5-7B-Instruct": ModelProfile(
        "Qwen/Qwen2.5-7B-Instruct", num_layers=28, num_kv_heads=4, head_dim=128
    ),
    "meta-llama/Llama-3.1-8B-Instruct": ModelProfile(
        "meta-llama/Llama-3.1-8B-Instruct", num_layers=32, num_kv_heads=8, head_dim=128
    ),
    "mistralai/Mistral-7B-Instruct-v0.2": ModelProfile(
        "mistralai/Mistral-7B-Instruct-v0.2", num_layers=32, num_kv_heads=8, head_dim=128
    ),
}


def model_profile(model_id: str) -> ModelProfile:
    if model_id in MODEL_PROFILES:
        return MODEL_PROFILES[model_id]
    # Conservative grouped-query 7B-ish fallback; callers can override by editing manifest.
    return ModelProfile(model_id, num_layers=32, num_kv_heads=8, head_dim=128)


def gib(value: float) -> int:
    return int(value * 1024**3)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def to_dict(value: Any) -> dict[str, Any]:
    return asdict(value)
