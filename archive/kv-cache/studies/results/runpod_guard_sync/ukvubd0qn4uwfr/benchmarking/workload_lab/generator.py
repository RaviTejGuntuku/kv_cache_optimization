from __future__ import annotations

import random
from collections import OrderedDict

from benchmarking.workload_lab.schema import (
    PageAccess,
    Request,
    ReusableObject,
    Segment,
    Workload,
    WorkloadSpec,
)

VOCAB = (
    "analysis",
    "context",
    "memory",
    "request",
    "shared",
    "prefix",
    "cache",
    "branch",
    "token",
    "sequence",
    "inference",
    "trace",
    "reuse",
    "scheduler",
    "radix",
    "chunk",
    "document",
    "retrieval",
    "evidence",
    "oracle",
)


def render_tokens(count: int, *, offset: int = 0) -> str:
    return " ".join(VOCAB[(offset + idx) % len(VOCAB)] for idx in range(count))


def _segment_text(label: str, tokens: int, offset: int) -> str:
    return f"{label}\n" + render_tokens(max(1, tokens - 1), offset=offset)


def _reuse_distance(access_history: OrderedDict[str, int], page_id: str) -> int | None:
    if page_id not in access_history:
        return None
    last = access_history[page_id]
    return sum(1 for value in access_history.values() if value > last)


def _page_text(segment: Segment, offset: int) -> str:
    page_count = max(1, len(segment.page_ids))
    words = segment.text.split()
    if not words:
        return segment.text
    start = (len(words) * offset) // page_count
    end = (len(words) * (offset + 1)) // page_count
    return " ".join(words[start:max(start + 1, end)])


def _build_page_trace(requests: list[Request]) -> list[PageAccess]:
    trace: list[PageAccess] = []
    history: OrderedDict[str, int] = OrderedDict()
    last_request: dict[str, tuple[str, int]] = {}
    access_index = 0
    for request in requests:
        for segment in request.segments:
            for offset, page_id in enumerate(segment.page_ids):
                distance = _reuse_distance(history, page_id)
                previous = last_request.get(page_id)
                previous_access = history.get(page_id)
                reuse_distance_accesses = (
                    access_index - previous_access - 1 if previous_access is not None else None
                )
                reuse_distance_requests = (
                    request.sequence_index - previous[1] if previous is not None else None
                )
                trace.append(
                    PageAccess(
                        request_id=request.request_id,
                        tenant_id=request.tenant_id,
                        sequence_index=request.sequence_index,
                        access_index=access_index,
                        page_id=page_id,
                        object_id=segment.object_id,
                        segment_id=segment.segment_id,
                        page_offset_in_segment=offset,
                        reuse_distance_pages=distance,
                        first_touch=distance is None,
                        metadata={
                            "segment_kind": segment.kind,
                            "cache_candidate": segment.cache_candidate,
                            "token_start": segment.token_start + offset * max(1, (segment.token_end - segment.token_start) // max(1, len(segment.page_ids))),
                            "token_end": min(
                                segment.token_end,
                                segment.token_start + (offset + 1) * max(1, (segment.token_end - segment.token_start) // max(1, len(segment.page_ids))),
                            ),
                            "block_text": _page_text(segment, offset),
                            "segment_text_excerpt": segment.text[:600],
                            "previous_request_id": previous[0] if previous else None,
                            "previous_sequence_index": previous[1] if previous else None,
                            "previous_access_index": previous_access,
                            "reuse_distance_accesses": reuse_distance_accesses,
                            "reuse_distance_requests": reuse_distance_requests,
                        },
                    )
                )
                history[page_id] = access_index
                last_request[page_id] = (request.request_id, request.sequence_index)
                access_index += 1
    return trace


def generate_synthetic(spec: WorkloadSpec) -> Workload:
    rng = random.Random(spec.seed)
    object_count = max(spec.tenant_count * 2, spec.objects_per_request * 8)
    if spec.target_reuse_distance_pages:
        object_count = max(object_count, spec.target_reuse_distance_pages // max(1, spec.object_pages))

    objects: list[ReusableObject] = []
    for obj_idx in range(object_count):
        page_ids = [f"obj_{obj_idx:05d}_p_{page_idx:03d}" for page_idx in range(spec.object_pages)]
        text = _segment_text(f"Reusable object {obj_idx}.", spec.object_pages * spec.page_tokens, obj_idx)
        objects.append(
            ReusableObject(
                object_id=f"obj_{obj_idx:05d}",
                object_type="synthetic_reusable",
                page_ids=page_ids,
                canonical_text=text,
                provenance="synthetic",
                metadata={"page_count": spec.object_pages},
            )
        )

    requests: list[Request] = []
    request_interval_s = 1.0 / spec.arrival_rate_rps if spec.arrival_rate_rps > 0 else 0.0
    reuse_stride = max(1, (spec.target_reuse_distance_pages or spec.object_pages * object_count) // max(1, spec.object_pages))
    for req_idx in range(spec.request_count):
        tenant_idx = req_idx % max(1, spec.tenant_count)
        tenant_id = f"tenant_{tenant_idx:03d}"
        session_id = f"{tenant_id}_session_{req_idx // max(1, spec.tenant_count):04d}"
        base = (req_idx * reuse_stride + tenant_idx * 3) % object_count
        chosen = [
            objects[(base + slot * max(1, object_count // max(1, spec.objects_per_request))) % object_count]
            for slot in range(spec.objects_per_request)
        ]

        segments: list[Segment] = []
        cursor = 0
        prompt_parts: list[str] = []
        for slot, obj in enumerate(chosen):
            text = obj.canonical_text
            token_len = len(obj.page_ids) * spec.page_tokens
            segment = Segment(
                segment_id=f"req_{req_idx:05d}_seg_{slot:02d}",
                kind="reusable_object",
                text=text,
                token_start=cursor,
                token_end=cursor + token_len,
                page_ids=list(obj.page_ids),
                object_id=obj.object_id,
                provenance="synthetic",
            )
            segments.append(segment)
            prompt_parts.append(text)
            cursor += token_len

        unique_pages = [f"req_{req_idx:05d}_unique_p_{idx:03d}" for idx in range(spec.unique_pages_per_request)]
        unique_text = _segment_text(
            f"Unique tenant-local question for request {req_idx}.",
            spec.unique_pages_per_request * spec.page_tokens,
            5000 + req_idx,
        )
        segments.append(
            Segment(
                segment_id=f"req_{req_idx:05d}_tail",
                kind="unique_tail",
                text=unique_text,
                token_start=cursor,
                token_end=cursor + spec.unique_pages_per_request * spec.page_tokens,
                page_ids=unique_pages,
                object_id=None,
                cache_candidate=False,
                provenance="synthetic",
            )
        )
        prompt_parts.append(unique_text)
        requests.append(
            Request(
                request_id=f"req_{req_idx:05d}",
                tenant_id=tenant_id,
                session_id=session_id,
                sequence_index=req_idx,
                arrival_time_s=req_idx * request_interval_s,
                prompt="\n\n # # \n".join(prompt_parts),
                prompt_tokens=cursor + spec.unique_pages_per_request * spec.page_tokens,
                output_len=spec.output_len,
                segments=segments,
                reusable_object_ids=[obj.object_id for obj in chosen],
                metadata={"generation": "synthetic", "reuse_stride_objects": reuse_stride},
            )
        )

    page_trace = _build_page_trace(requests)
    audit = {
        "schema_version": "workload_lab.v1",
        "generator": "synthetic",
        "seed": spec.seed,
        "request_count": len(requests),
        "object_count": len(objects),
        "page_access_count": len(page_trace),
        "unique_page_count": len({access.page_id for access in page_trace}),
    }
    return Workload(spec=spec, objects=objects, requests=requests, page_trace=page_trace, audit=audit)
