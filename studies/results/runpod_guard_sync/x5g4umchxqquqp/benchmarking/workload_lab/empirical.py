from __future__ import annotations

import json
from pathlib import Path

from benchmarking.workload_lab.generator import _build_page_trace
from benchmarking.workload_lab.schema import (
    Request,
    ReusableObject,
    Segment,
    Workload,
    WorkloadSpec,
    read_jsonl,
)


def _page_count(tokens: int, page_tokens: int) -> int:
    return max(1, (max(1, tokens) + page_tokens - 1) // page_tokens)


def _object_page_ids(object_id: str, tokens: int, page_tokens: int) -> list[str]:
    return [f"{object_id}_p_{idx:03d}" for idx in range(_page_count(tokens, page_tokens))]


def import_empirical_bundle(bundle_root: Path, spec: WorkloadSpec, *, request_limit: int | None = None) -> Workload:
    manifest = json.loads((bundle_root / "manifest.json").read_text(encoding="utf-8"))
    source_objects = read_jsonl(bundle_root / "objects.jsonl")
    source_requests = read_jsonl(bundle_root / "requests.jsonl")
    if request_limit is not None:
        source_requests = source_requests[:request_limit]

    object_by_id = {row["object_id"]: row for row in source_objects}
    objects: list[ReusableObject] = []
    for row in source_objects:
        tokens = int(row.get("metadata", {}).get("object_size_tokens") or row.get("seed_prompt_tokens") or spec.page_tokens)
        objects.append(
            ReusableObject(
                object_id=row["object_id"],
                object_type=row.get("object_type", "empirical_object"),
                page_ids=_object_page_ids(row["object_id"], tokens, spec.page_tokens),
                canonical_text=row.get("canonical_text") or row.get("seed_prompt") or "",
                provenance=f"empirical:{bundle_root.name}",
                metadata={
                    **row.get("metadata", {}),
                    "track": row.get("track"),
                    "source_tier": row.get("source_tier"),
                    "source_bundle": str(bundle_root),
                    "page_count": _page_count(tokens, spec.page_tokens),
                },
            )
        )
    page_ids_by_object = {obj.object_id: obj.page_ids for obj in objects}

    requests: list[Request] = []
    interval = 1.0 / spec.arrival_rate_rps if spec.arrival_rate_rps > 0 else 0.0
    for seq, row in enumerate(source_requests):
        tenant_id = f"tenant_{seq % max(1, spec.tenant_count):03d}"
        occurrences = row.get("metadata", {}).get("object_occurrences") or []
        occurrences = sorted(occurrences, key=lambda occ: (occ.get("token_start", 0), occ.get("occurrence_index", 0)))
        segments: list[Segment] = []
        cursor = 0
        for occ_idx, occ in enumerate(occurrences):
            start = int(occ.get("token_start", cursor))
            end = int(occ.get("token_end", start + spec.page_tokens))
            if start > cursor:
                gap_pages = _object_page_ids(f"{row['request_id']}_unique_gap_{len(segments):02d}", start - cursor, spec.page_tokens)
                segments.append(
                    Segment(
                        segment_id=f"{row['request_id']}_unique_gap_{len(segments):02d}",
                        kind="unique_gap",
                        text="[unique prompt span omitted from cache annotations]",
                        token_start=cursor,
                        token_end=start,
                        page_ids=gap_pages,
                        object_id=None,
                        cache_candidate=False,
                        provenance=f"empirical:{bundle_root.name}",
                    )
                )
            object_id = occ.get("object_id")
            source_obj = object_by_id.get(object_id, {})
            page_ids = page_ids_by_object.get(object_id) or _object_page_ids(object_id, end - start, spec.page_tokens)
            segments.append(
                Segment(
                    segment_id=f"{row['request_id']}_obj_{occ_idx:03d}",
                    kind=occ.get("object_type") or source_obj.get("object_type", "reusable_object"),
                    text=occ.get("text") or source_obj.get("canonical_text", ""),
                    token_start=start,
                    token_end=end,
                    page_ids=list(page_ids),
                    object_id=object_id,
                    cache_candidate=True,
                    provenance=f"empirical:{bundle_root.name}",
                    metadata={"occurrence_index": occ.get("occurrence_index")},
                )
            )
            cursor = max(cursor, end)

        prompt_tokens = int(row.get("prompt_tokens") or cursor or spec.page_tokens)
        if cursor < prompt_tokens:
            gap_pages = _object_page_ids(f"{row['request_id']}_unique_tail", prompt_tokens - cursor, spec.page_tokens)
            segments.append(
                Segment(
                    segment_id=f"{row['request_id']}_unique_tail",
                    kind="unique_tail",
                    text="[unique tail/question omitted from cache annotations]",
                    token_start=cursor,
                    token_end=prompt_tokens,
                    page_ids=gap_pages,
                    object_id=None,
                    cache_candidate=False,
                    provenance=f"empirical:{bundle_root.name}",
                )
            )
        if not segments:
            page_ids = _object_page_ids(f"{row['request_id']}_raw", prompt_tokens, spec.page_tokens)
            segments.append(
                Segment(
                    segment_id=f"{row['request_id']}_raw",
                    kind="raw_prompt",
                    text=row.get("prompt", ""),
                    token_start=0,
                    token_end=prompt_tokens,
                    page_ids=page_ids,
                    object_id=None,
                    cache_candidate=False,
                    provenance=f"empirical:{bundle_root.name}:no_reuse_metadata",
                )
            )

        requests.append(
            Request(
                request_id=row["request_id"],
                tenant_id=tenant_id,
                session_id=f"{tenant_id}_session_{seq // max(1, spec.tenant_count):04d}",
                sequence_index=seq,
                arrival_time_s=seq * interval,
                prompt=row.get("prompt", ""),
                prompt_tokens=prompt_tokens,
                output_len=int(row.get("output_len", spec.output_len) or spec.output_len),
                segments=segments,
                reusable_object_ids=list(row.get("reusable_object_ids", [])),
                metadata={
                    "source_bundle": str(bundle_root),
                    "source_track": row.get("track"),
                    "original_metadata": row.get("metadata", {}),
                },
            )
        )

    trace = _build_page_trace(requests)
    audit = {
        "schema_version": "workload_lab.v1",
        "generator": "empirical_bundle_importer",
        "source_bundle": str(bundle_root),
        "source_manifest": manifest,
        "request_count": len(requests),
        "object_count": len(objects),
        "page_access_count": len(trace),
        "reuse_annotation_policy": "object_occurrences_only",
    }
    return Workload(spec=spec, objects=objects, requests=requests, page_trace=trace, audit=audit)
