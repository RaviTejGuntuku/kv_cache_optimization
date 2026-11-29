from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from benchmarking.workload_lab.policies import simulate_many
from benchmarking.workload_lab.schema import SCHEMA_VERSION, Workload, to_dict, write_jsonl


def _tier_summary(workload: Workload) -> list[dict]:
    page_bytes = workload.spec.page_bytes
    return [
        {
            "name": tier.name,
            "total_bytes": tier.total_bytes,
            "kv_fraction": tier.kv_fraction,
            "kv_bytes": tier.kv_bytes,
            "kv_pages": tier.kv_pages(page_bytes),
        }
        for tier in workload.spec.tiers
    ]


def _object_occurrences(request) -> list[dict]:
    rows = []
    for segment in request.segments:
        if segment.object_id is None:
            continue
        rows.append(
            {
                "object_id": segment.object_id,
                "object_type": segment.kind,
                "occurrence_index": len(rows),
                "token_start": segment.token_start,
                "token_end": segment.token_end,
                "text": segment.text,
                "page_ids": segment.page_ids,
            }
        )
    return rows


def export_workload(workload: Workload, output_root: Path, *, simulate: bool = True) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    policy_results = simulate_many(workload, workload.spec.policies) if simulate else {}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "workload_id": workload.spec.workload_id,
        "source_mode": workload.spec.source_mode,
        "model": asdict(workload.spec.model),
        "page_tokens": workload.spec.page_tokens,
        "page_bytes": workload.spec.page_bytes,
        "page_unit": {
            "vllm_block_tokens": workload.spec.page_tokens,
            "lmcache_chunk_tokens": workload.spec.page_tokens,
            "invariant": "1 LMCache chunk == 1 vLLM KV page",
        },
        "tiers": _tier_summary(workload),
        "num_requests": len(workload.requests),
        "num_objects": len(workload.objects),
        "num_page_accesses": len(workload.page_trace),
        "arrival_rate_rps": workload.spec.arrival_rate_rps,
        "concurrency": workload.spec.concurrency,
        "seed": workload.spec.seed,
        "metadata": workload.spec.metadata,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    write_jsonl(output_root / "objects.jsonl", (to_dict(obj) for obj in workload.objects))
    write_jsonl(
        output_root / "requests.jsonl",
        (
            {
                "request_id": req.request_id,
                "tenant_id": req.tenant_id,
                "session_id": req.session_id,
                "sequence_index": req.sequence_index,
                "arrival_time_s": req.arrival_time_s,
                "prompt": req.prompt,
                "prompt_tokens": req.prompt_tokens,
                "output_len": req.output_len,
                "segments": [to_dict(segment) for segment in req.segments],
                "reusable_object_ids": req.reusable_object_ids,
                "metadata": {
                    **req.metadata,
                    "object_occurrences": _object_occurrences(req),
                },
            }
            for req in workload.requests
        ),
    )
    write_jsonl(output_root / "page_trace.jsonl", (to_dict(access) for access in workload.page_trace))
    audit = {
        **workload.audit,
        "schema_version": SCHEMA_VERSION,
        "targets": {
            "target_reuse_distance_pages": workload.spec.target_reuse_distance_pages,
            "max_reuse_distance_pages": workload.spec.max_reuse_distance_pages,
            "policies": workload.spec.policies,
        },
        "achieved": {
            "max_reuse_distance_pages": max(
                (access.reuse_distance_pages or 0 for access in workload.page_trace),
                default=0,
            ),
            "policy_results": policy_results,
        },
    }
    target = workload.spec.max_reuse_distance_pages
    if target is not None and audit["achieved"]["max_reuse_distance_pages"] > target:
        audit.setdefault("deviations", []).append(
            {
                "field": "max_reuse_distance_pages",
                "target": target,
                "achieved": audit["achieved"]["max_reuse_distance_pages"],
            }
        )
    (output_root / "audit_report.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest
