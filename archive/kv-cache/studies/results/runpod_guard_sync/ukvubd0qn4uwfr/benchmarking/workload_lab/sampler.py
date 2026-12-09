from __future__ import annotations

import json
import random
from pathlib import Path

from benchmarking.workload_lab.generator import _build_page_trace
from benchmarking.workload_lab.schema import Request, Segment, Workload, WorkloadSpec, read_jsonl


def _load_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_prompt(row: dict) -> tuple[str, int]:
    if "prompt" in row:
        return str(row["prompt"]), int(row.get("prompt_tokens", row.get("prompt_len", 0)) or 0)
    conversations = row.get("conversations") or row.get("conversation") or []
    if conversations:
        first = conversations[0]
        if isinstance(first, dict):
            text = first.get("content") or first.get("value") or ""
            return str(text), int(row.get("prompt_len", 0) or 0)
    return "", 0


def sample_trace(source_path: Path, spec: WorkloadSpec, *, reorder: bool = True) -> Workload:
    rows = _load_rows(source_path)
    usable = []
    for idx, row in enumerate(rows):
        prompt, prompt_len = _extract_prompt(row)
        if not prompt:
            continue
        usable.append((idx, row, prompt, prompt_len or max(1, len(prompt.split()))))
    rng = random.Random(spec.seed)
    if reorder:
        usable.sort(key=lambda item: (-item[3], item[0]))
        window = min(len(usable), max(1, spec.request_count * 2))
        prefix = usable[:window]
        rng.shuffle(prefix)
        usable = prefix + usable[window:]
    selected = usable[: spec.request_count]

    requests: list[Request] = []
    interval = 1.0 / spec.arrival_rate_rps if spec.arrival_rate_rps > 0 else 0.0
    for seq, (raw_idx, row, prompt, prompt_len) in enumerate(selected):
        tenant_id = f"tenant_{seq % max(1, spec.tenant_count):03d}"
        page_count = max(1, (prompt_len + spec.page_tokens - 1) // spec.page_tokens)
        # Without ground-truth segment metadata, the sampled trace has one unique prompt span.
        page_ids = [f"trace_{raw_idx:06d}_p_{idx:03d}" for idx in range(page_count)]
        segment = Segment(
            segment_id=f"trace_{raw_idx:06d}_prompt",
            kind="raw_prompt",
            text=prompt,
            token_start=0,
            token_end=page_count * spec.page_tokens,
            page_ids=page_ids,
            object_id=None,
            cache_candidate=False,
            provenance="raw_trace_no_reuse_metadata",
            metadata={"source_index": raw_idx},
        )
        requests.append(
            Request(
                request_id=f"trace_req_{seq:05d}",
                tenant_id=tenant_id,
                session_id=f"{tenant_id}_session_{seq // max(1, spec.tenant_count):04d}",
                sequence_index=seq,
                arrival_time_s=seq * interval,
                prompt=prompt,
                prompt_tokens=prompt_len,
                output_len=int(row.get("output_len", spec.output_len) or spec.output_len),
                segments=[segment],
                reusable_object_ids=[],
                metadata={
                    "source_path": str(source_path),
                    "source_index": raw_idx,
                    "reordered": reorder,
                },
            )
        )
    trace = _build_page_trace(requests)
    audit = {
        "schema_version": "workload_lab.v1",
        "generator": "trace_sampler",
        "source_path": str(source_path),
        "reordered": reorder,
        "request_count": len(requests),
        "page_access_count": len(trace),
        "reuse_annotation_policy": "only_ground_truth_metadata",
    }
    return Workload(spec=spec, objects=[], requests=requests, page_trace=trace, audit=audit)
