#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.workload_lab.exporters import export_workload
from benchmarking.workload_lab.generator import _build_page_trace, generate_synthetic, render_tokens
from benchmarking.workload_lab.run_db import DEFAULT_DB_PATH, register_run, to_dict
from benchmarking.workload_lab.schema import (
    MemoryTierSpec,
    Request,
    ReusableObject,
    Segment,
    Workload,
    WorkloadSpec,
    gib,
    model_profile,
)


OUTPUT_ROOT = ROOT / "generated" / "workload_lab"
MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
PAGE_TOKENS = 16
BLOCK_COUNTS = (1, 2, 4, 8, 16, 32, 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create transfer-demand and online-queue workloads for JIT prefetch studies."
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--no-register", action="store_true")
    return parser.parse_args()


def tiers(*, dram_pages: int) -> list[MemoryTierSpec]:
    page_bytes = model_profile(MODEL_ID).kv_bytes_per_page(PAGE_TOKENS)
    return [
        MemoryTierSpec("HBM", 384 * page_bytes, 1.0),
        MemoryTierSpec("DRAM", dram_pages * page_bytes, 1.0),
        MemoryTierSpec("SSD", 12288 * page_bytes, 1.0),
    ]


def make_bandwidth_ladder() -> Workload:
    objects: list[ReusableObject] = []
    requests: list[Request] = []
    sequence = 0
    for repetition in range(3):
        for block_count in BLOCK_COUNTS:
            object_id = f"transfer_b{block_count:02d}_r{repetition}"
            page_ids = [f"{object_id}_p_{idx:03d}" for idx in range(block_count)]
            object_text = f"Transfer object {object_id}.\n" + render_tokens(
                block_count * PAGE_TOKENS - 3, offset=block_count + repetition
            )
            objects.append(
                ReusableObject(
                    object_id=object_id,
                    object_type="transfer_demand_object",
                    page_ids=page_ids,
                    canonical_text=object_text,
                    provenance="synthetic",
                    metadata={"reusable_blocks": block_count, "repetition": repetition},
                )
            )
            for phase in ("preload", "target"):
                tail_id = f"{object_id}_{phase}_tail"
                segment = Segment(
                    segment_id=f"{object_id}_{phase}_reusable",
                    kind="reusable_object",
                    text=object_text,
                    token_start=0,
                    token_end=block_count * PAGE_TOKENS,
                    page_ids=page_ids,
                    object_id=object_id,
                    provenance="synthetic",
                    metadata={"expected_source_tier": "DRAM_or_SSD"},
                )
                tail = Segment(
                    segment_id=tail_id,
                    kind="unique_tail",
                    text=f"Unique {phase} query for {object_id}.",
                    token_start=block_count * PAGE_TOKENS,
                    token_end=(block_count + 1) * PAGE_TOKENS,
                    page_ids=[tail_id],
                    object_id=None,
                    cache_candidate=False,
                    provenance="synthetic",
                )
                requests.append(
                    Request(
                        request_id=f"req_{sequence:04d}_{phase}",
                        tenant_id="transfer_probe",
                        session_id=object_id,
                        sequence_index=sequence,
                        arrival_time_s=sequence * 0.25,
                        prompt=f"{object_text}\n\n{tail.text}",
                        prompt_tokens=(block_count + 1) * PAGE_TOKENS,
                        output_len=1,
                        segments=[segment, tail],
                        reusable_object_ids=[object_id],
                        metadata={
                            "experiment_role": "bandwidth_demand_ladder",
                            "phase": phase,
                            "reusable_blocks": block_count,
                            "repetition": repetition,
                        },
                    )
                )
                sequence += 1

    spec = WorkloadSpec(
        workload_id="prefetch_bandwidth_demand_ladder_v1",
        source_mode="synthetic",
        model=model_profile(MODEL_ID),
        page_tokens=PAGE_TOKENS,
        tiers=tiers(dram_pages=3072),
        request_count=len(requests),
        tenant_count=1,
        arrival_rate_rps=4.0,
        concurrency=1,
        output_len=1,
        policies=["OPT", "LRU"],
        metadata={
            "experiment_role": "inference_integrated_transfer_demand",
            "block_counts": list(BLOCK_COUNTS),
            "repetitions": 3,
            "pairing": "preload_then_target",
            "note": "Tier source must be established by the runtime setup and verified in Nsight.",
        },
    )
    trace = _build_page_trace(requests)
    return Workload(
        spec=spec,
        objects=objects,
        requests=requests,
        page_trace=trace,
        audit={
            "generator": "prefetch_capacity_suite",
            "request_count": len(requests),
            "target_request_count": len(BLOCK_COUNTS) * 3,
            "block_counts": list(BLOCK_COUNTS),
        },
    )


def queue_arrival_time(index: int, pattern: str) -> float:
    if pattern == "steady":
        return index / 8.0
    if pattern == "bursty":
        return float(index // 8)
    raise ValueError(f"Unknown arrival pattern: {pattern}")


def make_queue_workload(*, pressure: str, arrival_pattern: str) -> Workload:
    dram_pages = 3072 if pressure == "hbm" else 384
    workload_id = f"prefetch_queue_{pressure}_pressure_{arrival_pattern}_v1"
    spec = WorkloadSpec(
        workload_id=workload_id,
        source_mode="synthetic",
        model=model_profile(MODEL_ID),
        page_tokens=PAGE_TOKENS,
        tiers=tiers(dram_pages=dram_pages),
        request_count=64,
        tenant_count=8,
        arrival_rate_rps=8.0,
        concurrency=8,
        output_len=1,
        target_reuse_distance_pages=512,
        object_pages=32,
        objects_per_request=1,
        unique_pages_per_request=4,
        metadata={
            "experiment_role": "online_queue_prefetch_opportunity",
            "arrival_pattern": arrival_pattern,
            "pressure_target": pressure,
            "burst_size": 8 if arrival_pattern == "bursty" else 1,
            "active_working_set_pages": 8 * (32 + 4),
            "reusable_working_set_pages": 16 * 32,
            "reuse_period_requests": 16,
            "admission_constraint": "active working set must fit within 384 HBM pages",
        },
    )
    base = generate_synthetic(spec)
    requests = []
    for idx, req in enumerate(base.requests):
        tenant_index = idx % 8
        wave_index = (idx // 8) % 2
        reusable = base.objects[wave_index * 8 + tenant_index]
        reusable_segment = replace(
            req.segments[0],
            text=reusable.canonical_text,
            page_ids=list(reusable.page_ids),
            object_id=reusable.object_id,
        )
        tail = req.segments[1]
        requests.append(
            replace(
                req,
                arrival_time_s=queue_arrival_time(idx, arrival_pattern),
                prompt=f"{reusable.canonical_text}\n\n # # \n{tail.text}",
                segments=[reusable_segment, tail],
                reusable_object_ids=[reusable.object_id],
            )
        )
    return Workload(
        spec=spec,
        objects=base.objects,
        requests=requests,
        page_trace=_build_page_trace(requests),
        audit={
            **base.audit,
            "generator": "prefetch_capacity_suite",
            "arrival_pattern": arrival_pattern,
            "pressure_target": pressure,
        },
    )


def main() -> None:
    args = parse_args()
    workloads = [make_bandwidth_ladder()]
    workloads.extend(
        make_queue_workload(pressure=pressure, arrival_pattern=pattern)
        for pressure in ("hbm", "hbm_dram")
        for pattern in ("steady", "bursty")
    )

    records = []
    for workload in workloads:
        output_root = args.output_root / workload.spec.workload_id
        manifest = export_workload(workload, output_root)
        record = None
        if not args.no_register:
            record = register_run(
                args.db,
                output_root,
                manifest,
                metadata={"command": "create_prefetch_capacity_workloads"},
            )
        records.append(
            {
                "workload_id": workload.spec.workload_id,
                "output_root": str(output_root),
                "manifest": manifest,
                "run": to_dict(record) if record else None,
            }
        )

    index = {"schema_version": "prefetch_capacity_suite.v1", "workloads": records}
    index_path = args.output_root / "prefetch_capacity_suite_v1.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"index": str(index_path), "workloads": records}, indent=2))


if __name__ == "__main__":
    main()
