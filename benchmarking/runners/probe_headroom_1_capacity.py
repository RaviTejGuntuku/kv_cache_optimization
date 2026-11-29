#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.headroom_empirical.adapters import (  # noqa: E402
    AdapterConfig,
    LMCacheExactAdapter,
)
from benchmarking.headroom_studies.headroom_1 import (  # noqa: E402
    MODEL_ID,
    MODEL_REVISION,
    deterministic_input_tokens,
    scaled_prefill_schedule,
)
from benchmarking.headroom_studies.runtime_fingerprint import runtime_fingerprint  # noqa: E402


BATCH_SIZE = 32
BLOCK_TOKENS = 16
DEFAULT_FINAL_CONVERSATION_TOKENS = 2 * scaled_prefill_schedule(256)[-1]
REQUIRED_GPU_BLOCKS = BATCH_SIZE * DEFAULT_FINAL_CONVERSATION_TOKENS // BLOCK_TOKENS
SCHEDULER_CLASS = "benchmarking.headroom_studies.cohort_scheduler.StrictPrefillBarrierScheduler"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe Headroom 1 batch-32 KV capacity")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--lmcache-cpu-gb", type=float, default=80.0)
    parser.add_argument("--base-unit", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=32768)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    schedule = scaled_prefill_schedule(args.base_unit)
    final_conversation_tokens = 2 * schedule[-1]
    required_gpu_blocks = BATCH_SIZE * final_conversation_tokens // BLOCK_TOKENS
    barrier_log = args.output_root / "scheduler_barrier.jsonl"
    os.environ["HEADROOM_1_BARRIER_LOG"] = str(barrier_log)
    config = AdapterConfig(
        model=args.model,
        model_revision=args.model_revision,
        tokenizer_revision=args.model_revision,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=49152,
        max_tokens=1,
        max_num_seqs=BATCH_SIZE,
        max_num_batched_tokens=args.max_num_batched_tokens,
        scheduler_cls=SCHEDULER_CLASS,
        enable_prefix_caching=True,
    )
    with LMCacheExactAdapter(config, local_cpu_gb=args.lmcache_cpu_gb) as adapter:
        cache_config = adapter.llm.llm_engine.vllm_config.cache_config
        allocated_gpu_blocks = int(cache_config.num_gpu_blocks or 0)
        tokenizer = adapter.get_tokenizer()
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
        forbidden = set(getattr(tokenizer, "all_special_ids", []) or [])
        # Exactly one production-sized scheduler chunk across 32 disjoint requests.
        tokens_per_request = args.max_num_batched_tokens // BATCH_SIZE
        prompts = [
            {
                "prompt_token_ids": deterministic_input_tokens(
                    batch_size=BATCH_SIZE,
                    turn=1,
                    conversation_index=index,
                    run_index=0,
                    count=tokens_per_request,
                    vocab_size=vocab_size,
                    seed=20260901,
                    forbidden_token_ids=forbidden,
                )
            }
            for index in range(BATCH_SIZE)
        ]
        outputs = adapter.measure_batch(prompts, max_tokens=1, ignore_eos=True, seed=20260901)
        barrier_rows = [
            json.loads(line)
            for line in barrier_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        checks = [
            {
                "name": "gpu_kv_arena_holds_full_batch_32_turn_5",
                "observed_blocks": allocated_gpu_blocks,
                "required_blocks": required_gpu_blocks,
                "passed": allocated_gpu_blocks >= required_gpu_blocks,
            },
            {
                "name": "representative_prefill_chunk_and_decode_step_complete",
                "observed_requests": len(outputs),
                "passed": len(outputs) == BATCH_SIZE
                and all(len(row["output_token_ids"]) == 1 for row in outputs),
            },
            {
                "name": "cohort_barrier_instrumentation",
                "observed_steps": len(barrier_rows),
                "passed": bool(barrier_rows) and not any(row.get("violation") for row in barrier_rows),
            },
        ]
        report = {
            "passed": all(check["passed"] for check in checks),
            "base_unit_tokens": args.base_unit,
            "required_gpu_blocks": required_gpu_blocks,
            "required_kv_bytes": required_gpu_blocks * 917504,
            "representative_chunk_tokens": BATCH_SIZE * tokens_per_request,
            "runtime": runtime_fingerprint(ROOT),
            "checks": checks,
        }
    (args.output_root / "capacity_probe.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not report["passed"]:
        raise RuntimeError("Batch-32 capacity probe failed; inspect capacity_probe.json")


if __name__ == "__main__":
    main()
