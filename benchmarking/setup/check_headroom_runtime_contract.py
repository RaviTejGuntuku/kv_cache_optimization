#!/usr/bin/env python3
from __future__ import annotations

import inspect
import json
import os

import lmcache
import lmcache.c_ops as lmcache_c_ops
import torch
import transformers
import vllm
from lmcache.v1.cache_engine import LMCacheEngine
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models.qwen2 import Qwen2Attention

from benchmarking.headroom_studies.cohort_scheduler import StrictPrefillBarrierScheduler


def main() -> None:
    sampling_parameters = inspect.signature(SamplingParams).parameters
    engine_fields = getattr(EngineArgs, "__dataclass_fields__", {})
    attention_source = inspect.getsource(Qwen2Attention.forward)
    try:
        import vllm.v1.engine.output_processor as output_processor

        output_source = inspect.getsource(output_processor)
    except Exception:
        output_source = ""
    cuda_device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    allowed_gpu_substrings = tuple(
        value.strip()
        for value in os.environ.get("HEADROOM_ALLOWED_GPU_SUBSTRINGS", "GH200").split(",")
        if value.strip()
    )
    checks = {
        "vllm_is_pinned_release": getattr(vllm, "__version__", None) == "0.11.2",
        "transformers_is_pinned_release": getattr(transformers, "__version__", None)
        == "4.57.1",
        "torch_is_pinned_cuda_release": torch.__version__.startswith("2.9.0+cu128"),
        "torch_cuda_runtime_is_pinned": torch.version.cuda == "12.8",
        "torch_has_cuda_build": torch.version.cuda is not None,
        "torch_cuda_available": torch.cuda.is_available(),
        "cuda_device_is_allowed": cuda_device is not None
        and any(value in cuda_device for value in allowed_gpu_substrings),
        "lmcache_cuda_extension_available": hasattr(
            lmcache_c_ops, "multi_layer_kv_transfer"
        ),
        "llm_apply_model_available": callable(getattr(LLM, "apply_model", None)),
        "sampling_ignore_eos_available": "ignore_eos" in sampling_parameters,
        "sampling_seed_available": "seed" in sampling_parameters,
        "engine_scheduler_cls_available": "scheduler_cls" in engine_fields,
        "engine_max_num_seqs_available": "max_num_seqs" in engine_fields,
        "engine_max_num_batched_tokens_available": "max_num_batched_tokens" in engine_fields,
        "qwen_attention_deadline_hook_point_available": "self.attn(q, k, v)" in attention_source,
        "queue_timestamp_patch_available": "headroom_scheduler_first_token_ts" in output_source,
        "lmcache_importable": bool(lmcache),
        "lmcache_engine_clear_available": callable(getattr(LMCacheEngine, "clear", None)),
        "kv_transfer_config_importable": bool(KVTransferConfig),
        "custom_scheduler_importable": issubclass(StrictPrefillBarrierScheduler, object),
    }
    report = {
        "passed": all(checks.values()),
        "vllm_version": getattr(vllm, "__version__", None),
        "lmcache_version": getattr(lmcache, "__version__", None),
        "transformers_version": getattr(transformers, "__version__", None),
        "torch_version": torch.__version__,
        "cuda_device": cuda_device,
        "allowed_gpu_substrings": allowed_gpu_substrings,
        "checks": checks,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
