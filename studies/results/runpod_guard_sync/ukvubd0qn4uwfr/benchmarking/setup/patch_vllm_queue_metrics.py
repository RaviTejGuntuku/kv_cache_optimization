#!/usr/bin/env python3
from __future__ import annotations

import inspect
from pathlib import Path

import vllm.v1.engine.output_processor as output_processor


ORIGINAL = """            kv_transfer_params = engine_core_output.kv_transfer_params
            req_state.num_cached_tokens = engine_core_output.num_cached_tokens
"""

V1 = """            kv_transfer_params = engine_core_output.kv_transfer_params
            if req_state.stats is not None:
                kv_transfer_params = dict(kv_transfer_params or {})
                kv_transfer_params[\"headroom_scheduler_queued_ts\"] = (
                    req_state.stats.queued_ts
                )
                kv_transfer_params[\"headroom_scheduler_scheduled_ts\"] = (
                    req_state.stats.scheduled_ts
                )
            req_state.num_cached_tokens = engine_core_output.num_cached_tokens
"""

V2 = """            kv_transfer_params = engine_core_output.kv_transfer_params
            if req_state.stats is not None:
                kv_transfer_params = dict(kv_transfer_params or {})
                kv_transfer_params[\"headroom_queue_metrics_version\"] = 2
                kv_transfer_params[\"headroom_scheduler_arrival_time\"] = (
                    req_state.stats.arrival_time
                )
                kv_transfer_params[\"headroom_scheduler_queued_ts\"] = (
                    req_state.stats.queued_ts
                )
                kv_transfer_params[\"headroom_scheduler_scheduled_ts\"] = (
                    req_state.stats.scheduled_ts
                )
                kv_transfer_params[\"headroom_scheduler_first_token_ts\"] = (
                    req_state.stats.first_token_ts
                )
                kv_transfer_params[\"headroom_scheduler_last_token_ts\"] = (
                    req_state.stats.last_token_ts
                )
            req_state.num_cached_tokens = engine_core_output.num_cached_tokens
"""


def main() -> None:
    path = Path(inspect.getfile(output_processor))
    text = path.read_text(encoding="utf-8")
    if "headroom_queue_metrics_version" in text:
        print(f"vLLM queue metric patch v2 already applied: {path}")
        return
    old = V1 if V1 in text else ORIGINAL
    if old not in text:
        raise RuntimeError(f"Could not find queue metric patch point in {path}")
    path.write_text(text.replace(old, V2, 1), encoding="utf-8")
    print(f"Applied vLLM queue metric patch v2: {path}")


if __name__ == "__main__":
    main()
