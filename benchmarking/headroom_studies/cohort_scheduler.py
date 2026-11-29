"""vLLM scheduler that enforces a cohort-wide prefill barrier.

The class is loaded by vLLM through ``scheduler_cls``. Keep this module free of
project-specific runner state because vLLM imports it inside the engine process.
"""

from __future__ import annotations

import json
import inspect
import os
import time
from typing import Any, Iterable

from vllm.v1.core.sched.scheduler import Scheduler


def request_needs_prefill(request: Any) -> bool:
    return int(request.num_computed_tokens) < int(request.num_prompt_tokens)


def any_prefill_pending(groups: Iterable[Iterable[Any]]) -> bool:
    return any(request_needs_prefill(request) for group in groups for request in group)


class StrictPrefillBarrierScheduler(Scheduler):
    """Park decode-ready requests while any request still needs prefill."""

    def schedule(self, throttle_prefills: bool = False):
        waiting_groups = [self.running, self.waiting]
        skipped_waiting = getattr(self, "skipped_waiting", None)
        if skipped_waiting is not None:
            waiting_groups.append(skipped_waiting)
        barrier_active = any_prefill_pending(waiting_groups)
        phases_before = {
            request.request_id: (
                "prefill" if request_needs_prefill(request) else "decode"
            )
            for request in self.requests.values()
        }

        parked: list[tuple[int, Any]] = []
        if barrier_active:
            retained = []
            for index, request in enumerate(self.running):
                if request_needs_prefill(request):
                    retained.append(request)
                else:
                    parked.append((index, request))
            self.running = retained

        try:
            parent_schedule = super().schedule
            if "throttle_prefills" in inspect.signature(parent_schedule).parameters:
                output = parent_schedule(throttle_prefills=throttle_prefills)
            else:
                output = parent_schedule()
        finally:
            if parked:
                for index, request in parked:
                    self.running.insert(min(index, len(self.running)), request)

        scheduled_phases = {
            request_id: phases_before.get(request_id, "prefill")
            for request_id in output.num_scheduled_tokens
        }
        violation = barrier_active and "decode" in scheduled_phases.values()
        self._record_barrier_step(
            {
                "timestamp": time.time(),
                "barrier_active": barrier_active,
                "parked_request_ids": [request.request_id for _, request in parked],
                "scheduled_tokens": dict(output.num_scheduled_tokens),
                "scheduled_phases": scheduled_phases,
                "violation": violation,
            }
        )
        if violation:
            raise RuntimeError("Strict prefill barrier scheduled decode work during prefill")
        return output

    @staticmethod
    def _record_barrier_step(record: dict[str, Any]) -> None:
        path = os.getenv("HEADROOM_1_BARRIER_LOG")
        if not path:
            return
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
