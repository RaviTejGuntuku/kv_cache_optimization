from __future__ import annotations

import sys
import types
import unittest
from dataclasses import dataclass


class _FakeScheduler:
    pass


vllm = types.ModuleType("vllm")
v1 = types.ModuleType("vllm.v1")
core = types.ModuleType("vllm.v1.core")
sched = types.ModuleType("vllm.v1.core.sched")
scheduler = types.ModuleType("vllm.v1.core.sched.scheduler")
scheduler.Scheduler = _FakeScheduler
sys.modules.setdefault("vllm", vllm)
sys.modules.setdefault("vllm.v1", v1)
sys.modules.setdefault("vllm.v1.core", core)
sys.modules.setdefault("vllm.v1.core.sched", sched)
sys.modules.setdefault("vllm.v1.core.sched.scheduler", scheduler)

from benchmarking.headroom_studies.cohort_scheduler import (  # noqa: E402
    any_prefill_pending,
    request_needs_prefill,
)


@dataclass
class Request:
    num_computed_tokens: int
    num_prompt_tokens: int


class CohortSchedulerTest(unittest.TestCase):
    def test_prefill_detection(self) -> None:
        self.assertTrue(request_needs_prefill(Request(63, 64)))
        self.assertFalse(request_needs_prefill(Request(64, 64)))
        self.assertFalse(request_needs_prefill(Request(65, 64)))

    def test_barrier_spans_running_and_waiting_requests(self) -> None:
        self.assertTrue(
            any_prefill_pending(
                ([Request(64, 64)], [Request(0, 64)], [])
            )
        )
        self.assertFalse(any_prefill_pending(([Request(65, 64)], [], [])))


if __name__ == "__main__":
    unittest.main()
