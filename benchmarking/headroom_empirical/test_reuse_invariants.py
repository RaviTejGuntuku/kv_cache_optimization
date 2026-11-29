from __future__ import annotations

import json
import unittest
from pathlib import Path

from benchmarking.headroom_empirical.case_runner import _oracle_kv_transfer_params
from benchmarking.headroom_empirical.interface import build_request_execution_plan
from benchmarking.headroom_empirical.schema import HeadroomRequest, load_workload_bundle


ROOT = Path(__file__).resolve().parents[2]
REUSE_BUNDLE = (
    ROOT
    / "datasets/processed/empirical_headroom/hotpotqa_rag_reuse_pilot_8req"
)


class ReuseInvariantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_workload_bundle(REUSE_BUNDLE)

    def test_rag_schedule_has_six_document_reuse_requests(self) -> None:
        document_reuse_requests = 0
        for index, request in enumerate(self.bundle.requests):
            history = [item.request_id for item in self.bundle.requests[:index]]
            plan = build_request_execution_plan(
                self.bundle,
                request_id=request.request_id,
                mode="baseline_replay",
                history_request_ids=history,
            )
            occurrence_types = {
                occurrence.object_id: occurrence.object_type
                for occurrence in plan.ordered_occurrences
            }
            reusable_documents = [
                object_id
                for object_id in plan.reusable_object_ids
                if occurrence_types[object_id] != "prefix_exact"
            ]
            if index in (0, 4):
                self.assertEqual(reusable_documents, [])
            else:
                self.assertEqual(len(set(reusable_documents)), 3)
                document_reuse_requests += 1
        self.assertEqual(document_reuse_requests, 6)

    def test_schedule_contains_required_permutations(self) -> None:
        requests = self.bundle.requests
        first_seed = requests[0].metadata["document_order"]
        self.assertEqual(requests[1].metadata["document_order"], first_seed)
        self.assertNotEqual(requests[2].metadata["document_order"], first_seed)
        self.assertEqual(requests[2].metadata["document_order"][0], first_seed[0])

        second_seed = requests[4].metadata["document_order"]
        for request in requests[5:]:
            self.assertEqual(set(request.metadata["document_order"]), set(second_seed))
            self.assertNotEqual(request.metadata["document_order"], second_seed)

    def test_first_touch_preload_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "first-touch"):
            build_request_execution_plan(
                self.bundle,
                request_id="rag_req_0000",
                mode="oracle0",
                history_request_ids=[],
                preload_object_ids=["rag_exact_scott_derrickson_0000"],
            )

    def test_oracle_segment_override_only_maps_eligible_objects(self) -> None:
        class Adapter:
            blend_special_str = "sep"

            @staticmethod
            def tokenize_text(_text: str) -> list[int]:
                return [9]

        request = HeadroomRequest(
            request_id="r",
            track="broad",
            prompt="",
            prompt_tokens=7,
            output_len=1,
            reusable_object_ids=["prefix", "a", "b"],
            metadata={
                "prompt_token_ids": [1, 9, 2, 9, 3, 9, 4],
                "oracle_preload_prompt_token_ids": [11, 9, 12, 9, 13, 9, 14],
                "object_occurrences": [
                    {"object_id": "prefix", "occurrence_index": 0},
                    {"object_id": "a", "occurrence_index": 1},
                    {"object_id": "b", "occurrence_index": 2},
                ],
            },
        )
        params = _oracle_kv_transfer_params(Adapter(), request, ["a"])
        mapped = json.loads(params["lmcache.oracle.source_segments_token_ids"])
        self.assertEqual(mapped, [None, [12], None, None])


if __name__ == "__main__":
    unittest.main()
