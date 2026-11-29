#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.headroom_empirical.schema import (
    HeadroomRequest,
    WorkloadBundle,
    load_workload_bundle,
    write_workload_bundle,
)
from benchmarking.workload_generators.generate_empirical_headroom_workloads import (
    perturb_text,
)


SCHEDULE = (
    (0, (0, 1, 2), (), "seed"),
    (0, (0, 1, 2), (), "same_order"),
    (0, (0, 2, 1), (), "partial_permutation"),
    (0, (0, 1, 2), (2,), "partial_permutation_approx"),
    (1, (0, 1, 2), (), "seed"),
    (1, (1, 2, 0), (), "full_permutation"),
    (1, (2, 0, 1), (1,), "full_permutation_approx"),
    (1, (1, 0, 2), (0, 2), "full_permutation_approx"),
)


def _source_occurrences(request: HeadroomRequest) -> tuple[dict, list[dict]]:
    occurrences = sorted(
        request.metadata["object_occurrences"],
        key=lambda occurrence: int(occurrence["occurrence_index"]),
    )
    return occurrences[0], occurrences[1:]


def build_bundle(source: WorkloadBundle) -> WorkloadBundle:
    if len(source.requests) < 3:
        raise ValueError("RAG reuse pilot requires at least three source requests")
    source_requests = [source.requests[0], source.requests[2]]
    prefix_occurrence, _ = _source_occurrences(source_requests[0])
    prefix_id = str(prefix_occurrence["object_id"])
    prefix_text = str(prefix_occurrence["text"])
    separator = " # # "
    requests: list[HeadroomRequest] = []
    used_object_ids = {prefix_id}

    for request_idx, (group, permutation, approximate_ranks, pattern) in enumerate(
        SCHEDULE
    ):
        source_request = source_requests[group]
        _, source_documents = _source_occurrences(source_request)
        documents = [source_documents[index] for index in permutation]
        question = str(source_request.metadata["question"])
        if pattern != "seed":
            question += f" Answer concisely; retrieval variant {request_idx}."

        rendered_documents: list[str] = []
        occurrences = [
            {
                **prefix_occurrence,
                "occurrence_index": 0,
                "token_start": 0,
                "token_end": int(prefix_occurrence["token_end"]),
            }
        ]
        cursor = int(prefix_occurrence["token_end"])
        request_object_ids = [prefix_id]
        for rank, source_document in enumerate(documents):
            object_id = str(source_document["object_id"])
            canonical_text = str(source_document["text"])
            is_approximate = rank in approximate_ranks
            rendered_text = (
                perturb_text(canonical_text, step=9 + rank)
                if is_approximate
                else canonical_text
            )
            token_length = max(
                1,
                int(source_document["token_end"])
                - int(source_document["token_start"]),
            )
            occurrences.append(
                {
                    **source_document,
                    "object_type": (
                        "approximate"
                        if is_approximate
                        else "nonprefix_exact"
                    ),
                    "occurrence_index": rank + 1,
                    "token_start": cursor,
                    "token_end": cursor + token_length,
                    "text": rendered_text,
                }
            )
            cursor += token_length
            rendered_documents.append(rendered_text)
            request_object_ids.append(object_id)
            used_object_ids.add(object_id)

        prompt = (
            prefix_text
            + f"\n\n{separator}\n"
            + f"\n\n{separator}\n".join(rendered_documents)
            + f"\n\n{separator}\nQuestion: {question}\nShort answer:"
        )
        metadata = dict(source_request.metadata)
        metadata.update(
            {
                "question": question,
                "object_occurrences": occurrences,
                "reuse_group": group,
                "reuse_pattern": pattern,
                "is_first_touch_seed": pattern == "seed",
                "document_order": [
                    str(document["object_id"]) for document in documents
                ],
                "approximate_occurrence_ranks": list(approximate_ranks),
            }
        )
        for key in (
            "prompt_token_ids",
            "oracle_preload_prompt_token_ids",
            "runtime_alignment_model",
            "runtime_prompt_tokens",
            "runtime_alignment_success",
            "runtime_alignment_errors",
            "workload_object_occurrences",
        ):
            metadata.pop(key, None)
        requests.append(
            HeadroomRequest(
                request_id=f"rag_req_{request_idx:04d}",
                track="broad",
                prompt=prompt,
                prompt_tokens=source_request.prompt_tokens,
                output_len=source_request.output_len,
                reusable_object_ids=request_object_ids,
                metadata=metadata,
            )
        )

    objects = [obj for obj in source.objects if obj.object_id in used_object_ids]
    return WorkloadBundle(
        bundle_name="hotpotqa_rag_reuse_pilot_8req",
        track="broad",
        description=(
            "Eight-request HotpotQA RAG reuse pilot with same-order, partial, "
            "and full document permutations."
        ),
        model_hint=source.model_hint,
        objects=objects,
        requests=requests,
        metadata={
            **source.metadata,
            "reuse_pilot": True,
            "reuse_groups": 2,
            "requests_per_group": 4,
            "first_touch_seed_requests": ["rag_req_0000", "rag_req_0004"],
            "expected_document_reuse_eligible_requests": 6,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = build_bundle(load_workload_bundle(args.source))
    write_workload_bundle(args.output, bundle)
    print(args.output)


if __name__ == "__main__":
    main()
