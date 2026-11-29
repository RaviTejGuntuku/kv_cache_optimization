#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.asap_prefetch.workload import build_study_plan


def parse_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the compact ASAP prefetch study workload manifest."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-k", type=int, required=True)
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32")
    parser.add_argument("--sweeps", default="fast,medium")
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--fresh-tokens", type=int, default=16)
    args = parser.parse_args()

    plan = build_study_plan(
        sweeps=[item for item in args.sweeps.split(",") if item],
        batch_sizes=parse_ints(args.batch_sizes),
        maximum_k=args.maximum_k,
        repetitions=args.repetitions,
        fresh_tokens=args.fresh_tokens,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print(
        f"Wrote {len(plan['points'])} point repetitions to {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
