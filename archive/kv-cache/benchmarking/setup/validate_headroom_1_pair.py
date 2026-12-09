#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking.analysis_scripts.analyze_headroom_1 import (  # noqa: E402
    _oracle_noise_checks,
    _paired_rows,
    _read_jsonl,
    _validate_identical_transcripts,
    _validate_reuse_coverage,
    _validate_structural_equivalence,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fail-fast validation for one Headroom 1 batch pair"
    )
    parser.add_argument("--lmcache-dir", required=True, type=Path)
    parser.add_argument("--oracle-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def validate_pair(lmcache_dir: Path, oracle_dir: Path) -> dict[str, Any]:
    run_dirs = (lmcache_dir, oracle_dir)
    manifests = [
        json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        for run_dir in run_dirs
    ]
    run_validations = [
        json.loads((run_dir / "pilot_validation.json").read_text(encoding="utf-8"))
        for run_dir in run_dirs
    ]
    request_rows = [
        row
        for run_dir in run_dirs
        for row in _read_jsonl(run_dir / "raw" / "requests.jsonl")
    ]
    cohort_rows = [
        row
        for run_dir in run_dirs
        for row in _read_jsonl(run_dir / "raw" / "cohorts.jsonl")
    ]
    manifest_check = {
        "name": "paired_manifests_match",
        "passed": (
            {manifest["condition"] for manifest in manifests}
            == {"lmcache", "hbm_oracle"}
            and len({manifest["batch_size"] for manifest in manifests}) == 1
            and len({manifest["model"] for manifest in manifests}) == 1
            and len(
                {
                    json.dumps(manifest["turn_shapes"], sort_keys=True)
                    for manifest in manifests
                }
            )
            == 1
        ),
    }
    checks = [
        {
            "name": "condition_runtime_validations_passed",
            "passed": all(validation["passed"] for validation in run_validations),
        },
        manifest_check,
        _validate_structural_equivalence(request_rows),
        _validate_reuse_coverage(request_rows),
        _validate_identical_transcripts(request_rows),
        *_oracle_noise_checks(_paired_rows(cohort_rows)),
    ]
    return {
        "passed": all(check["passed"] for check in checks if check.get("required", True)),
        "checks": checks,
    }


def main() -> None:
    args = parse_args()
    report = validate_pair(args.lmcache_dir, args.oracle_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if not report["passed"]:
        raise RuntimeError(
            "Headroom 1 paired runtime validation failed; inspect " + str(args.output)
        )


if __name__ == "__main__":
    main()
