#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create or verify a headroom result inventory")
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _inventory(root: Path) -> list[dict]:
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative_path = path.relative_to(root)
        if (
            path.name in {"artifact_inventory.json", "SHA256SUMS"}
            or relative_path.parts[0] == "analysis"
        ):
            continue
        rows.append(
            {
                "path": str(relative_path),
                "bytes": path.stat().st_size,
                "sha256": _digest(path),
                "jsonl_rows": (
                    sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
                    if path.suffix == ".jsonl"
                    else None
                ),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    inventory_path = args.result_root / "artifact_inventory.json"
    checksum_path = args.result_root / "SHA256SUMS"
    observed = _inventory(args.result_root)
    if args.verify:
        expected = json.loads(inventory_path.read_text(encoding="utf-8"))["files"]
        if observed != expected:
            raise RuntimeError("Local artifacts do not match the GPU-node inventory")
        print(f"Verified {len(observed)} files under {args.result_root}")
        return
    inventory = {"files": observed, "file_count": len(observed)}
    inventory_path.write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    checksum_path.write_text(
        "".join(f"{row['sha256']}  {row['path']}\n" for row in observed),
        encoding="utf-8",
    )
    print(f"Recorded {len(observed)} files under {args.result_root}")


if __name__ == "__main__":
    main()
