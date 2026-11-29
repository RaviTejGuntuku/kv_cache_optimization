from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmarking.setup.finalize_headroom_results import _inventory


class ArtifactInventoryTest(unittest.TestCase):
    def test_inventory_counts_jsonl_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "raw").mkdir()
            (root / "raw" / "rows.jsonl").write_text('{"x": 1}\n\n{"x": 2}\n', encoding="utf-8")
            row = _inventory(root)[0]
            self.assertEqual(row["path"], "raw/rows.jsonl")
            self.assertEqual(row["jsonl_rows"], 2)
            self.assertEqual(len(row["sha256"]), 64)

    def test_inventory_excludes_locally_derived_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "raw").mkdir()
            (root / "raw" / "rows.jsonl").write_text('{"x": 1}\n', encoding="utf-8")
            (root / "analysis").mkdir()
            (root / "analysis" / "summary.csv").write_text("x\n1\n", encoding="utf-8")

            self.assertEqual(
                [row["path"] for row in _inventory(root)],
                ["raw/rows.jsonl"],
            )


if __name__ == "__main__":
    unittest.main()
