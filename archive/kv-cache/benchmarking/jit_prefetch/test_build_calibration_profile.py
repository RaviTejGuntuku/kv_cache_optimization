from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarking.jit_prefetch.build_calibration_profile import (
    TRANSFER_BLOCK_CANDIDATES,
    build,
    select_batch_blocks,
)


class BuildCalibrationProfileTest(unittest.TestCase):
    def test_selects_smallest_batch_near_bandwidth_plateau(self) -> None:
        bandwidth = {1: 10.0, 4: 40.0, 8: 91.0, 16: 100.0, 32: 99.0}
        self.assertEqual(select_batch_blocks(bandwidth), 8)

    def test_build_writes_profile_and_runtime_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "calibration" / "server_events.jsonl"
            trace.parent.mkdir()
            rows = []
            for run_index, batch_size in enumerate((1, 16, 32)):
                for k in TRANSFER_BLOCK_CANDIDATES:
                    for layer in range(8):
                        common = {
                            "phase": "reuse",
                            "B": batch_size,
                            "K": k,
                            "repetition": run_index,
                            "layer": layer,
                        }
                        rows.append(
                            {
                                **common,
                                "event": "layer_compute",
                                "duration_ms": 0.1 + batch_size * k / 10_000,
                            }
                        )
                    rows.append(
                        {
                            "event": "h2d_transfer",
                            "layer": 0,
                            "duration_ms": 0.05 + k / 100,
                            "bytes": k * 1024,
                            "contexts": [
                                {
                                    "b": 1,
                                    "k": k,
                                    "rep": run_index,
                                    "phase": "reuse",
                                }
                            ],
                        }
                    )
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows))

            output = root / "output"
            result = build(root / "calibration", output)

            self.assertTrue((output / "raw_profile.csv").is_file())
            self.assertTrue((output / "jit_profile.json").is_file())
            self.assertEqual(
                result["runtime"]["reserve_blocks"],
                2 * result["runtime"]["batch_blocks"],
            )
            self.assertEqual(
                result["profile"]["calibration"]["compute_rows"], 15
            )


if __name__ == "__main__":
    unittest.main()
