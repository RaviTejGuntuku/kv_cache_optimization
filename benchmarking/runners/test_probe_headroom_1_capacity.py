from __future__ import annotations

import unittest

from benchmarking.runners.probe_headroom_1_capacity import REQUIRED_GPU_BLOCKS


class CapacityProbeTest(unittest.TestCase):
    def test_required_block_math(self) -> None:
        self.assertEqual(REQUIRED_GPU_BLOCKS, 55296)
        self.assertEqual(REQUIRED_GPU_BLOCKS * 917504, 47.25 * 1024**3)


if __name__ == "__main__":
    unittest.main()
