from __future__ import annotations

import dataclasses
import pickle
import unittest

from benchmarking.headroom_studies.headroom_2_probe import (
    CollectHeadroomTwoProbe,
    InstallHeadroomTwoProbe,
    PrepareHeadroomTwoTransfer,
    RunIdleHeadroomTwoTransfer,
    _base_probe_result,
    validate_transfer_config,
)


class HeadroomTwoProbeTest(unittest.TestCase):
    def test_probe_result_retains_active_query_shape(self) -> None:
        result = _base_probe_result(
            {
                "config": {"mode": "control", "sample_id": "sample-1"},
                "active_query_tokens": 512,
            },
            1.25,
        )
        self.assertEqual(result["active_query_tokens"], 512)
        self.assertEqual(result["overlap_window_ms"], 1.25)
        with self.assertRaisesRegex(RuntimeError, "did not capture"):
            _base_probe_result(
                {"config": {"mode": "control"}, "active_query_tokens": None},
                1.25,
            )

    def test_rpc_operations_are_callable_non_dataclass_objects(self) -> None:
        operations = (
            InstallHeadroomTwoProbe("/tmp/control.json", 32768),
            PrepareHeadroomTwoTransfer("h2d", 32768, 17),
            CollectHeadroomTwoProbe(),
            RunIdleHeadroomTwoTransfer("h2d", 32768, 1, 0, 17),
        )
        self.assertTrue(all(callable(operation) for operation in operations))
        self.assertTrue(
            all(not dataclasses.is_dataclass(operation) for operation in operations)
        )
        restored = [pickle.loads(pickle.dumps(operation)) for operation in operations]
        self.assertTrue(all(callable(operation) for operation in restored))

    def test_valid_modes(self) -> None:
        validate_transfer_config({"mode": "off"}, 1024)
        validate_transfer_config({"mode": "control"}, 1024)
        validate_transfer_config({"mode": "dma", "direction": "h2d", "bytes": 1024}, 1024)

    def test_dma_requires_valid_direction_and_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "direction"):
            validate_transfer_config({"mode": "dma", "direction": "bad", "bytes": 1}, 1024)
        with self.assertRaisesRegex(ValueError, "DMA bytes"):
            validate_transfer_config({"mode": "dma", "direction": "h2d", "bytes": 1025}, 1024)


if __name__ == "__main__":
    unittest.main()
