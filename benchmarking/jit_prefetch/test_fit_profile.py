import unittest

from benchmarking.jit_prefetch.fit_profile import fit_profile


def compute_row(run_id: str, blocks: int, batch: int) -> dict[str, str]:
    tokens = blocks * 16
    duration = 1.0 + 0.5 * blocks + 0.25 * batch
    return {
        "kind": "compute",
        "run_id": run_id,
        "duration_ms": str(duration),
        "logical_prompt_blocks": str(blocks),
        "recomputed_blocks": str(blocks // 2),
        "B_req": str(batch),
        "total_batch_tokens": str(tokens),
        "active_decode_requests": "0",
    }


def transfer_row(run_id: str, byte_count: int) -> dict[str, str]:
    return {
        "kind": "transfer",
        "run_id": run_id,
        "duration_ms": str(0.2 + byte_count / 1000.0),
        "bytes": str(byte_count),
    }


class TestFitProfile(unittest.TestCase):
    def test_fits_runtime_profile_schema(self):
        rows = []
        for run in range(4):
            for blocks in range(1, 12):
                rows.append(compute_row(f"compute-{run}", blocks, 1 + blocks % 3))
            for byte_count in range(100, 1300, 100):
                rows.append(transfer_row(f"transfer-{run}", byte_count))

        profile = fit_profile(rows, validation_fraction=0.25)

        self.assertEqual(profile["schema_version"], "jit_prefetch_profile.v1")
        self.assertAlmostEqual(
            profile["transfer"]["bandwidth_bytes_per_ms"], 1000.0, places=2
        )
        self.assertGreaterEqual(profile["cold_start_margin_ms"], 0.0)
        self.assertIn("logical_prompt_blocks", profile["compute"]["coefficients"])
        self.assertEqual(profile["validation"]["split"], "whole_run_id")


if __name__ == "__main__":
    unittest.main()
