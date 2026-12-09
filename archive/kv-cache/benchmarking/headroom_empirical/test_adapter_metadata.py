from __future__ import annotations

import unittest

from benchmarking.headroom_empirical.adapters import _merge_measurement_metadata


class AdapterMetadataTest(unittest.TestCase):
    def test_lmcache_metadata_preserves_scheduler_timestamps(self) -> None:
        metrics = {
            "measurement_metadata": {
                "scheduler_scheduled_ts": 10.0,
                "headroom_scheduler_first_token_ts": 11.0,
                "headroom_scheduler_last_token_ts": 12.0,
            }
        }
        record = {"oracle_hbm_materialization_ms": 1.5}

        _merge_measurement_metadata(
            metrics,
            {"lmcache_headroom_timing_records": [record]},
        )

        self.assertEqual(metrics["measurement_metadata"]["scheduler_scheduled_ts"], 10.0)
        self.assertEqual(
            metrics["measurement_metadata"]["headroom_scheduler_first_token_ts"],
            11.0,
        )
        self.assertEqual(
            metrics["measurement_metadata"]["headroom_scheduler_last_token_ts"],
            12.0,
        )
        self.assertEqual(
            metrics["measurement_metadata"]["lmcache_headroom_timing_records"],
            [record],
        )


if __name__ == "__main__":
    unittest.main()
