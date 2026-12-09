from __future__ import annotations

import unittest

from benchmarking.asap_prefetch.accounting import (
    integrate_read_occupancy,
    integrate_write_occupancy,
    summarize,
)


class AccountingTest(unittest.TestCase):
    def test_integrates_reservation_and_early_residency(self) -> None:
        events = [
            {"timestamp_ns": 0, "state": "RESERVED", "delta_bytes": 100},
            {"timestamp_ns": 1_000_000, "state": "RESERVED", "delta_bytes": -100},
            {"timestamp_ns": 1_000_000, "state": "IN_FLIGHT_H2D", "delta_bytes": 100},
            {"timestamp_ns": 3_000_000, "state": "IN_FLIGHT_H2D", "delta_bytes": -100},
            {"timestamp_ns": 3_000_000, "state": "READY_NOT_CONSUMED", "delta_bytes": 100},
            {"timestamp_ns": 6_000_000, "state": "READY_NOT_CONSUMED", "delta_bytes": -100},
        ]
        result = integrate_read_occupancy(
            events, interval_start_ns=0, interval_end_ns=6_000_000
        )
        self.assertEqual(result["reservation_byte_ms"], 600.0)
        self.assertEqual(result["early_resident_byte_ms"], 300.0)
        self.assertEqual(result["mean_reserved_bytes"], 100.0)
        self.assertEqual(result["p95_reserved_bytes"], 100.0)
        self.assertEqual(result["peak_reserved_bytes"], 100.0)
        self.assertEqual(result["final_reserved_bytes"], 0.0)
        self.assertAlmostEqual(result["reserved_mean_bytes"], 100 / 6)
        self.assertAlmostEqual(result["in_flight_h2d_mean_bytes"], 200 / 6)
        self.assertEqual(result["ready_not_consumed_mean_bytes"], 50.0)
        self.assertEqual(result["reserved_peak_bytes"], 100.0)
        self.assertEqual(result["in_flight_h2d_peak_bytes"], 100.0)
        self.assertEqual(result["ready_not_consumed_peak_bytes"], 100.0)

    def test_rejects_negative_state(self) -> None:
        with self.assertRaisesRegex(ValueError, "negative occupancy"):
            integrate_read_occupancy(
                [{"timestamp_ns": 0, "state": "RESERVED", "delta_bytes": -1}],
                interval_start_ns=0,
                interval_end_ns=1,
            )

    def test_repairs_late_reservation_log(self) -> None:
        result = integrate_read_occupancy(
            [
                {
                    "timestamp_ns": 100,
                    "state": "RESERVED",
                    "delta_bytes": -100,
                    "lane": 0,
                },
                {
                    "timestamp_ns": 110,
                    "state": "RESERVED",
                    "delta_bytes": 100,
                    "lane": 0,
                },
                {
                    "timestamp_ns": 120,
                    "state": "IN_FLIGHT_H2D",
                    "delta_bytes": 100,
                    "lane": 0,
                },
                {
                    "timestamp_ns": 130,
                    "state": "IN_FLIGHT_H2D",
                    "delta_bytes": -100,
                    "lane": 0,
                },
            ],
            interval_start_ns=100,
            interval_end_ns=130,
        )

        self.assertEqual(result["final_reserved_bytes"], 0.0)
        self.assertEqual(result["peak_reserved_bytes"], 100.0)

    def test_integrates_in_flight_write_occupancy(self) -> None:
        result = integrate_write_occupancy(
            [
                {"timestamp_ns": 1_000_000, "state": "IN_FLIGHT_D2H", "delta_bytes": 200},
                {"timestamp_ns": 4_000_000, "state": "IN_FLIGHT_D2H", "delta_bytes": -200},
            ],
            interval_start_ns=1_000_000,
            interval_end_ns=4_000_000,
        )
        self.assertEqual(result["write_buffer_byte_ms"], 600.0)
        self.assertEqual(result["mean_write_buffer_bytes"], 200.0)
        self.assertEqual(result["p95_write_buffer_bytes"], 200.0)
        self.assertEqual(result["peak_write_buffer_bytes"], 200.0)
        self.assertEqual(result["final_write_buffer_bytes"], 0.0)

    def test_summary_has_confidence_interval(self) -> None:
        result = summarize([1, 2, 3, 4])
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["median"], 2.5)
        self.assertEqual(result["p10"], 1.0)
        self.assertEqual(result["p90"], 4.0)
        self.assertLess(result["ci95_low"], result["mean"])
        self.assertGreater(result["ci95_high"], result["mean"])


if __name__ == "__main__":
    unittest.main()
