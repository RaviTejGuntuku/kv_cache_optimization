from __future__ import annotations

import unittest

from benchmarking.asap_prefetch.raw import attach_node_contexts, expand_event_contexts


class RawEventTest(unittest.TestCase):
    def test_d2h_node_is_linked_to_later_reuse_context(self) -> None:
        context = {
            "server": "instrumented_sglang_hicache",
            "sweep": "monotonic",
            "b": 4,
            "k": 18,
            "rep": 0,
            "phase": "reuse",
            "lane": 2,
        }
        rows = attach_node_contexts(
            [
                {"event": "write_buffer_delta", "node_ids": [7]},
                {
                    "event": "h2d_transfer",
                    "node_ids": [7],
                    "node_contexts": [{"node_id": 7, **context}],
                    "contexts": [context],
                },
            ]
        )
        self.assertEqual(rows[0]["contexts"], [context])

    def test_merged_lmcache_bytes_are_split_by_request_size(self) -> None:
        rows = expand_event_contexts(
            {
                "event": "h2d_transfer",
                "bytes": 400,
                "delta_bytes": 400,
                "required_bytes": 400,
                "contexts": [
                    {"server": "lmcache", "rep": 0, "trace_bytes": 100},
                    {"server": "lmcache", "rep": 1, "trace_bytes": 300},
                ],
            }
        )
        self.assertEqual([row["bytes"] for row in rows], [100, 300])
        self.assertEqual([row["delta_bytes"] for row in rows], [100, 300])
        self.assertEqual([row["required_bytes"] for row in rows], [100, 300])

    def test_merged_batch_preserves_distinct_lanes(self) -> None:
        rows = expand_event_contexts(
            {
                "event": "read_buffer_delta",
                "delta_bytes": -400,
                "contexts": [
                    {"server": "hicache", "b": 4, "k": 32, "rep": 0, "lane": lane}
                    for lane in range(4)
                ],
            }
        )
        self.assertEqual([row["lane"] for row in rows], [0, 1, 2, 3])
        self.assertEqual([row["delta_bytes"] for row in rows], [-100] * 4)
        self.assertEqual([row["_duration_weight"] for row in rows], [0.25] * 4)

    def test_merged_transfer_preserves_per_request_transfer_ids(self) -> None:
        rows = expand_event_contexts(
            {
                "event": "kv_arrival_stall",
                "transfer_id": 10,
                "contexts": [
                    {"server": "lmcache", "lane": 0, "transfer_id": 10},
                    {"server": "lmcache", "lane": 1, "transfer_id": 20},
                ],
            }
        )

        self.assertEqual([row["transfer_id"] for row in rows], [10, 20])


if __name__ == "__main__":
    unittest.main()
