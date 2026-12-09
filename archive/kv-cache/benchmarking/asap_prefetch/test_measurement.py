import unittest

from benchmarking.asap_prefetch.measurement import prefill_latency_ms, validate_completion
from benchmarking.asap_prefetch.accounting import causally_order_read_events


class MeasurementTest(unittest.TestCase):
    def events(self):
        return [
            {"event": "prefill_admitted", "timestamp_ns": 100, "clock": "cpu_monotonic"},
            {"event": "prefill_completed", "timestamp_ns": 10_000_100,
             "clock": "cpu_monotonic", "timing_scope": "host_observed_cuda_completion",
             "attention_backend_class": "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend",
             "attention_backend_version": 3, "batch_size": 4, "extend_num_tokens": 2048},
            # Deliberately incompatible CUDA origin: must not enter primary latency.
            {"event": "prefill_forward", "timestamp_ns": -999, "end_timestamp_ns": 1},
        ]

    def test_single_clock_latency(self):
        self.assertEqual(prefill_latency_ms(self.events()), 10)
        validate_completion(self.events(), batch_size=4, fresh_tokens=2048)

    def test_rejects_wrong_kernel_work_batch_clock_or_boundary(self):
        for field, value in [("attention_backend_version", 2), ("batch_size", 1),
                             ("extend_num_tokens", 1024), ("clock", "cuda"),
                             ("timestamp_ns", 50)]:
            with self.subTest(field=field):
                events = self.events()
                events[1][field] = value
                with self.assertRaises(ValueError):
                    validate_completion(events, batch_size=4, fresh_tokens=2048)

    def test_missing_completion_fails_instead_of_using_mixed_clocks(self):
        with self.assertRaises(ValueError):
            prefill_latency_ms(self.events()[::2])

    def test_gpu_occupancy_is_not_repaired(self):
        events = [{"timestamp_ns": 1, "clock": "cuda", "state": "RESERVED", "delta_bytes": -1},
                  {"timestamp_ns": 2, "clock": "cuda", "state": "RESERVED", "delta_bytes": 1}]
        self.assertEqual(causally_order_read_events(events), events)
