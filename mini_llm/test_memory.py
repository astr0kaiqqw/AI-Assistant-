import threading
import unittest
from unittest.mock import patch

import torch

from mini_llm.memory import CURRENT_FIELDS, MemoryMonitor, memory_snapshot


class MemoryMonitorTests(unittest.TestCase):
    def test_controlled_peaks_and_native_counter_are_distinct(self):
        samples = [dict(zip(CURRENT_FIELDS, values, strict=True)) for values in (
            (10, None, None), (25, None, None), (15, None, None),
        )]
        with (patch("mini_llm.memory.memory_snapshot", side_effect=samples),
              patch("mini_llm.memory.lifetime_peak_rss", side_effect=[40, 45])):
            with MemoryMonitor(torch.device("cpu"), 60_000) as monitor:
                monitor.phase = "forward"
                monitor.sample()
                self.assertTrue(monitor.worker.is_alive())
        report = monitor.report()
        self.assertFalse(monitor.worker.is_alive())
        self.assertEqual(report["sample_count"], 3)
        self.assertEqual(report["sampled_peak_bytes"], samples[1])
        self.assertEqual(report["current_bytes"], samples[2])
        self.assertEqual(report["native_process_lifetime_peak_rss_bytes"],
                         {"at_start": 40, "at_end": 45})
        self.assertTrue(report["completed"])
        self.assertEqual(report["samples"][1]["phase"], "forward")

    def test_cpu_periodic_sampling_and_exception_cleanup(self):
        sampled = threading.Event()
        worker_name = "mini-llm-memory"

        def snapshot(process, device):
            value = memory_snapshot(process, device)
            if threading.current_thread().name == worker_name:
                sampled.set()
            return value

        with patch("mini_llm.memory.memory_snapshot", side_effect=snapshot):
            with self.assertRaisesRegex(ValueError, "body failed"):
                with MemoryMonitor(torch.device("cpu"), 5) as monitor:
                    self.assertTrue(sampled.wait(5))
                    raise ValueError("body failed")
        report = monitor.report()
        self.assertFalse(monitor.worker.is_alive())
        self.assertFalse(report["completed"])
        self.assertGreaterEqual(report["sample_count"], 3)
        peaks = report["sampled_peak_bytes"]
        self.assertGreater(peaks["process_rss_bytes"], 0)
        self.assertIsNone(peaks["mps_allocated_bytes"])
        self.assertIsNone(peaks["mps_driver_allocated_bytes"])

    def test_unavailable_mps_counters_are_null(self):
        with (patch.object(torch.mps, "current_allocated_memory", None),
              patch.object(torch.mps, "driver_allocated_memory",
                           side_effect=RuntimeError("counter unsupported"))):
            with MemoryMonitor(torch.device("mps"), 60_000) as monitor:
                pass
        self.assertIsNone(monitor.report()["sampled_peak_bytes"]["mps_allocated_bytes"])
        self.assertIsNone(monitor.report()["sampled_peak_bytes"]["mps_driver_allocated_bytes"])

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_live_and_driver_allocations(self):
        with MemoryMonitor(torch.device("mps"), 60_000) as monitor:
            tensor = torch.ones(4096, device="mps")
            torch.mps.synchronize()
            monitor.sample()
            allocated = tensor.numel() * tensor.element_size()
        peaks = monitor.report()["sampled_peak_bytes"]
        self.assertGreaterEqual(peaks["mps_allocated_bytes"], allocated)
        self.assertGreaterEqual(peaks["mps_driver_allocated_bytes"], peaks["mps_allocated_bytes"])

    def test_interval_must_be_at_least_one_finite_millisecond(self):
        for interval in (0, -1, float("nan"), float("inf")):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                MemoryMonitor(torch.device("cpu"), interval)
