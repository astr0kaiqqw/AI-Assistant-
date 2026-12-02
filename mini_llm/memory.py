"""Sample process and allocator memory without synchronizing the device."""

import math
import resource
import sys
from datetime import UTC, datetime
from threading import Event, Lock, Thread
from time import perf_counter

import psutil
import torch


CURRENT_FIELDS = ("process_rss_bytes", "mps_allocated_bytes", "mps_driver_allocated_bytes")
DEFAULT_INTERVAL_MS = 20


def validate_interval(interval_ms):
    if not math.isfinite(interval_ms) or interval_ms < 1:
        raise ValueError("Memory sampling interval must be finite and at least 1 ms")


def memory_snapshot(process, device):
    def mps_counter(name):
        counter = getattr(torch.mps, name, None) if device.type == "mps" else None
        if callable(counter):
            try:
                return counter()
            except (RuntimeError, NotImplementedError):
                return None
        return None

    return dict(zip(CURRENT_FIELDS, (
        process.memory_info().rss,
        mps_counter("current_allocated_memory"),
        mps_counter("driver_allocated_memory"),
    ), strict=True))


def lifetime_peak_rss():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss
    if sys.platform.startswith("linux"):
        return rss * 1024
    return None


class MemoryMonitor:
    """Single-use sampler with explicit phase markers and a joined worker."""

    def __init__(self, device, interval_ms=DEFAULT_INTERVAL_MS):
        validate_interval(interval_ms)
        self.device = device
        self.interval_ms = interval_ms
        self.process = psutil.Process()
        self.phase = "initial"
        self.samples = []
        self.error = None
        self.stop = Event()
        self.lock = Lock()
        self.worker = Thread(target=self._run, name="mini-llm-memory")
        self.started_at = None
        self.completed = None

    def __enter__(self):
        if self.started_at is not None:
            raise RuntimeError("MemoryMonitor instances can only be started once")
        self.started_at = datetime.now(UTC).isoformat()
        self.start = perf_counter()
        self.native_peak_start = lifetime_peak_rss()
        self.sample()
        self.worker.start()
        return self

    def sample(self):
        with self.lock:
            self.samples.append({
                "seconds": perf_counter() - self.start,
                "phase": self.phase,
                **memory_snapshot(self.process, self.device),
            })

    def _run(self):
        while not self.stop.wait(self.interval_ms / 1000):
            try:
                self.sample()
            except Exception as error:
                self.error = str(error)
                return

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop.set()
        self.worker.join()
        try:
            self.sample()
        except Exception as error:
            self.error = str(error)
        self.native_peak_end = lifetime_peak_rss()
        self.completed = exc_type is None

    def report(self):
        peaks = {
            field: max((sample[field] for sample in self.samples if sample[field] is not None), default=None)
            for field in CURRENT_FIELDS
        }
        return {
            "schema_version": 1,
            "device": str(self.device),
            "started_at_utc": self.started_at,
            "completed": self.completed,
            "sampling_error": self.error,
            "interval_ms": self.interval_ms,
            "sample_count": len(self.samples),
            "measurement_notes": {
                "sampled_peaks": "Maximum of periodic and boundary samples; transient spikes can be missed.",
                "native_rss_peak": "OS high-water mark since process creation; not scoped to this session.",
                "mps": "Current allocator counters only. RSS and MPS allocations overlap in unified memory.",
            },
            "current_bytes": {field: self.samples[-1][field] for field in CURRENT_FIELDS},
            "sampled_peak_bytes": peaks,
            "native_process_lifetime_peak_rss_bytes": {
                "at_start": self.native_peak_start,
                "at_end": self.native_peak_end,
            },
            "samples": self.samples,
        }
