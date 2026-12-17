"""Optional training timings, kept outside deterministic learner artefacts."""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .storage import write


def resources():
    peak = None
    if os.name == "nt":
        import ctypes as c
        from ctypes import wintypes

        class Counters(c.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, c.c_size_t)
                for name in (
                    "peak",
                    "working",
                    "peak_paged",
                    "paged",
                    "peak_nonpaged",
                    "nonpaged",
                    "pagefile",
                    "peak_pagefile",
                )
            ]

        kernel = c.WinDLL("kernel32", use_last_error=True)
        psapi = c.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, c.c_void_p, wintypes.DWORD]
        data = Counters()
        data.cb = c.sizeof(data)
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), c.byref(data), data.cb):
            peak = data.peak
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    return {
        "logical_cpus": os.cpu_count(),
        "python_threads": threading.active_count(),
        "peak_rss_bytes": peak,
        "process_cpu_seconds": time.process_time(),
    }


class TrainingProfile:
    """Inclusive stage durations; parallel worker time must not be added to wall time."""

    def __init__(self):
        self.started = time.perf_counter()
        self.initial = resources()
        self._stages = {}
        self._updates = []
        self._lock = threading.Lock()

    @contextmanager
    def measure(self, stage):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            with self._lock:
                row = self._stages.setdefault(stage, {"calls": 0, "seconds": 0.0, "max_seconds": 0.0})
                row["calls"] += 1
                row["seconds"] += elapsed
                row["max_seconds"] = max(row["max_seconds"], elapsed)

    def snapshot(self):
        end = resources()
        with self._lock:
            stages = {key: dict(value) for key, value in self._stages.items()}
            updates = list(self._updates)
        return {
            "schema": "virtlab.training-profile.v1",
            "wall_seconds": time.perf_counter() - self.started,
            "cpu_seconds": end["process_cpu_seconds"] - self.initial["process_cpu_seconds"],
            "resources": end,
            "stages": stages,
            "updates": updates,
            "timing_scope": "inclusive; worker durations overlap each other and sampling wall time",
            "world_step_scope": "native physics, IK and observation conversion; not independently separable",
        }

    def save(self, destination, **metadata):
        write(Path(destination), {**self.snapshot(), **metadata})

    def completed_update(self, iteration, seconds):
        with self._lock:
            self._updates.append({"iteration": iteration, "wall_seconds": seconds})
