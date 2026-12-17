"""Ordered CPU sampling with one independently owned world per worker."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

from .episodes import Episodes


def validate_workers(workers):
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("Expected workers in [1, 32]")
    return workers


def cpu_budget():
    """Reserve two logical CPUs and cap the default sampling budget at eight."""
    value = os.environ.get("VIRTLAB_CPU_BUDGET")
    if value is not None:
        try:
            count = int(value)
        except ValueError as exc:
            raise ValueError("VIRTLAB_CPU_BUDGET must be an integer in [1, 32]") from exc
        if not 1 <= count <= 32:
            raise ValueError("VIRTLAB_CPU_BUDGET must be an integer in [1, 32]")
        return count
    return min(8, max(1, (os.cpu_count() or 1) - 2))


class CpuSlots:
    """OS-owned slots shared by this user's training processes and projects.

    Locks live only for an episode, so exceptions and process death release
    capacity without PID leases. All participating processes should use the
    same VIRTLAB_CPU_BUDGET. This budgets sampling, not arbitrary external work.
    """

    def __init__(self, capacity=None, directory=None):
        self.capacity = cpu_budget() if capacity is None else validate_workers(capacity)
        base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir()))
        user = str(os.getuid()) if hasattr(os, "getuid") else "user"
        self.directory = Path(directory) if directory else base / f"virtlab-cpu-slots-v1-{user}"

    @staticmethod
    def _lock(stream):
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    @staticmethod
    def _unlock(stream):
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def acquire(self, cancelled):
        self.directory.mkdir(parents=True, exist_ok=True)
        acquired = None
        try:
            while acquired is None:
                if cancelled():
                    raise CancelledError("CPU sampling cancelled")
                for index in range(self.capacity):
                    stream = (self.directory / f"slot-{index}").open("a+b")
                    try:
                        if stream.tell() == 0:
                            stream.write(b"\0")
                            stream.flush()
                        self._lock(stream)
                    except (BlockingIOError, PermissionError):
                        stream.close()
                        continue
                    except OSError as exc:
                        stream.close()
                        if exc.errno in (11, 13, 35, 36):
                            continue
                        raise
                    except BaseException:
                        stream.close()
                        raise
                    acquired = stream
                    break
                if acquired is None:
                    time.sleep(0.01)
            yield
        finally:
            if acquired is not None:
                try:
                    self._unlock(acquired)
                finally:
                    acquired.close()


class EpisodePool:
    """Reuse worlds and worker threads for a complete training invocation."""

    def __init__(self, episodes, workers=1, *, profile=None, cancel=None):
        self.requested = validate_workers(workers)
        self.slots = CpuSlots()
        self.workers = min(workers, self.slots.capacity)
        self.episodes = episodes
        self.profile = profile
        self.cancel = cancel
        self._abort = threading.Event()
        self._local = threading.local()
        self._executor = None
        self._closed = False

    def cancelled(self):
        return self._abort.is_set() or bool(self.cancel and self.cancel())

    def _run(self, task, split):
        if self.cancelled():
            raise CancelledError("CPU sampling cancelled")
        with self.slots.acquire(self.cancelled):
            if self.workers == 1:
                episodes = self.episodes
            else:
                if not hasattr(self._local, "episodes"):
                    self._local.episodes = Episodes(self.episodes.scene, self.episodes.config)
                episodes = self._local.episodes
            policy, seed = task
            trial = episodes.run(policy, seed, split=split, profile=self.profile, cancel=self.cancelled)
            # The final policy/control call can request cancellation after the
            # last pre-step check. Serial and single-task batches must discard
            # that rollout just as the asynchronous result path does.
            if self.cancelled():
                raise CancelledError("CPU sampling cancelled")
            return trial

    def run(self, policy, seed, *, split):
        return self.run_many([(policy, seed)], split=split)[0]

    def run_many(self, tasks, *, split):
        if self._closed:
            raise RuntimeError("Episode pool is closed")
        if self.workers == 1 or len(tasks) == 1:
            return [self._run(task, split) for task in tasks]
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self.workers, thread_name_prefix="virtlab-sampling"
            )
        futures = [self._executor.submit(self._run, task, split) for task in tasks]
        try:
            # Detect failures promptly, but reduce rewards only in submission order.
            for future in as_completed(futures):
                future.result()
            if self.cancelled():
                raise CancelledError("CPU sampling cancelled")
            return [future.result() for future in futures]
        except BaseException:
            self._abort.set()
            for future in futures:
                future.cancel()
            raise

    def close(self):
        self._closed = True
        self._abort.set()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self.episodes.world = None
        self._local = threading.local()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
