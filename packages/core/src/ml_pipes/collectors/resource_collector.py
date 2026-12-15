from __future__ import annotations

import gc
from collections import deque
from dataclasses import dataclass
from math import isfinite
from threading import TIMEOUT_MAX, Event, Lock, Thread
from time import perf_counter
from typing import Callable

from ml_pipes.collectors.serial_collector import SerialCollector
from ml_pipes.tracing import InvocationTrace


class _RssMonitor:
    def __init__(self, read_rss: Callable[[], int | None], interval_s: float, history_s: float) -> None:
        self._read_rss = read_rss
        self._interval_s = interval_s
        self._history_s = history_s
        self._samples: deque[tuple[float, int]] = deque()
        self._lock = Lock()
        self._stop = Event()
        self._started_at = perf_counter()
        self.rss_start_bytes = self._read_rss()
        self._rss_peak_bytes = self.rss_start_bytes
        self._worker = Thread(target=self._run, name="ml-pipes-resource-monitor", daemon=True)
        try:
            self._worker.start()
        except RuntimeError:
            # Explicit checkpoints still work without a sampling thread.
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                rss = self._read_and_update_peak()
                now = perf_counter()
                if rss is not None:
                    self._samples.append((now, rss))
                while self._samples and self._samples[0][0] < now - self._history_s:
                    self._samples.popleft()
            self._stop.wait(self._interval_s)

    def _read_and_update_peak(self) -> int | None:
        rss = self._read_rss()
        if not self._stop.is_set() and rss is not None:
            if self._rss_peak_bytes is None or rss > self._rss_peak_bytes:
                self._rss_peak_bytes = rss
        return rss

    def read_checkpoint(self) -> tuple[int | None, int | None]:
        with self._lock:
            current = self._read_and_update_peak()
            return current, self._rss_peak_bytes

    def peak_rss(self, start: float, end: float) -> int | None:
        with self._lock:
            if start < max(self._started_at, perf_counter() - self._history_s):
                return None
            peak = None
            for timestamp, rss in reversed(self._samples):
                if timestamp < start:
                    break
                if timestamp <= end:
                    peak = rss if peak is None else max(peak, rss)
            return peak

    def stop(self) -> None:
        self._stop.set()
        if self._worker.is_alive():
            self._worker.join()


@dataclass(frozen=True)
class ResourceReport:
    """A completed invocation and its sampled process memory peak."""

    trace: InvocationTrace
    rss_peak_bytes: int | None

    def __str__(self) -> str:
        return f"{self.trace}\n  {_format_invocation_peak(self.rss_peak_bytes)}"


def _format_invocation_peak(rss: int | None) -> str:
    peak = "unavailable" if rss is None else f"{rss / 1024**2:.2f} MiB"
    return f"Process memory · Sampled peak {peak}"


@dataclass(frozen=True)
class ResourceSummary:
    """Session RSS readings in bytes at the time of a requested checkpoint."""

    rss_start_bytes: int | None
    rss_peak_bytes: int | None
    rss_current_bytes: int | None
    rss_after_gc_bytes: int | None = None


class ResourceCollector(SerialCollector):
    """Sample process RSS in the background and report peaks for received traces.

    Use as a context manager or call stop() when finished sampling.
    """

    def __init__(
        self,
        *,
        sample_interval_s: float = 0.01,
        history_s: float = 60.0,
        print_invocation: bool = False,
    ) -> None:
        super().__init__()
        if not 0 < sample_interval_s <= TIMEOUT_MAX:
            raise ValueError("sample_interval_s must be positive and within the thread timeout limit")
        if not isfinite(history_s) or history_s <= 0:
            raise ValueError("history_s must be positive and finite")
        try:
            import psutil
        except ImportError as exc:
            raise ImportError("ResourceCollector requires psutil. Install it with pip install psutil.") from exc

        process: psutil.Process | None = None

        def read_rss() -> int | None:
            nonlocal process
            try:
                if process is None:
                    process = psutil.Process()
                return process.memory_info().rss
            except (psutil.Error, OSError, NotImplementedError):
                return None

        self.last_report: ResourceReport | None = None
        self._print_invocation = print_invocation
        self._monitor = _RssMonitor(read_rss, sample_interval_s, history_s)

    def _collect(self, trace: InvocationTrace) -> None:
        start = trace.start_time
        peak = None if start is None else self._monitor.peak_rss(start, start + trace.total_duration_s)
        self.last_report = ResourceReport(trace, peak)
        if self._print_invocation:
            print(_format_invocation_peak(peak))

    def summary(self, *, collect_gc: bool = False) -> ResourceSummary:
        """Read session RSS through now and optionally measure RSS after GC.

        Once sampling stops, checkpoints still read current RSS and the
        session peak stays fixed.
        """
        current, peak = self._monitor.read_checkpoint()
        after_gc = None
        if collect_gc:
            gc.collect()
            after_gc, peak = self._monitor.read_checkpoint()
        return ResourceSummary(self._monitor.rss_start_bytes, peak, current, after_gc)

    def stop(self) -> None:
        """Stop and join the sampling thread."""
        self._monitor.stop()

    def __enter__(self) -> ResourceCollector:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
