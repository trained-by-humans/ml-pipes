from __future__ import annotations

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
        self._worker = Thread(target=self._run, name="ml-pipes-resource-monitor", daemon=True)
        try:
            self._worker.start()
        except RuntimeError:
            # If the process cannot start a thread, reports will have no samples.
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                rss = self._read_rss()
                now = perf_counter()
                if rss is not None:
                    self._samples.append((now, rss))
                while self._samples and self._samples[0][0] < now - self._history_s:
                    self._samples.popleft()
            self._stop.wait(self._interval_s)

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
        peak = "unavailable" if self.rss_peak_bytes is None else f"{self.rss_peak_bytes / 1024**2:.2f} MiB"
        return f"{self.trace}\n  Process memory · Sampled peak {peak}"


class ResourceCollector(SerialCollector):
    """Sample process RSS in the background and print a report for each trace.

    Use as a context manager or call stop() when finished sampling.
    """

    def __init__(self, *, sample_interval_s: float = 0.01, history_s: float = 60.0) -> None:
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
        self._monitor = _RssMonitor(read_rss, sample_interval_s, history_s)

    def _collect(self, trace: InvocationTrace) -> None:
        start = trace.start_time
        peak = None if start is None else self._monitor.peak_rss(start, start + trace.total_duration_s)
        report = ResourceReport(trace, peak)
        self.last_report = report
        print(report)

    def stop(self) -> None:
        """Stop and join the sampling thread."""
        self._monitor.stop()

    def __enter__(self) -> ResourceCollector:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
