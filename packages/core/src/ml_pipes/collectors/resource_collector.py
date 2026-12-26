from __future__ import annotations

import gc
from collections import deque
from dataclasses import dataclass
from math import isfinite
from os import getpid
from threading import TIMEOUT_MAX, Event, Lock, Thread
from time import perf_counter
from typing import Callable, NamedTuple, TypeVar

from ml_pipes.collectors.serial_collector import SerialCollector
from ml_pipes.tracing import InvocationTrace


_T = TypeVar("_T")


class _Sample(NamedTuple):
    started_at: float
    ended_at: float
    rss_bytes: int | None = None
    cpu_time_total_s: float | None = None
    thread_count: int | None = None


class _Usage(NamedTuple):
    rss_peak_bytes: int | None = None
    cpu_time_s: float | None = None
    average_cores: float | None = None
    peak_thread_count: int | None = None


def _peak(previous: int | None, reading: int | None) -> int | None:
    if reading is not None and (previous is None or reading > previous):
        return reading
    return previous


def _cpu_usage(first: _Sample | None, last: _Sample | None) -> tuple[float | None, float | None]:
    if first is None or last is None:
        return None, None
    initial, final = first.cpu_time_total_s, last.cpu_time_total_s
    elapsed = last.ended_at - first.ended_at
    if initial is None or final is None or final < initial or elapsed <= 0:
        return None, None
    cpu_time_s = final - initial
    return cpu_time_s, cpu_time_s / elapsed


class _ResourceMonitor:
    def __init__(self, read_sample: Callable[[], _Sample], interval_s: float, history_s: float) -> None:
        self._read_sample = read_sample
        self._interval_s = interval_s
        self._history_s = history_s
        self._samples: deque[_Sample] = deque()
        self._lock = Lock()
        self._stop = Event()
        initial = self._read_sample()
        self._started_at = initial.ended_at
        self.rss_start_bytes = initial.rss_bytes
        self._rss_peak_bytes = self.rss_start_bytes
        self._peak_thread_count = initial.thread_count
        self._first_cpu_sample = initial if initial.cpu_time_total_s is not None else None
        self._last_cpu_sample = self._first_cpu_sample
        self._worker = Thread(target=self._run, name="ml-pipes-resource-monitor", daemon=True)
        try:
            self._worker.start()
        except RuntimeError:
            # Explicit checkpoints still work without a sampling thread.
            pass

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._stop.is_set():
                    return
                sample = self._read_and_update_usage()
                self._samples.append(sample)
                cutoff = sample.ended_at - self._history_s
                while self._samples and self._samples[0].ended_at < cutoff:
                    self._samples.popleft()
            self._stop.wait(self._interval_s)

    def _read_and_update_usage(self) -> _Sample:
        sample = self._read_sample()
        if not self._stop.is_set():
            self._rss_peak_bytes = _peak(self._rss_peak_bytes, sample.rss_bytes)
            self._peak_thread_count = _peak(self._peak_thread_count, sample.thread_count)
            if sample.cpu_time_total_s is not None:
                if self._first_cpu_sample is None:
                    self._first_cpu_sample = sample
                self._last_cpu_sample = sample
        return sample

    def read_checkpoint(self) -> tuple[int | None, _Usage]:
        with self._lock:
            current = self._read_and_update_usage()
            cpu_time, cores = _cpu_usage(self._first_cpu_sample, self._last_cpu_sample)
            return current.rss_bytes, _Usage(self._rss_peak_bytes, cpu_time, cores, self._peak_thread_count)

    def invocation_usage(self, start: float, end: float) -> _Usage:
        with self._lock:
            if start < max(self._started_at, perf_counter() - self._history_s):
                return _Usage()
            rss_peak = thread_peak = None
            first_cpu = last_cpu = None
            for sample in reversed(self._samples):
                if sample.ended_at < start:
                    break
                if sample.started_at > end:
                    continue
                rss_peak = _peak(rss_peak, sample.rss_bytes)
                thread_peak = _peak(thread_peak, sample.thread_count)
                if sample.cpu_time_total_s is not None:
                    first_cpu = sample
                    if last_cpu is None:
                        last_cpu = sample
            cpu_time, cores = _cpu_usage(first_cpu, last_cpu)
            return _Usage(rss_peak, cpu_time, cores, thread_peak)

    def stop(self) -> None:
        with self._lock:
            if not self._stop.is_set():
                self._read_and_update_usage()
                self._stop.set()
        if self._worker.is_alive():
            self._worker.join()


@dataclass(frozen=True)
class InvocationResourceReport:
    """A completed invocation and its sampled process resource usage."""

    trace: InvocationTrace
    rss_peak_bytes: int | None
    cpu_time_s: float | None = None
    average_cores: float | None = None
    peak_thread_count: int | None = None

    def __str__(self) -> str:
        return f"{self.trace}\n{self._format_metrics()}"

    def _format_metrics(self) -> str:
        peak = "unavailable" if self.rss_peak_bytes is None else f"{self.rss_peak_bytes / 1024**2:.2f} MiB"
        cpu = "unavailable" if self.cpu_time_s is None else f"{self.cpu_time_s:.3f} s"
        cores = "unavailable" if self.average_cores is None else f"{self.average_cores:.2f}"
        threads = "unavailable" if self.peak_thread_count is None else str(self.peak_thread_count)
        return (
            f"  Process memory · Sampled peak {peak}\n"
            f"  Process CPU · Time {cpu} · Average cores {cores}\n"
            f"  Process threads · Sampled peak {threads}"
        )


@dataclass(frozen=True)
class SessionResourceSummary:
    """Session resource readings at the time of a requested checkpoint."""

    rss_start_bytes: int | None
    rss_peak_bytes: int | None
    rss_current_bytes: int | None
    rss_after_gc_bytes: int | None = None
    cpu_time_s: float | None = None
    average_cores: float | None = None
    peak_thread_count: int | None = None


class ResourceCollector(SerialCollector):
    """Sample process RSS, CPU time, and thread count for received traces.

    Create a separate collector in each process. Use as a context manager or
    call stop() when finished sampling.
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

        def try_read(read: Callable[[], _T]) -> _T | None:
            try:
                return read()
            except (psutil.Error, OSError, NotImplementedError):
                return None

        def read_sample() -> _Sample:
            nonlocal process
            if process is None:
                process = try_read(psutil.Process)
            started_at = perf_counter()
            if process is None:
                return _Sample(started_at, started_at)
            with process.oneshot():
                memory = try_read(process.memory_info)
                cpu = try_read(process.cpu_times)
                thread_count = try_read(process.num_threads)
            return _Sample(
                started_at=started_at,
                ended_at=perf_counter(),
                rss_bytes=memory.rss if memory is not None else None,
                cpu_time_total_s=cpu.user + cpu.system if cpu is not None else None,
                thread_count=thread_count,
            )

        self.last_report: InvocationResourceReport | None = None
        self._print_invocation = print_invocation
        self._pid = getpid()
        self._monitor = _ResourceMonitor(read_sample, sample_interval_s, history_s)

    def _check_process(self) -> None:
        if getpid() != self._pid:
            raise RuntimeError(
                "ResourceCollector was created in another process. "
                "Create a new ResourceCollector in the worker process."
            )

    def on_trace(self, trace: InvocationTrace) -> None:
        self._check_process()
        super().on_trace(trace)

    def _collect(self, trace: InvocationTrace) -> None:
        start = trace.start_time
        usage = _Usage() if start is None else self._monitor.invocation_usage(start, start + trace.total_duration_s)
        report = InvocationResourceReport(
            trace=trace,
            rss_peak_bytes=usage.rss_peak_bytes,
            cpu_time_s=usage.cpu_time_s,
            average_cores=usage.average_cores,
            peak_thread_count=usage.peak_thread_count,
        )
        self.last_report = report
        if self._print_invocation:
            print(report._format_metrics())

    def summary(self, *, collect_gc: bool = False) -> SessionResourceSummary:
        """Read session resource usage and optionally measure RSS after GC.

        Once sampling stops, checkpoints still read current RSS while session
        CPU totals and peaks stay fixed at the final sample.
        """
        self._check_process()
        current, usage = self._monitor.read_checkpoint()
        after_gc = None
        if collect_gc:
            gc.collect()
            after_gc, usage = self._monitor.read_checkpoint()
        return SessionResourceSummary(
            rss_start_bytes=self._monitor.rss_start_bytes,
            rss_peak_bytes=usage.rss_peak_bytes,
            rss_current_bytes=current,
            rss_after_gc_bytes=after_gc,
            cpu_time_s=usage.cpu_time_s,
            average_cores=usage.average_cores,
            peak_thread_count=usage.peak_thread_count,
        )

    def stop(self) -> None:
        """Take a final session sample, then stop and join the sampling thread."""
        self._check_process()
        self._monitor.stop()

    def __enter__(self) -> ResourceCollector:
        self._check_process()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
