from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace

import pytest

from ml_pipes.collectors import CaptureCollector, InvocationResourceReport, ResourceCollector, SessionResourceSummary
from ml_pipes.collectors import resource_collector
from ml_pipes.core import Pipeline
from ml_pipes.tracing import InvocationTrace


def _mock_psutil(monkeypatch, read_rss, *, read_cpu_times=None, read_threads=None):
    def unavailable():
        raise OSError("reading unavailable")

    process = SimpleNamespace(
        oneshot=nullcontext,
        memory_info=lambda: SimpleNamespace(rss=read_rss()),
        cpu_times=read_cpu_times or unavailable,
        num_threads=read_threads or unavailable,
    )
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda: process, Error=OSError))


def _mock_thread_start_failure(monkeypatch):
    def fail_start():
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(
        resource_collector, "Thread", lambda **kwargs: SimpleNamespace(start=fail_start, is_alive=lambda: False),
    )


def test_monitor_matches_point_samples_inside_each_window(monkeypatch):
    now = 10.0
    monkeypatch.setattr(resource_collector, "perf_counter", lambda: now)
    sample = resource_collector._Sample
    usage = resource_collector._Usage
    monitor = resource_collector._ResourceMonitor(lambda: sample(now, now), interval_s=0.01, history_s=10)
    monitor.stop()
    monitor._samples.extend([
        sample(11, 11, 900, 1.0, 9),
        sample(12, 12, 100, 2.0, 4),
        sample(13, 13, 400, None, 8),
        sample(14, 14, 200, 5.0, 6),
        sample(15, 15, 2000, 8.0, 20),
    ])

    now = 17.0
    assert monitor.invocation_usage(11.1, 14.5) == usage(400, 3.0, 1.5, 8)
    assert monitor.invocation_usage(12.5, 14.5) == usage(400, None, None, 8)
    assert monitor.invocation_usage(14.1, 14.9) == usage()

    now = 24.0
    assert monitor.invocation_usage(11.1, 14.5) == usage()  # History has expired.


def test_collector_includes_scans_that_overlap_either_invocation_boundary(monkeypatch):
    now = 7.0
    rss = iter([100, 9000, 900, 120, 1900, 9900, 100])

    def read_threads():
        nonlocal now
        now += 1.0
        return 1

    _mock_psutil(monkeypatch, lambda: next(rss), read_threads=read_threads)
    _mock_thread_start_failure(monkeypatch)
    monkeypatch.setattr(resource_collector, "perf_counter", lambda: now)

    with ResourceCollector() as collector:
        monitor = collector._monitor
        for started_at in (8.0, 9.5, 12.0, 19.5, 20.5):
            now = started_at
            monitor._samples.append(monitor._read_sample())

        collector.on_trace(InvocationTrace(start_time=10.0, total_duration_s=10.0))
        assert collector.last_report.rss_peak_bytes == 1900
        assert monitor.invocation_usage(10.0, 11.0).rss_peak_bytes == 900


def test_collector_checks_psutil_at_instantiation(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)
    with pytest.raises(ImportError, match="pip install psutil"):
        ResourceCollector()


def test_inherited_collector_is_rejected_before_taking_locks(monkeypatch, caplog):
    class InheritedLock:
        def __enter__(self):
            pytest.fail("cross-process use tried to acquire an inherited lock")

        def __exit__(self, *_):
            pass

    _mock_psutil(monkeypatch, lambda: 1024)
    _mock_thread_start_failure(monkeypatch)
    pid = os.getpid()
    pipeline = Pipeline([lambda value: value + 1])

    with ResourceCollector() as collector:
        pipeline.set_tracing(collector)
        with monkeypatch.context() as child:
            child.setattr(resource_collector, "getpid", lambda: pid + 1)
            child.setattr(collector, "_lock", InheritedLock())
            child.setattr(collector._monitor, "_lock", InheritedLock())

            for action in (collector.summary, collector.stop, collector.__enter__):
                with pytest.raises(RuntimeError, match="Create a new ResourceCollector in the worker process"):
                    action()

            assert pipeline(7) == 8
            assert "Create a new ResourceCollector in the worker process" in caplog.text

        assert collector.summary().rss_current_bytes == 1024


@pytest.mark.parametrize("print_invocation", [False, True])
def test_collector_reports_peak_and_stops_sampling(monkeypatch, capsys, print_invocation):
    active = Event()
    sampled = Event()
    reads_in_call = 0
    peak = 128 * 1024**2

    def read_rss():
        nonlocal reads_in_call
        if not active.is_set():
            raise OSError("RSS temporarily unavailable")
        reads_in_call += 1
        if reads_in_call >= 3:
            sampled.set()
        return peak

    def work(value):
        active.set()
        assert sampled.wait(3)
        return value

    _mock_psutil(
        monkeypatch,
        read_rss,
        read_cpu_times=lambda: SimpleNamespace(user=reads_in_call / 100, system=0.002),
        read_threads=lambda: 8,
    )
    pipeline = Pipeline([work])
    with ResourceCollector(print_invocation=print_invocation) as collector:
        pipeline.set_tracing(collector)
        assert pipeline(7) == 7
        pipeline.set_tracing(None)

    assert isinstance(collector.last_report, InvocationResourceReport)
    assert collector.last_report.rss_peak_bytes == peak
    assert collector.last_report.cpu_time_s is not None and collector.last_report.cpu_time_s > 0
    assert collector.last_report.average_cores is not None and collector.last_report.average_cores > 0
    assert collector.last_report.peak_thread_count == 8
    assert collector.last_report.trace.spans[0].label == "0:work"
    output = capsys.readouterr().out
    if print_invocation:
        assert "Process memory · Sampled peak 128.00 MiB" in output
        assert "Process CPU · Time" in output and "Average cores" in output
        assert "Process threads · Sampled peak 8" in output
    else:
        assert not output
    assert not collector._monitor._worker.is_alive()


def test_collector_reports_unavailable_if_sampling_thread_cannot_start(monkeypatch, capsys):
    _mock_psutil(monkeypatch, lambda: 1024)
    _mock_thread_start_failure(monkeypatch)
    pipeline = Pipeline([])
    with ResourceCollector(print_invocation=True) as collector:
        pipeline.set_tracing(collector)
        assert pipeline(7) == 7

    assert collector.last_report is not None
    assert collector.last_report.rss_peak_bytes is None
    assert "Sampled peak unavailable" in capsys.readouterr().out


def test_session_summary_with_optional_gc_checkpoints(monkeypatch):
    readings = iter([100, 150, 175, 120, 125, 130, 200, 190])
    cpu_readings = iter([0, 0.5, 1, 1.5, 2, 3, 4, 5])
    thread_readings = iter([2, 4, 6, 3, 5, 5, 9, 10])
    times = iter(time for time in range(10, 18) for _ in range(2))
    collected = []
    _mock_psutil(
        monkeypatch,
        lambda: next(readings),
        read_cpu_times=lambda: SimpleNamespace(user=next(cpu_readings), system=1),
        read_threads=lambda: next(thread_readings),
    )
    _mock_thread_start_failure(monkeypatch)
    monkeypatch.setattr(resource_collector, "perf_counter", lambda: next(times))
    monkeypatch.setattr(resource_collector, "gc", SimpleNamespace(collect=lambda: collected.append(True)))

    with ResourceCollector() as collector:
        assert collector.summary() == SessionResourceSummary(
            100, 150, 150, cpu_time_s=0.5, average_cores=0.5, peak_thread_count=4,
        )
        assert not collected
        assert collector.summary(collect_gc=True) == SessionResourceSummary(
            100, 175, 175, 120, cpu_time_s=1.5, average_cores=0.5, peak_thread_count=6,
        )
        assert len(collected) == 1
        assert collector.summary() == SessionResourceSummary(
            100, 175, 125, cpu_time_s=2.0, average_cores=0.5, peak_thread_count=6,
        )

    collector.stop()  # Repeated stops keep the session totals frozen at context exit.
    assert collector.summary(collect_gc=True) == SessionResourceSummary(
        100, 175, 200, 190, cpu_time_s=3.0, average_cores=0.6, peak_thread_count=6,
    )
    assert len(collected) == 2


def test_session_retains_peak_when_an_invocation_outlasts_sample_history(monkeypatch):
    active = Event()
    after_peak = Event()
    peak_sampled = False

    def read_rss():
        nonlocal peak_sampled
        if active.is_set():
            if not peak_sampled:
                peak_sampled = True
                return 400
            after_peak.set()
        return 100

    def work(value):
        active.set()
        assert after_peak.wait(3)
        sleep(0.08)
        return value

    _mock_psutil(monkeypatch, read_rss)
    pipeline = Pipeline([work])
    with ResourceCollector(sample_interval_s=0.01, history_s=0.04) as collector:
        pipeline.set_tracing(collector)
        assert pipeline(7) == 7
        pipeline.set_tracing(None)
        assert collector.last_report is not None
        assert collector.last_report.rss_peak_bytes is None
        assert collector.summary() == SessionResourceSummary(100, 400, 100)


@pytest.mark.parametrize("fails", [False, True])
def test_invocation_trace_has_start_time_on_empty_or_failed_calls(fails):
    def fail(value):
        raise ValueError("failed")

    pipeline = Pipeline([fail] if fails else [])
    collector = CaptureCollector()
    pipeline.set_tracing(collector)
    before = perf_counter()
    if fails:
        with pytest.raises(ValueError, match="failed"):
            pipeline(7)
    else:
        assert pipeline(7) == 7
    after = perf_counter()

    trace = collector.last_trace
    assert trace is not None and trace.start_time is not None
    assert before <= trace.start_time <= trace.start_time + trace.total_duration_s <= after
