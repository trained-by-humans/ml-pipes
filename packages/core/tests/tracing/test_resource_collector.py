from __future__ import annotations

import sys
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace

import pytest

from ml_pipes.collectors import CaptureCollector, ResourceCollector, ResourceSummary
from ml_pipes.collectors import resource_collector
from ml_pipes.core import Pipeline


def _mock_psutil(monkeypatch, read_rss):
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=read_rss()))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda: process, Error=OSError))


def _mock_thread_start_failure(monkeypatch):
    def fail_start():
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(
        resource_collector, "Thread", lambda **kwargs: SimpleNamespace(start=fail_start, is_alive=lambda: False),
    )


def test_monitor_matches_only_samples_inside_each_window(monkeypatch):
    now = 10.0
    monkeypatch.setattr(resource_collector, "perf_counter", lambda: now)
    monitor = resource_collector._RssMonitor(lambda: None, interval_s=0.01, history_s=10)
    monitor.stop()
    monitor._samples.extend([(11, 900), (12, 100), (13, 400), (14, 200), (15, 2000)])

    now = 17.0
    assert monitor.peak_rss(11.1, 14.5) == 400
    assert monitor.peak_rss(12.5, 13.5) == 400  # Overlapping calls can share a sample.
    assert monitor.peak_rss(14.1, 14.9) is None

    now = 24.0
    assert monitor.peak_rss(11.1, 14.5) is None  # History can no longer cover this call.


def test_collector_checks_psutil_at_instantiation(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)
    with pytest.raises(ImportError, match="pip install psutil"):
        ResourceCollector()


@pytest.mark.parametrize("print_invocation", [False, True])
def test_collector_reports_peak_and_stops_sampling(monkeypatch, capsys, print_invocation):
    active = Event()
    sampled = Event()
    first_read = True
    peak = 128 * 1024**2

    def read_rss():
        nonlocal first_read
        if not active.is_set():
            raise OSError("RSS temporarily unavailable")
        if not first_read:
            sampled.set()
        first_read = False
        return peak

    def work(value):
        active.set()
        assert sampled.wait(3)
        return value

    _mock_psutil(monkeypatch, read_rss)
    pipeline = Pipeline([work])
    with ResourceCollector(print_invocation=print_invocation) as collector:
        pipeline.set_tracing(collector)
        assert pipeline(7) == 7
        pipeline.set_tracing(None)

    assert collector.last_report is not None
    assert collector.last_report.rss_peak_bytes == peak
    assert collector.last_report.trace.spans[0].label == "0:work"
    output = capsys.readouterr().out
    expected = "Process memory · Sampled peak 128.00 MiB\n" if print_invocation else ""
    assert output == expected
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
    readings = iter([100, 150, 175, 120, 125, 200, 190])
    collected = []
    _mock_psutil(monkeypatch, lambda: next(readings))
    _mock_thread_start_failure(monkeypatch)
    monkeypatch.setattr(resource_collector, "gc", SimpleNamespace(collect=lambda: collected.append(True)))

    with ResourceCollector() as collector:
        assert collector.summary() == ResourceSummary(100, 150, 150)
        assert not collected
        assert collector.summary(collect_gc=True) == ResourceSummary(100, 175, 175, 120)
        assert len(collected) == 1
        assert collector.summary() == ResourceSummary(100, 175, 125)

    assert collector.summary(collect_gc=True) == ResourceSummary(100, 175, 200, 190)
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
        assert collector.summary() == ResourceSummary(100, 400, 100)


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
