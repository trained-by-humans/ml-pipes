from __future__ import annotations

import sys
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import pytest

from ml_pipes.collectors import CaptureCollector, ResourceCollector
from ml_pipes.collectors import resource_collector
from ml_pipes.core import Pipeline


def _mock_psutil(monkeypatch, read_rss):
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=read_rss()))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda: process, Error=OSError))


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


def test_collector_reports_peak_and_stops_sampling(monkeypatch, capsys):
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
    with ResourceCollector() as collector:
        pipeline.set_tracing(collector)
        assert pipeline(7) == 7
        pipeline.set_tracing(None)

    assert collector.last_report is not None
    assert collector.last_report.rss_peak_bytes == peak
    assert collector.last_report.trace.spans[0].label == "0:work"
    assert "Process memory · Sampled peak 128.00 MiB" in capsys.readouterr().out
    assert not collector._monitor._worker.is_alive()


def test_collector_reports_unavailable_if_sampling_thread_cannot_start(monkeypatch, capsys):
    def fail_start():
        raise RuntimeError("can't start new thread")

    _mock_psutil(monkeypatch, lambda: 1024)
    monkeypatch.setattr(
        resource_collector, "Thread", lambda **kwargs: SimpleNamespace(start=fail_start, is_alive=lambda: False),
    )
    pipeline = Pipeline([])
    with ResourceCollector() as collector:
        pipeline.set_tracing(collector)
        assert pipeline(7) == 7

    assert collector.last_report is not None
    assert collector.last_report.rss_peak_bytes is None
    assert "Sampled peak unavailable" in capsys.readouterr().out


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
