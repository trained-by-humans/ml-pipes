# Tracing

## What Traces Are

A trace is the recorded execution of one pipeline call.

It captures the operator-by-operator view of that call, including:

- which operators ran
- how long each step took
- where a failure happened
- how time was distributed across a region such as `Batch` or `Scatter`

## Quick Example

```python
from ml_pipes.collectors import PrintCollector
from ml_pipes.core import Pipeline
from ml_pipes.onnx import Infer
from ml_pipes.vision import Decode, NMS, Normalize, Resize


pipeline = Pipeline([
    Decode(),
    Resize((640, 640)),
    Normalize(),
    Infer("model.onnx"),
    NMS(),
])
pipeline.set_tracing(PrintCollector())

pipeline("image.jpg")

pipeline.set_tracing(None)
```

Output:

```text
  0:Decode                       2.10ms  (  4.3%)
  1:Resize                       0.28ms  (  0.6%)
  2:Normalize                    2.22ms  (  4.6%)
  3:Infer                       43.90ms  ( 90.0%)
  4:NMS                          0.21ms  (  0.4%)
  total                         48.73ms
```

## How Tracing Works

Tracing is opt-in. If no collector is attached, the pipeline runs without
producing traces.

When tracing is enabled:

1. each `pipeline(value)` call creates one `InvocationTrace`
2. each operator appends a `StepSpan`
3. region operators can attach a child trace for the enclosed execution
4. if an operator raises, the error span is still recorded
5. the completed trace is delivered to the collector

That means a collector always receives one whole-call trace, not partial step
events.

You enable or reconfigure tracing on an existing pipeline with
`set_tracing(...)`.

```python
from ml_pipes.collectors import PrintCollector


pipeline.set_tracing(PrintCollector())
```

The currently attached collector is exposed as `pipeline.trace_collector`.
That property is read-only; attach or remove collectors through
`set_tracing(...)`.

Tracing stays focused on runtime step timing, failures, and region structure.
If you need per-step outputs and richer debug snapshots, use
[`Pipeline.inspect()` and the inspection guide](inspection.md) instead.

> [!NOTE]
> The trace delivered to the collector is a frozen snapshot, so collectors can
> store it safely without later pipeline mutations changing the recorded data.
> If a collector raises, the pipeline call still completes; the tracing error
> is logged and that trace is dropped.

## When Traces Are Useful

Tracing is useful when you want to:

- understand an individual call, such as seeing which operator dominates one
  slow call or confirming where a failure happened
- monitor a running system through collectors, such as watching live latency or
  throughput summaries or exporting execution data
- support performance tuning by seeing how time is distributed within calls

> [!TIP]
> Use [`Benchmark`](benchmarking.md) when you want to measure repeated-run
> behavior or compare configuration changes.

## Built-in Collectors

Use the table below to choose a collector based on how traces are delivered and
what each collector exposes.

| Collector | Delivery | Best for | Provides |
|---|---|---|---|
| `PrintCollector` | sync | local debugging | `stdout`, `last_trace`, `print_trace()` |
| `CaptureCollector` | sync | one-shot programmatic inspection | `last_trace` |
| `AggregateCollector` | async | rolling summaries | `avg_trace`, `total_calls`, `avg_pipeline_latency_ms`, `print_summary()`, `reset()` |
| `ThroughputCollector` | async | live service monitoring | `fps`, `window_fps`, live status line, `print_summary()`, optional resource stats |
| `ResourceCollector` | sync | session and per-call process resources | `last_report`, `summary()`, optional live metrics |
| `OtelCollector` | async | external observability | exported spans |

### Process resources

Install `psutil` with `python -m pip install psutil` to use
`ResourceCollector`. The collector checks for the dependency when it is
constructed and starts sampling the current process in the background.

```python
from ml_pipes.collectors import ResourceCollector

with ResourceCollector(print_invocation=True) as collector:
    pipeline.set_tracing(collector)
    try:
        result = pipeline(value)
        report = collector.last_report
        summary = collector.summary()
        del result
        after_gc = collector.summary(collect_gc=True)
    finally:
        pipeline.set_tracing(None)
```

The latest report gives `rss_peak_bytes`, `cpu_time_s`, `average_cores`, and
`peak_thread_count` for the invocation's sampled window. RSS is the process's
resident RAM. CPU time is the change in the process's combined user and system
CPU time between its first and last usable samples. Average cores divides
that change by the elapsed time between those samples. Peak thread count
includes idle threads and the sampling thread. Overlapping invocations can
observe the same process activity. Pass `print_invocation=True` to print these
metrics as each trace arrives.

Call `summary()` at any point for the session's start RSS, peak RSS, and
current RSS in bytes, along with session CPU time, average cores, and peak
thread count. Session monitoring starts when the collector is constructed and
includes periodic samples and explicit checkpoints. With `collect_gc=True`,
the summary also reports `rss_after_gc_bytes` so you can compare RSS before
and after garbage collection. Drop any results you are done using before
taking that checkpoint. Checkpoints leave monitoring active, and collecting
garbage affects the whole process.

The defaults are a 10 ms sampling interval and 60 seconds of history. Use
`sample_interval_s` or `history_s` to adjust them. A short call can fall
between samples. CPU time and average cores require two usable readings.
Each peak requires at least one reading for its metric. All invocation
metrics are unavailable if the call starts before the retained history.
Increase `history_s` to cover longer calls. Session statistics survive
individual sample expiry.

Share one collector across pipelines in the same process to use the same
samples. Exit the context manager or call `stop()` when sampling is finished.
Subsequent summaries can still read current or post-GC RSS while the recorded
session CPU and peaks stay fixed.

### Pipeline memory snapshots

Take snapshots between calls to see how much known storage the pipeline keeps
after setup, warmup, and execution.

```python
initialized = pipeline.memory_snapshot()
pipeline(warmup_input)
warmed_up = pipeline.memory_snapshot()
for value in inputs:
    pipeline(value)
finished = pipeline.memory_snapshot()

retained_growth_bytes = finished.known_bytes - warmed_up.known_bytes
```

`known_bytes` estimates Python-visible storage reachable from the operator
graph, including embedded pipelines. It counts shared objects and NumPy
backing arrays once. `numpy_storage_bytes` is the NumPy-owned portion of that
total. The snapshot follows captured function state and the backing buffers of
NumPy views. Module globals, attached collectors, and native allocations
hidden behind bindings such as ONNX Runtime session pools fall outside the
estimate. Use process RSS for the broader process footprint.

## Creating Custom Collectors

All collectors receive an `InvocationTrace`.

- `trace.total_duration_s` is the whole-call duration
- `trace.start_time` is the invocation start on the `time.perf_counter()` clock
- `trace.spans` is the ordered list of `StepSpan`
- a region span may contain `span.child_trace`
- the trace is already frozen before delivery

### Choose A Base

- `TraceCollector` is the lowest-level interface. Implement `on_trace(trace)`
  directly when you want full control.
- `SerialCollector` is the best default for in-memory state. It serializes
  access with a lock and calls your `_collect(trace)` method.
- `ConcurrentCollector` moves trace processing onto a background thread. Use it
  when collection may block, write files, send telemetry, or do heavier work.
  Call `flush()` before reading results and `stop()` when done, or use it as a
  context manager.

### Useful Starting Points

- `CaptureCollector` is a good base when you want `last_trace`.
- `AggregateCollector` is a good base when you want rolling averages or
  summaries.

### Minimal Example

```python
from ml_pipes.collectors import SerialCollector
from ml_pipes.tracing import InvocationTrace


class SlowTraceCollector(SerialCollector):
    def __init__(self, threshold_ms: float = 50.0) -> None:
        super().__init__()
        self.threshold_s = threshold_ms / 1000.0
        self.slow_traces: list[InvocationTrace] = []

    def _collect(self, trace: InvocationTrace) -> None:
        if trace.total_duration_s >= self.threshold_s:
            self.slow_traces.append(trace)
```

If the collector is going to do file I/O, telemetry export, or any other work
you do not want on the call path, switch the base to `ConcurrentCollector`
instead.
