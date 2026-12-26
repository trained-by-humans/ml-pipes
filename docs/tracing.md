# Tracing

## What Traces Are

A trace is the recorded execution of one pipeline call.

It captures the operator-by-operator view of that call, including:

- which operators ran
- how long each step took
- where a failure happened
- how time was distributed across a region such as `Batch` or `Scatter`

## Quick Example

Attach `PrintCollector` to a pipeline to see the timings for a call.

```python
from ml_pipes.collectors import PrintCollector


pipeline.set_tracing(PrintCollector())
pipeline(value)
pipeline.set_tracing(None)
```

This excerpt shows a pipeline ending at YOLOv8 inference.

```text
  …
  2:Store                           0.01ms  ( 0.0%)
  …
  6:Infer                          39.87ms  (79.7%)
  total                            50.00ms
```

For a runnable detection pipeline with tracing, see
[run_yolo8_tracing.py](https://github.com/trained-by-humans/ml-pipes/blob/main/examples/run_yolo8_tracing.py).

## How Tracing Works

Tracing is opt-in. If no collector is attached, the pipeline runs without
producing traces.

When tracing is enabled:

1. each `pipeline(value)` call creates one `InvocationTrace`
2. each completed operator appends a `StepSpan`
3. region operators can attach a child trace for the enclosed execution
4. ordinary operator exceptions are recorded on their spans
5. the collector receives the trace when the call returns or raises

That means a collector always receives one whole-call trace, not partial step
events.

The read-only `pipeline.trace_collector` property returns the attached
collector. Use `set_tracing(...)` to change it.

`Pipeline.inspect()` captures step output snapshots and buffer measurements.
See [What Inspection Captures](inspection.md#what-inspection-captures).

> [!NOTE]
> The trace delivered to the collector is a frozen snapshot, so collectors can
> store it safely without later pipeline mutations changing the recorded data.
> If a collector raises, the pipeline call still completes; the tracing error
> is logged and that trace is dropped.

### Pending Spans

The pipeline uses `PendingSpan` to trace lazy execution. A lazy region creates
one for its outer boundary when it returns an iterator. The enclosed steps run
as a consumer requests items.

The region fills in the timing and any child trace when the iterator is
exhausted or closed, or when an enclosed step raises an exception. When the
pipeline call ends, tracing freezes the `PendingSpan` into a regular
`StepSpan`.

This call returns an iterator in `items` and leaves it unconsumed.

```python
from ml_pipes.collectors import PrintCollector
from ml_pipes.core import Pipeline
from ml_pipes.standard import LazyPerItem, Map, StreamItems

pipeline = Pipeline([
    LazyPerItem(),
    Map(lambda item: item * 2),
    StreamItems(),
])
pipeline.set_tracing(PrintCollector())
items = pipeline([1, 2, 3])
```

```text
  0:LazyPerItem                     0.00ms  ( 0.0%)
  total                             0.04ms
```

The frozen trace shows only the region's outer span. Iteration after the call
returns happens outside that trace.

Append `Take(2)` after `StreamItems()` to collect the first two items and close
the iterator before the pipeline returns.

```python
from ml_pipes.standard import Take

pipeline.extend([Take(2)])
print(pipeline([1, 2, 3]))
```

```text
  0:LazyPerItem                     0.04ms  (35.5%)  attributes={'seen': 2, 'emitted': 2, 'dropped': 0, 'closed_early': True}
    ↳ child trace:
      1:Map                             0.02ms  (83.8%)  attributes={'dropped': 0}
      total                             0.02ms
  3:Take                            0.10ms  (85.8%)
  total                             0.11ms
[2, 4]
```

The single `1:Map` row summarizes the two items the region processed.
`closed_early=True` shows that `Take(2)` closed the stream before exhaustion.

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

Use `ResourceCollector` to see how much memory and CPU the process uses while
your pipeline runs. It samples the process in the background and reports
usage for individual calls and for the monitoring session. Install `psutil`
with `python -m pip install psutil` before using it.

```python
from ml_pipes.collectors import ResourceCollector

with ResourceCollector(print_invocation=True) as collector:
    pipeline.set_tracing(collector)
    try:
        pipeline(value)
        report = collector.last_report
        summary = collector.summary()
    finally:
        pipeline.set_tracing(None)
```

`last_report` holds an `InvocationResourceReport` for the latest call.
`summary()` returns a `SessionResourceSummary` for the monitoring session.
Set `print_invocation=True` to print metrics as calls finish.

Create a separate `ResourceCollector` inside each worker process. Using an
inherited collector in a forked worker raises `RuntimeError`. During a traced
call, the pipeline logs the collector error and returns its result.

| Field | Where it appears | What it measures |
|---|---|---|
| `rss_peak_bytes` | Both | Highest sampled resident RAM (RSS), in bytes |
| `cpu_time_s` | Both | Process CPU time in seconds |
| `average_cores` | Both | Average number of CPU cores used by the process |
| `peak_thread_count` | Both | Highest sampled process thread count, including idle threads |
| `rss_start_bytes` | Session | RSS when monitoring began |
| `rss_current_bytes` | Session | RSS when `summary()` was called |
| `rss_after_gc_bytes` | Session, with `collect_gc=True` | RSS after garbage collection |

Call reports use samples that overlap the call, so concurrent calls can share
readings. Short calls can fall between samples and show `unavailable`. Use
`sample_interval_s` to change the sampling interval (10 ms by default) and
`history_s` to retain samples for longer calls (60 seconds by default).

To see what memory the process retains after a call, release any results you
no longer need and call `summary(collect_gc=True)`. Leaving the context manager
or calling `stop()` ends background sampling.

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
