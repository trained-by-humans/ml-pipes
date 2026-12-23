from __future__ import annotations

import builtins
import ctypes
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from mmap import mmap
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from ml_pipes import memory
from ml_pipes.collectors import CaptureCollector, PrintCollector
from ml_pipes.control import SHORT_CIRCUIT
from ml_pipes.core import Pipeline, RegionOpener
from ml_pipes.standard import (
    Batch,
    CollectItems,
    Gather,
    LazyPerItem,
    PerItem,
    Scatter,
    Store,
    StreamItems,
    UnBatch,
)
from ml_pipes.standard import batch as batch_module
from ml_pipes.tracing import (
    InvocationTrace,
    MemoryFootprint,
    PendingSpan,
    StepSpan,
    TraceCollector,
    TracingConfig,
    freeze_trace,
    merge_traces,
)


def _attach_memory_collector(pipeline: Pipeline, collector: TraceCollector) -> None:
    pipeline._tracing_config = TracingConfig(capture_memory=True)
    pipeline.set_tracing(collector)


def test_handoff_counts_distinct_buffers_and_deduplicates_context_aliases():
    def decode(data):
        return np.empty(16, dtype=np.uint8)

    def prepare(image):
        return bytearray(24)

    def finish(value):
        return b"ok"

    pipeline = Pipeline([decode, Store("image"), prepare, finish, Store("image")])
    collector = CaptureCollector()
    _attach_memory_collector(pipeline, collector)

    assert pipeline(b"start") == b"ok"

    trace = collector.last_trace
    assert trace.input_bytes == 5
    assert trace.output_bytes == 2
    assert [span.memory_footprint for span in trace.spans] == [
        MemoryFootprint(16, 0, 21),
        MemoryFootprint(16, 16, 16),
        MemoryFootprint(24, 16, 40),
        MemoryFootprint(2, 16, 42),
        MemoryFootprint(2, 2, 18),  # The overwritten context buffer is live at this handoff.
    ]
    assert trace.peak_invocation_memory == (42, "3:finish")

    earlier_spans = replace(trace, spans=trace.spans[:3])
    assert earlier_spans.output_bytes == 2
    assert earlier_spans.peak_invocation_memory == (40, "2:prepare")


def test_handoff_counts_buffers_reachable_from_context_keys_and_attributes():
    class ContextValues(dict):
        pass

    class ContextKey(str):
        pass

    image = bytearray(2)
    key = ContextKey("image")
    key.metadata = bytes(4)
    context = ContextValues({key: image})
    context.scratch = bytearray(8)

    assert memory._measure_handoff(image, image, context, context) == MemoryFootprint(2, 14, 14)
    assert memory._measure_handoff(image, image, context, dict(context)) == MemoryFootprint(2, 6, 14)


def test_mapped_bytes_are_counted_once_across_buffer_and_array_views(tmp_path):
    path = tmp_path / "mapped.bin"
    path.write_bytes(bytes(4096))

    with path.open("r+b") as file, mmap(file.fileno(), 0) as buffer:
        data = np.ndarray((4096,), dtype=np.uint8, buffer=buffer)
        assert memory._buffer_bytes(buffer) == 4096
        assert memory._buffer_bytes(data) == 4096
        assert memory._buffer_bytes((data, data[:16], buffer)) == 4096
        del data

    mapped = np.memmap(path, dtype=np.uint8, mode="r")
    assert memory._buffer_bytes((mapped, mapped[:16])) == 4096


@pytest.mark.skipif(not hasattr(bytes, "__buffer__"), reason="Python buffer hooks require Python 3.12")
def test_inspection_leaves_stateful_buffer_exports_for_the_operator():
    class OneShot:
        def __init__(self):
            self.data = bytearray(b"abc")
            self.exports = 0

        def __buffer__(self, flags):
            self.exports += 1
            if self.exports > 1:
                raise BufferError("buffer already exported")
            return memoryview(self.data)

    def consume_buffer(value):
        with memoryview(value) as view:
            return view.tobytes()

    value = OneShot()
    result = Pipeline([consume_buffer]).inspect(value, capture_input=False)

    assert result.spans[0].output_value == b"abc"
    assert result.spans[0].memory_footprint == MemoryFootprint(3, 0, 6)
    assert value.exports == 1


def test_object_array_handoff_counts_referenced_buffers_once():
    payload = np.empty(4096, dtype=np.uint8)
    objects = np.empty(2, dtype=object)
    objects[0] = objects[1] = payload

    result = Pipeline([lambda value: value]).inspect(objects, capture_input=False)

    size = objects.nbytes + payload.nbytes
    assert result.spans[0].memory_footprint == MemoryFootprint(size, 0, size)


def test_handoff_deduplicates_buffers_shared_by_dtype_metadata_and_context():
    lookup = np.empty(4096, dtype=np.uint8)

    def build_array(value):
        dtype = np.dtype(np.uint8, metadata={"lookup": value})
        return np.empty(4, dtype=dtype)

    result = Pipeline([Store("lookup"), build_array]).inspect(lookup, capture_input=False)

    assert result.spans[-1].memory_footprint == MemoryFootprint(4100, 4096, 4100)


def test_structured_array_handoff_counts_nested_object_fields_once():
    payload = np.empty(4096, dtype=np.uint8)
    records = np.zeros(1, dtype=[("record", [("images", object, (2,)), ("count", "i4")])])
    images = records["record"]["images"]
    images[0, 0] = images[0, 1] = payload

    result = Pipeline([lambda value: value]).inspect(records, capture_input=False)

    size = records.nbytes + payload.nbytes
    assert result.spans[0].memory_footprint == MemoryFootprint(size, 0, size)


def test_record_scalar_handoff_counts_the_backing_array_and_its_object_fields():
    records = np.empty(2, dtype=[("image", object)])
    image = np.empty(4096, dtype=np.uint8)
    records["image"][0] = image

    result = Pipeline([lambda value: value[0]]).inspect(records, capture_input=False)

    size = records.nbytes + image.nbytes
    assert result.spans[0].memory_footprint == MemoryFootprint(size, 0, size)


def test_released_memoryview_does_not_count_a_siblings_buffer():
    view = memoryview(bytearray(64))
    with view[:] as sibling:
        view.release()
        assert memory._buffer_bytes(view) == 0
        assert memory._buffer_bytes(sibling) == 64


def test_ownerless_memoryview_counts_live_storage_and_numpy_aliases():
    storage = bytearray(64)
    address = ctypes.addressof((ctypes.c_char * len(storage)).from_buffer(storage))
    make_view = ctypes.pythonapi["PyMemoryView_FromMemory"]
    make_view.argtypes = (ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int)
    make_view.restype = ctypes.py_object
    view = make_view(address, len(storage), 0x100)  # PyBUF_READ
    assert view.obj is None

    array = np.frombuffer(view, dtype=np.uint8)
    result = Pipeline([lambda value: (array, view)]).inspect(view, capture_input=False)

    assert result.spans[0].memory_footprint == MemoryFootprint(64, 0, 64)
    assert memory._buffer_bytes(view[::2]) == 63
    assert memory._buffer_bytes((array, view, storage)) == 64


def test_masked_array_handoff_counts_both_data_and_mask_once():
    mask = np.zeros(32, dtype=bool)

    def attach_mask(value):
        return np.ma.MaskedArray(value, mask=mask, copy=False)

    data = np.empty(32, dtype=np.uint8)
    result = Pipeline([attach_mask]).inspect(data, capture_input=False)

    assert result.spans[0].memory_footprint == MemoryFootprint(64, 0, 64)
    assert memory._buffer_bytes((attach_mask(data), data, mask)) == 64


def test_numpy_and_memoryview_aliases_count_their_python_buffer_once():
    def views(buffer):
        return (np.frombuffer(buffer, dtype=np.uint8)[1::2], memoryview(buffer)[4:])

    pipeline = Pipeline([views, Store("array", source=0), Store("view", source=1)])
    collector = CaptureCollector()
    _attach_memory_collector(pipeline, collector)

    pipeline(bytearray(32))

    trace = collector.last_trace
    assert trace.input_bytes == trace.output_bytes == 32
    assert trace.spans[-1].memory_footprint == MemoryFootprint(32, 32, 32)


def test_numpy_stride_views_count_python_buffer_subclass_once():
    class Buffer(bytearray):
        pass

    buffer = Buffer(32)
    array = np.frombuffer(buffer, dtype=np.uint8)
    view = np.lib.stride_tricks.as_strided(array, shape=array.shape, strides=array.strides)

    assert memory._buffer_bytes((buffer, array, view)) == len(buffer)


@pytest.mark.parametrize("buffer", [np.empty(32, dtype=np.uint8), bytearray(32)], ids=["numpy", "python"])
def test_overlapping_native_numpy_views_are_counted_once(buffer):
    def export_views(buffer):
        array = np.frombuffer(buffer, dtype=np.uint8)
        first = np.from_dlpack(array[4:])
        return (first, first[::2], np.from_dlpack(array[8:]))

    pipeline = Pipeline([export_views])
    collector = CaptureCollector()
    _attach_memory_collector(pipeline, collector)

    pipeline(buffer)

    trace = collector.last_trace
    assert trace.input_bytes == 32
    assert trace.output_bytes == 28
    assert trace.spans[0].memory_footprint == MemoryFootprint(28, 0, 32)


@pytest.mark.parametrize("stride", [2, -2])
def test_strided_native_numpy_output_counts_its_visible_storage(stride):
    def export_view(value):
        return np.from_dlpack(value[::stride])

    result = Pipeline([export_view]).inspect(np.empty(32, dtype=np.uint8), capture_input=False)

    assert result.spans[0].memory_footprint == MemoryFootprint(31, 0, 32)


def test_numpy_output_counts_storage_when_its_owner_only_exposes_an_array_interface():
    class ArrayOwner:
        pass

    storage = np.empty(4096, dtype=np.uint8)

    def expose_array(value):
        owner = ArrayOwner()
        owner.__array_interface__ = value[16:].__array_interface__
        return np.asarray(owner)

    result = Pipeline([expose_array]).inspect(storage, capture_input=False)

    assert result.spans[0].memory_footprint == MemoryFootprint(4080, 0, 4096)


def test_native_numpy_view_shares_storage_with_python_buffer_subclass(monkeypatch):
    class Buffer(bytearray):
        pass

    buffer = Buffer(64)
    view = np.from_dlpack(np.frombuffer(buffer, dtype=np.uint8)[8:])

    def unexpected_hook(*args):
        pytest.fail("sizing called a Python buffer hook")

    with monkeypatch.context() as patch:
        patch.setattr(Buffer, "__buffer__", unexpected_hook, raising=False)
        patch.setattr(Buffer, "__release_buffer__", unexpected_hook, raising=False)
        assert memory._buffer_bytes((buffer, view)) == len(buffer)


def test_in_place_mutations_preserve_the_initial_reading_and_use_live_storage():
    def extend(value):
        value.append(np.empty(16, dtype=np.uint8))
        return value

    def discard(value):
        value.clear()
        return b"done"

    buffer = np.empty(8, dtype=np.uint8)
    original = weakref.ref(buffer)
    payload = [buffer]
    pipeline = Pipeline([extend, discard])
    collector = CaptureCollector()
    _attach_memory_collector(pipeline, collector)

    assert pipeline(payload) == b"done"
    del buffer

    trace = collector.last_trace
    assert original() is None
    assert trace.input_bytes == 8
    assert trace.output_bytes == 4
    assert [span.memory_footprint for span in trace.spans] == [
        MemoryFootprint(24, 0, 24),
        MemoryFootprint(4, 0, 4),
    ]
    assert all(span.output_value is None for span in trace.spans)


@pytest.mark.parametrize("steps", [[], [Store("a"), Store("b")]], ids=["empty", "with-steps"])
def test_initial_size_is_measured_once_and_final_size_is_reused(monkeypatch, steps):
    measure = memory._buffer_bytes
    readings = []

    def record_size(value):
        size = measure(value)
        readings.append(size)
        return size

    monkeypatch.setattr(memory, "_buffer_bytes", record_size)
    pipeline = Pipeline(steps)
    collector = CaptureCollector()
    _attach_memory_collector(pipeline, collector)
    payload = bytearray(8)

    assert pipeline(payload) is payload

    trace = collector.last_trace
    assert readings == [8]
    assert trace.input_bytes == 8
    assert trace.output_bytes == (8 if steps else None)
    assert trace.peak_invocation_memory == ((8, "0:Store") if steps else None)


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_failed_invocation_keeps_readings_and_prints_unavailable_output(capsys, error_type):
    failure = error_type("failed")

    def allocate(value):
        return bytearray(2 * 1024**2)

    def fail(value):
        raise failure

    pipeline = Pipeline([allocate, fail])
    collector = PrintCollector()
    _attach_memory_collector(pipeline, collector)

    with pytest.raises(error_type) as raised:
        pipeline(bytes(1024**2))

    assert raised.value is failure
    trace = collector.last_trace
    assert trace.input_bytes == 1024**2
    assert trace.output_bytes is None
    assert trace.spans[0].label == "0:allocate"
    assert trace.spans[0].memory_footprint == MemoryFootprint(2 * 1024**2, 0, 3 * 1024**2)
    output = capsys.readouterr().out
    assert "Input 1.00 MiB · Output 2.00 MiB · Context 0.00 MiB · Total 3.00 MiB" in output
    assert "Input 1.00 MiB · Output unavailable · Peak 3.00 MiB at 0:allocate" in output


def test_region_setup_failure_keeps_prior_memory_readings():
    failure = ValueError("region setup failed")

    class FailingRegion(RegionOpener):
        closing_type = CollectItems

        def run_region(self, current, label, execute_region, trace, cfg):
            raise failure

    pipeline = Pipeline([Store("input"), FailingRegion(), CollectItems()])
    collector = CaptureCollector()
    _attach_memory_collector(pipeline, collector)

    with pytest.raises(ValueError) as raised:
        pipeline(b"input")

    assert raised.value is failure
    trace = collector.last_trace
    assert trace.input_bytes == 5
    assert trace.spans[0].memory_footprint == MemoryFootprint(5, 5, 5)
    assert trace.peak_invocation_memory == (5, "0:Store")
    assert trace.output_bytes is None


def test_region_can_supply_its_outer_footprint():
    footprint = MemoryFootprint(8, 0, 8)

    class MeasuredRegion(RegionOpener):
        closing_type = CollectItems

        def run_region(self, current, label, execute_region, trace, cfg):
            trace.spans.append(StepSpan(label, 0.0, 0.0, memory_footprint=footprint))
            return bytes(8)

    pipeline = Pipeline([MeasuredRegion(), CollectItems()])
    collector = CaptureCollector()
    _attach_memory_collector(pipeline, collector)

    assert pipeline(bytes(4)) == bytes(8)
    trace = collector.last_trace
    assert trace.spans[0].memory_footprint == footprint
    assert trace.output_bytes == 8


@pytest.mark.parametrize("closed", [False, True])
def test_final_output_uses_its_region_handoff_with_a_pending_span(closed):
    class PendingRegion(RegionOpener):
        closing_type = CollectItems

        def run_region(self, current, label, execute_region, trace, cfg):
            span = PendingSpan(label, 0.0, 0.0)
            trace.spans.append(span)
            if closed:
                span.close()
            return bytes(8)

    pipeline = Pipeline([lambda value: bytes(4), PendingRegion(), CollectItems()])
    collector = CaptureCollector()
    pipeline._tracing_config = TracingConfig(capture_memory=True, _capture_outputs=True)
    pipeline.set_tracing(collector)

    assert pipeline(bytes(2)) == bytes(8)

    trace = collector.last_trace
    assert trace.spans[0].memory_footprint == MemoryFootprint(4, 0, 6)
    assert trace.spans[1].memory_footprint == (None if closed else MemoryFootprint(8, 0, 12))
    assert trace.spans[2].output_value == bytes(8)
    assert trace.output_bytes == (None if closed else 8)


def test_inspection_preserves_snapshots_when_memory_measurements_fail(monkeypatch):
    value = b"input"
    blocked = b"unmeasurable"
    get_references = memory._stored_references

    def get_references_or_fail(item):
        if item is value or item is blocked:
            raise PermissionError("storage introspection denied")
        return get_references(item)

    monkeypatch.setattr(memory, "_stored_references", get_references_or_fail)
    pipeline = Pipeline([lambda value: bytes(4), lambda value: blocked, lambda value: bytes(8), lambda value: bytes(16)])

    result = pipeline.inspect(value, capture_input=False)

    assert [span.output_value for span in result.spans] == [bytes(4), blocked, bytes(8), bytes(16)]
    assert [span.memory_footprint for span in result.spans] == [None, None, None, MemoryFootprint(16, 0, 24)]


def test_inspection_preserves_snapshots_when_the_memory_backend_cannot_load(monkeypatch):
    import_module = builtins.__import__

    def import_with_unavailable_memory(name, *args, **kwargs):
        if name == "ml_pipes.memory":
            raise PermissionError("memory backend unavailable")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_unavailable_memory)
    pipeline = Pipeline([PerItem(), len, CollectItems(), lambda values: sum(values)])

    result = pipeline.inspect([b"aa", b"bbb"])

    assert [span.output_value for span in result.spans] == [[b"aa", b"bbb"], [2, 3], [2, 3], 5]
    assert all(span.memory_footprint is None for span in result.spans)


def test_printed_step_input_is_unavailable_after_an_unmeasured_handoff(monkeypatch, capsys):
    blocked = bytes(8)
    measure = memory._measure_handoff

    def measure_if_available(step_input, output, *contexts):
        if output is blocked:
            return None
        return measure(step_input, output, *contexts)

    monkeypatch.setattr(memory, "_measure_handoff", measure_if_available)
    pipeline = Pipeline([lambda value: bytes(4), lambda value: blocked, lambda value: bytes(16)])
    _attach_memory_collector(pipeline, PrintCollector())

    assert pipeline(bytes(2)) == bytes(16)

    line = next(line for line in capsys.readouterr().out.splitlines() if "2:<lambda>" in line)
    assert "Input unavailable" in line


def test_merged_input_uses_the_children_that_reached_the_step():
    first = InvocationTrace(
        spans=[StepSpan("0:prepare", 0, 0, memory_footprint=MemoryFootprint(4, 0, 6))],
        input_bytes=2,
    )
    second = InvocationTrace(
        spans=[
            StepSpan("0:prepare", 0, 0),
            StepSpan("1:finish", 0, 0, memory_footprint=MemoryFootprint(16, 0, 24)),
        ],
        input_bytes=2,
    )

    merged = freeze_trace(merge_traces([first, second]))
    assert merged.spans[1].memory_footprint.input_bytes is None
    assert "Input unavailable" in next(line for line in repr(merged).splitlines() if "1:finish" in line)
    assert merge_traces([merged]).spans[1].memory_footprint.input_bytes is None


def test_recovered_lazy_step_error_can_have_a_final_output():
    def fail(value):
        raise ValueError("failed")

    def recover(values):
        try:
            return next(values)
        except ValueError:
            return b"fallback"

    pipeline = Pipeline([LazyPerItem(), fail, StreamItems(), recover])
    collector = CaptureCollector()
    _attach_memory_collector(pipeline, collector)

    assert pipeline([b"input"]) == b"fallback"

    trace = collector.last_trace
    assert trace.spans[0].error
    assert trace.output_bytes == len(b"fallback")


@pytest.mark.parametrize("capture_outputs", [False, True])
def test_printed_step_input_uses_previous_output_across_a_batch(capsys, capture_outputs):
    mib = 1024**2

    def prepare(value):
        return bytearray(2 * mib)

    def resize_batch(values):
        return [bytearray(3 * mib) for _ in values]

    def finish(value):
        return value

    pipeline = Pipeline([prepare, Batch(size=1), resize_batch, UnBatch(), finish])
    pipeline._tracing_config = TracingConfig(capture_memory=True, _capture_outputs=capture_outputs)
    pipeline.set_tracing(PrintCollector())
    pipeline(bytes(mib))

    lines = {line.split()[0]: line for line in capsys.readouterr().out.splitlines() if line.strip()}
    assert "Input 1.00 MiB · Output 2.00 MiB" in lines["0:prepare"]
    assert "Input 2.00 MiB · Output 3.00 MiB" in lines["1:Batch"]
    assert "Input 2.00 MiB · Output 3.00 MiB" in lines["2:resize_batch"]
    assert "Input 3.00 MiB · Output 3.00 MiB" in lines["4:finish"]


def test_normal_calls_skip_sizing_with_and_without_tracing(monkeypatch):
    def unexpected(*args):
        pytest.fail("buffer sizing ran with memory capture disabled")

    monkeypatch.setattr(memory, "_buffer_bytes", unexpected)
    monkeypatch.setattr(memory, "_measure_handoff", unexpected)
    pipeline = Pipeline([Batch(size=1), Store("item"), UnBatch()])
    payload = b"input"

    assert pipeline(payload) is payload

    collector = CaptureCollector()
    pipeline.set_tracing(collector)
    assert pipeline(payload) is payload

    trace = collector.last_trace
    assert trace.input_bytes is trace.output_bytes is trace.peak_invocation_memory is None
    assert all(span.memory_footprint is None for span in trace.spans)
    child = trace.spans[-1].child_trace
    assert child.input_bytes is child.output_bytes is None
    assert child.spans[0].memory_footprint is None


def test_lazy_output_is_sized_without_materializing_and_freezes_the_handoff(monkeypatch):
    consumed = []

    def copy(value):
        consumed.append(value)
        return bytearray(value)

    pipeline = Pipeline([LazyPerItem(), copy, StreamItems()])
    collector = CaptureCollector()
    cfg = TracingConfig(capture_memory=True, _capture_outputs=True)
    parent_config = weakref.ref(cfg)
    pipeline._tracing_config = cfg
    pipeline.set_tracing(collector)

    result = pipeline([b"a", b"bc"])

    trace = collector.last_trace
    span = trace.spans[0]
    assert not consumed
    assert trace.input_bytes == 3
    assert trace.output_bytes == 0
    assert span.memory_footprint == MemoryFootprint(0, 0, 3)

    cfg.capture_memory = False
    pipeline._tracing_config = None
    del cfg
    assert parent_config() is None

    input_readings = []
    measure_input = memory._buffer_bytes

    def record_input(value):
        size = measure_input(value)
        input_readings.append(size)
        return size

    monkeypatch.setattr(memory, "_buffer_bytes", record_input)
    assert list(result) == [bytearray(b"a"), bytearray(b"bc")]
    assert input_readings == [1, 2]
    assert span.memory_footprint == MemoryFootprint(0, 0, 3)
    assert span.child_trace is None


def test_inspection_of_batch_follower_counts_wait_time_once(monkeypatch):
    batch = Batch(size=2)
    follower_result = batch_module.FollowerResult(bytearray(8))
    monkeypatch.setattr(batch.gate, "enter", lambda value: follower_result)
    times = iter([1.0, 1.055])
    monkeypatch.setattr(batch_module, "time", SimpleNamespace(perf_counter=lambda: next(times)))

    result = Pipeline([batch, UnBatch()]).inspect(bytes(4), capture_input=False)

    wait, handoff, closer = result.spans
    assert wait.label == "0:Batch[wait]"
    assert wait.duration_s == pytest.approx(0.055)
    assert handoff.label == "0:Batch"
    assert handoff.duration_s == 0.0
    assert handoff.memory_footprint == MemoryFootprint(8, 0, 12)
    assert closer.output_value == bytearray(8)


def test_shared_batch_trace_preserves_each_callers_outer_handoff():
    class Capture(TraceCollector):
        def __init__(self):
            self.traces: list[InvocationTrace] = []

        def on_trace(self, trace):
            self.traces.append(trace)

    def expand_batch(values):
        return [bytearray(len(value) * 2) for value in values]

    # Both threads must record their own handoff before either delivers its trace.
    barrier = Barrier(2)

    def finish(value):
        barrier.wait(timeout=5)
        return value

    pipeline = Pipeline([Store("input"), Batch(size=2, timeout=5), expand_batch, UnBatch(), finish])
    collector = Capture()
    _attach_memory_collector(pipeline, collector)
    with ThreadPoolExecutor(max_workers=2) as executor:
        assert list(executor.map(pipeline, [bytes(8), bytes(24)])) == [bytearray(16), bytearray(48)]

    traces = sorted(collector.traces, key=lambda trace: trace.input_bytes)
    assert [trace.input_bytes for trace in traces] == [8, 24]
    for trace in traces:
        initial_bytes = trace.input_bytes
        assert trace.output_bytes == initial_bytes * 2
        assert trace.spans[1].memory_footprint is None  # Batch wait span.
        outer = trace.spans[2]
        assert outer.memory_footprint == MemoryFootprint(initial_bytes * 2, initial_bytes, initial_bytes * 3)
        child = outer.child_trace
        assert child.input_bytes == 32
        assert child.output_bytes == 64
        assert child.spans[0].memory_footprint == MemoryFootprint(64, 0, 96)
        assert child.peak_invocation_memory == (96, "2:expand_batch")
        assert trace.peak_invocation_memory == (initial_bytes * 3, "1:Batch")


@pytest.mark.parametrize("region", ["per-item", "scatter", "lazy"])
@pytest.mark.parametrize("capture_memory", [True, False], ids=["capture", "disabled"])
def test_merged_regions_follow_memory_capture_flag(monkeypatch, region, capture_memory):
    input_readings = []
    handoffs = []
    measure_input = memory._buffer_bytes
    measure_handoff = memory._measure_handoff

    def record_input(value):
        size = measure_input(value)
        input_readings.append(size)
        return size

    def record_handoff(*args):
        footprint = measure_handoff(*args)
        handoffs.append(footprint)
        return footprint

    def expand(value):
        return bytearray(len(value) * 2)

    def materialize(values):
        return list(values)

    monkeypatch.setattr(memory, "_buffer_bytes", record_input)
    monkeypatch.setattr(memory, "_measure_handoff", record_handoff)
    if region == "per-item":
        steps = [PerItem(), expand, CollectItems()]
    elif region == "scatter":
        steps = [Scatter(max_concurrency=2), expand, Gather()]
    else:
        steps = [LazyPerItem(), expand, StreamItems(), materialize]
    pipeline = Pipeline(steps)
    pipeline._tracing_config = TracingConfig(capture_memory=capture_memory)
    collector = CaptureCollector()
    pipeline.set_tracing(collector)

    assert pipeline([bytes(8), bytes(16)]) == [bytearray(16), bytearray(32)]

    trace = collector.last_trace
    if capture_memory:
        assert trace.input_bytes == 24
        assert trace.output_bytes == 48
        total_bytes = 48 if region == "lazy" else 72  # Iterator storage is opaque.
        assert trace.spans[-1].memory_footprint == MemoryFootprint(48, 0, total_bytes)
        assert sorted(input_readings) == [8, 16, 24]
        assert len(handoffs) == len(trace.spans) + 2
        assert MemoryFootprint(16, 0, 24) in handoffs
        assert MemoryFootprint(32, 0, 48) in handoffs
    else:
        assert trace.input_bytes is trace.output_bytes is None
        assert not input_readings
        assert not handoffs

    child = trace.spans[0].child_trace
    assert [span.label for span in child.spans] == ["1:expand"]
    if capture_memory:
        assert child.input_bytes == 12
        assert child.output_bytes == 24
        assert child.peak_invocation_memory == (36, "1:expand")
        assert child.spans[0].memory_footprint == MemoryFootprint(24, 0, 36, input_bytes=12)
    else:
        assert child.input_bytes is child.output_bytes is child.peak_invocation_memory is None
        assert child.spans[0].memory_footprint is None


def test_scatter_averages_each_step_over_children_that_reached_it():
    def expand_or_drop(value):
        if len(value) == 8:
            return SHORT_CIRCUIT
        return bytearray(32)

    def finish(value):
        return bytearray(4)

    pipeline = Pipeline([Scatter(max_concurrency=2), Store("item"), expand_or_drop, finish, Gather()])
    collector = CaptureCollector()
    _attach_memory_collector(pipeline, collector)

    assert pipeline([bytes(8), bytes(16)]) == [bytearray(4)]

    child = collector.last_trace.spans[0].child_trace
    assert [span.memory_footprint for span in child.spans] == [
        MemoryFootprint(12, 12, 12, input_bytes=12),
        MemoryFootprint(16, 12, 28, input_bytes=12),
        MemoryFootprint(4, 16, 52, input_bytes=32),
    ]
