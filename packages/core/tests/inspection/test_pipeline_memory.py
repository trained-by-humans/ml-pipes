from __future__ import annotations

from ctypes import Structure, Union, c_uint8, create_string_buffer
from io import BytesIO
from mmap import ACCESS_READ, mmap
from sys import getsizeof

import numpy as np
import pytest

from ml_pipes.collectors import CaptureCollector
from ml_pipes.core import Pipeline, embed
from ml_pipes.memory import _buffer_bytes, snapshot_pipeline_memory
from ml_pipes.tracing import TracingConfig


_unrelated_array: np.ndarray


def test_pipeline_memory_snapshots_show_retained_cache_growth():
    class Cache:
        def __init__(self):
            self.entries = []
            self.cycle = self

        def __call__(self, size: int) -> int:
            array = np.empty(size, dtype=np.uint8)
            self.entries.append((array, array[1:]))
            return size

    cache = Cache()
    pipeline = Pipeline([cache])
    initialized = pipeline.memory_snapshot()
    pipeline(1024**2)
    warmed_up = pipeline.memory_snapshot()
    pipeline(2 * 1024**2)
    finished = pipeline.memory_snapshot()

    assert initialized.numpy_storage_bytes == 0
    assert warmed_up.numpy_storage_bytes == 1024**2
    assert finished.numpy_storage_bytes == 3 * 1024**2
    assert finished.known_bytes - warmed_up.known_bytes >= 2 * 1024**2
    cache.entries.clear()
    assert pipeline.memory_snapshot() == snapshot_pipeline_memory(pipeline)
    assert pipeline.memory_snapshot().numpy_storage_bytes == 0
    assert finished.numpy_storage_bytes == 3 * 1024**2


def test_snapshot_counts_buffers_in_a_custom_sizeof_only_once():
    class Cache:
        def __init__(self):
            self.data = np.empty(0, dtype=np.uint8)

        def __call__(self, size):
            self.data = np.empty(size, dtype=np.uint8)
            return size

        def __sizeof__(self):
            return object.__sizeof__(self) + self.data.nbytes

    size = 1024**2
    pipeline = Pipeline([Cache()])
    before = pipeline.memory_snapshot()
    pipeline(size)
    after = pipeline.memory_snapshot()

    assert after.numpy_storage_bytes == size
    assert size <= after.known_bytes - before.known_bytes < 2 * size


def test_snapshot_preserves_native_container_overhead_with_a_custom_sizeof():
    class CacheList(list):
        def __sizeof__(self):
            return list.__sizeof__(self) + sum(item.nbytes for item in self)

    cache = CacheList()
    pipeline = Pipeline([lambda value: cache])
    before = pipeline.memory_snapshot()
    before_list_size = list.__sizeof__(cache)
    data = np.empty(16 * 1024, dtype=np.uint8)
    cache.extend([data] * 4096)
    after = pipeline.memory_snapshot()

    expected = data.nbytes + list.__sizeof__(cache) - before_list_size
    assert after.numpy_storage_bytes == data.nbytes
    assert expected <= after.known_bytes - before.known_bytes < expected + data.nbytes


def test_snapshot_counts_retained_string_keys():
    class Cache:
        def __init__(self, key: str):
            self.entries = {key: None}

        def __call__(self, value):
            return value

    small_key = "cache-key"
    large_key = small_key * 2048
    cache = Cache(small_key)
    pipeline = Pipeline([cache])
    before = pipeline.memory_snapshot()
    cache.entries = {large_key: None}

    assert pipeline.memory_snapshot().known_bytes - before.known_bytes == getsizeof(large_key) - getsizeof(small_key)


@pytest.mark.parametrize("share_buffer", [False, True], ids=["exclusive", "shared"])
def test_snapshot_counts_a_bytesio_buffer_once(share_buffer):
    size = 1024**2
    with BytesIO() as stream:
        retained = [stream]
        pipeline = Pipeline([lambda value: retained])
        before = pipeline.memory_snapshot()
        stream.write(bytes(size))
        if share_buffer:
            retained.append(stream.getvalue())
        after = pipeline.memory_snapshot()

        assert size <= after.known_bytes - before.known_bytes < 2 * size
        assert stream.tell() == size


def test_snapshot_counts_shared_backing_array_once_across_embedded_pipelines():
    shared = np.empty(4096, dtype=np.uint8)

    def build(data):
        def identity(value):
            return value if data.size else None

        return Pipeline([identity])

    pipeline = Pipeline([embed(build(shared[:100])), embed(build(shared[100:200]))])
    assert snapshot_pipeline_memory(pipeline).numpy_storage_bytes == shared.nbytes


@pytest.mark.parametrize("embedded", [False, True], ids=["direct", "embedded"])
def test_snapshot_counts_pipeline_subclass_caches_and_excludes_tracing(embedded):
    class CachedPipeline(Pipeline):
        __slots__ = ("slot_cache", "_trace_collector")

        def __call__(self, size: int) -> int:
            self.cache = np.empty(size, dtype=np.uint8)
            self.slot_cache = np.empty(64, dtype=np.uint8)
            return super().__call__(size)

    child = CachedPipeline([lambda value: value])
    collector = CaptureCollector()
    collector.cache = np.empty(4096, dtype=np.uint8)
    child.set_tracing(collector)
    config = TracingConfig()
    config.cache = np.empty(4096, dtype=np.uint8)
    child._tracing_config = config
    pipeline = Pipeline([embed(child) if embedded else child])
    size = 1024**2

    assert pipeline.memory_snapshot().numpy_storage_bytes == 0
    assert pipeline(size) == size
    assert pipeline.memory_snapshot().numpy_storage_bytes == size + 64
    assert child.memory_snapshot().numpy_storage_bytes == size + 64


def test_snapshot_walks_lazy_proxy_state_without_reading_its_class_descriptor():
    class LazyProxy:
        def __init__(self):
            self.cache = np.empty(4096, dtype=np.uint8)

        @property
        def __class__(self):
            pytest.fail("snapshot accessed a lazy proxy's __class__ descriptor")

    proxy = LazyProxy()
    pipeline = Pipeline([lambda value: proxy])

    assert pipeline.memory_snapshot().numpy_storage_bytes == proxy.cache.nbytes


@pytest.mark.parametrize("dtype", [object, [("image", object)]], ids=["plain", "structured"])
def test_snapshot_counts_buffers_retained_by_object_arrays_once(dtype):
    payload = np.empty(4096, dtype=np.uint8)
    objects = np.empty(2, dtype=dtype)
    images = objects if dtype is object else objects["image"]
    images[0] = images[1] = payload
    view = objects[:1]
    pipeline = Pipeline([lambda value: value if view.size else None])

    snapshot = pipeline.memory_snapshot()

    assert snapshot.numpy_storage_bytes == objects.nbytes + payload.nbytes
    assert snapshot.known_bytes >= snapshot.numpy_storage_bytes


@pytest.mark.parametrize("nested", [False, True], ids=["plain", "structured-subarray"])
def test_snapshot_counts_buffers_retained_by_dtype_metadata(nested):
    lookup = np.empty(4096, dtype=np.uint8)
    dtype = np.dtype(np.uint8, metadata={"lookup": lookup, "view": lookup[1:]})
    if nested:
        dtype = np.dtype([("values", dtype, (2,))])
    array = np.empty(4, dtype=dtype)
    pipeline = Pipeline([lambda value: array])

    snapshot = pipeline.memory_snapshot()

    assert snapshot.numpy_storage_bytes == array.nbytes + lookup.nbytes


def test_snapshot_counts_buffers_retained_by_a_record_scalar():
    records = np.empty(2, dtype=[("image", object)])
    image = np.empty(4096, dtype=np.uint8)
    records["image"][0] = image
    row = records[0]
    retained = [records]
    pipeline = Pipeline([lambda value: retained[0]])
    before = pipeline.memory_snapshot()
    retained[0] = row
    after = pipeline.memory_snapshot()

    assert after.numpy_storage_bytes == before.numpy_storage_bytes == records.nbytes + image.nbytes
    assert after.known_bytes - before.known_bytes == getsizeof(row) - row.nbytes


def test_snapshot_counts_owned_record_storage_once_with_a_numpy_view():
    size = 1024**2
    record = np.void(bytes(size))
    retained = [record]
    pipeline = Pipeline([lambda value: retained])
    before = pipeline.memory_snapshot()

    retained.append(np.frombuffer(record, dtype=np.uint8))
    after = pipeline.memory_snapshot()

    assert 0 < after.known_bytes - before.known_bytes < size
    assert before.numpy_storage_bytes == after.numpy_storage_bytes == size


@pytest.mark.parametrize("retain_exporter", [False, True])
def test_snapshot_deduplicates_overlapping_dlpack_views(retain_exporter):
    exporter = bytearray(4096)
    array = np.frombuffer(exporter, dtype=np.uint8)
    views = (np.from_dlpack(array[:3072]), np.from_dlpack(array[1024:]))
    retained = (*views, exporter) if retain_exporter else views
    pipeline = Pipeline([lambda value: retained])

    snapshot = pipeline.memory_snapshot()

    assert snapshot.numpy_storage_bytes == (0 if retain_exporter else 4096)
    assert snapshot.known_bytes >= 4096


def test_snapshot_skips_the_exporter_of_a_released_memoryview():
    view = memoryview(np.empty(64, dtype=np.uint8))
    pipeline = Pipeline([lambda value: view])
    with view[:]:
        view.release()
        assert pipeline.memory_snapshot().numpy_storage_bytes == 0


def test_snapshot_walks_python_buffers_behind_numpy_views():
    buffer = bytearray(4096)
    array = np.frombuffer(buffer, dtype=np.uint8)[:100]
    pipeline = Pipeline([lambda value, /: value if array.size else None])
    snapshot = snapshot_pipeline_memory(pipeline)

    assert snapshot.known_bytes >= len(buffer)
    assert snapshot.numpy_storage_bytes == 0  # The backing buffer belongs to Python.


def test_snapshot_counts_mapped_storage_through_either_numpy_constructor(tmp_path):
    path = tmp_path / "mapped.bin"
    path.write_bytes(bytes(4096))

    def snapshot_size(*arrays):
        return Pipeline([lambda value: arrays]).memory_snapshot().numpy_storage_bytes

    with path.open("r+b") as file, mmap(file.fileno(), 0) as mapping:
        first = np.frombuffer(mapping, dtype=np.uint8)
        second = np.ndarray((4096,), dtype=np.uint8, buffer=mapping)
        sizes = snapshot_size(first), snapshot_size(second), snapshot_size(first, second)
        del first, second
        assert sizes == (4096, 4096, 4096)


def test_snapshot_counts_a_retained_mapping_once_with_or_without_a_numpy_view(tmp_path):
    size = 16 * 1024
    path = tmp_path / "cache.bin"
    path.write_bytes(bytes(size))
    retained = []
    pipeline = Pipeline([lambda value: retained])
    before = pipeline.memory_snapshot()

    with path.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as mapping:
        retained.append(mapping)
        direct = pipeline.memory_snapshot()
        retained.append(np.frombuffer(mapping, dtype=np.uint8))
        with_view = pipeline.memory_snapshot()
        retained.clear()

    assert size <= direct.known_bytes - before.known_bytes < 2 * size
    assert 0 < with_view.known_bytes - direct.known_bytes < size


@pytest.mark.parametrize("record_type", [None, Structure, Union], ids=["array", "structure", "union"])
def test_snapshot_counts_a_retained_ctypes_buffer_once_with_or_without_a_numpy_view(record_type):
    size = 16 * 1024
    if record_type is None:
        buffer = create_string_buffer(size)
    else:
        class Cache(record_type):
            _fields_ = [("data", c_uint8 * size)]

        buffer = Cache()

    retained = []
    pipeline = Pipeline([lambda value: retained])
    before = pipeline.memory_snapshot()

    retained.append(buffer)
    direct = pipeline.memory_snapshot()
    retained.append(np.frombuffer(buffer, dtype=np.uint8))
    with_view = pipeline.memory_snapshot()

    assert size <= direct.known_bytes - before.known_bytes < 2 * size
    assert 0 < with_view.known_bytes - direct.known_bytes < size


def test_owning_numpy_array_counts_its_allocation_with_overlapping_strides():
    array = np.ndarray((4096,), dtype=np.uint8, strides=(0,))
    pipeline = Pipeline([lambda value: array])

    assert pipeline.memory_snapshot().numpy_storage_bytes == array.nbytes
    assert _buffer_bytes(array) == array.nbytes


def test_snapshot_counts_numpy_subclass_buffers_with_a_custom_sizeof():
    class CachedArray(np.ndarray):
        def __sizeof__(self):
            return object.__sizeof__(self)

    array = CachedArray((10_000,), dtype=np.uint8)
    array.cache = np.empty(4096, dtype=np.uint8)
    pipeline = Pipeline([lambda value: array])

    snapshot = pipeline.memory_snapshot()

    assert snapshot.numpy_storage_bytes == array.nbytes + array.cache.nbytes
    assert snapshot.known_bytes >= snapshot.numpy_storage_bytes


def test_snapshot_excludes_function_globals_and_the_attached_collector(monkeypatch):
    monkeypatch.setitem(globals(), "_unrelated_array", np.empty(1024**2, dtype=np.uint8))

    def identity(value):
        return value if _unrelated_array.size else None

    pipeline = Pipeline([identity])
    before = snapshot_pipeline_memory(pipeline)
    collector = CaptureCollector()
    collector.cache = np.empty(1024**2, dtype=np.uint8)
    pipeline.set_tracing(collector)

    assert before.numpy_storage_bytes == 0
    assert snapshot_pipeline_memory(pipeline) == before
