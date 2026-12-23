from __future__ import annotations

from sys import getsizeof

import numpy as np
import pytest

from ml_pipes.collectors import CaptureCollector
from ml_pipes.core import Pipeline, embed
from ml_pipes.memory import snapshot_pipeline_memory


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


def test_snapshot_counts_shared_backing_array_once_across_embedded_pipelines():
    shared = np.empty(4096, dtype=np.uint8)

    def build(data):
        def identity(value):
            return value if data.size else None

        return Pipeline([identity])

    pipeline = Pipeline([embed(build(shared[:100])), embed(build(shared[100:200]))])
    assert snapshot_pipeline_memory(pipeline).numpy_storage_bytes == shared.nbytes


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


def test_snapshot_walks_python_buffers_behind_numpy_views():
    buffer = bytearray(4096)
    array = np.frombuffer(buffer, dtype=np.uint8)[:100]
    pipeline = Pipeline([lambda value, /: value if array.size else None])
    snapshot = snapshot_pipeline_memory(pipeline)

    assert snapshot.known_bytes >= len(buffer)
    assert snapshot.numpy_storage_bytes == 0  # The backing buffer belongs to Python.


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
