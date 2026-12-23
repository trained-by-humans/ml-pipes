"""Storage estimates for pipeline snapshots and invocation traces."""

from __future__ import annotations

import weakref
from array import array
from collections.abc import Callable, Iterator, Mapping
from ctypes import c_void_p, py_object, pythonapi
from dataclasses import dataclass
from gc import get_referents
from inspect import getattr_static
from sys import getsizeof
from types import (
    BuiltinFunctionType,
    CodeType,
    FrameType,
    FunctionType,
    MethodType,
    ModuleType,
    TracebackType,
    WrapperDescriptorType,
)
from typing import Any

import numpy as np

from ml_pipes.pipeline import Pipeline
from ml_pipes.tracing import MemoryFootprint

__all__ = ["PipelineMemorySnapshot", "snapshot_pipeline_memory"]

_EXCLUDED_TYPES = (type, ModuleType, CodeType, FrameType, TracebackType, weakref.ReferenceType, *weakref.ProxyTypes)
_PAYLOAD_EXCLUDED_TYPES = (*_EXCLUDED_TYPES, FunctionType, MethodType, BuiltinFunctionType, Iterator)
_SCALAR_TYPES = (type(None), bool, int, float, complex, str)
_BUFFER_TYPES = (bytes, bytearray, array, np.ndarray, memoryview)
_HAS_PYTHON_BUFFER_HOOKS = hasattr(bytes, "__buffer__")


def _buffer_address_function(name: str) -> Callable[[object], int]:
    # Use a separate ctypes binding so callers can configure their own signatures.
    address = pythonapi[name]
    address.argtypes = (py_object,)
    address.restype = c_void_p
    return address


_BYTES_ADDRESS = _buffer_address_function("PyBytes_AsString")
_BYTEARRAY_ADDRESS = _buffer_address_function("PyByteArray_AsString")


def _array_object_references(value: np.ndarray) -> Iterator[object]:
    dtype = value.dtype
    if dtype.kind == "O":
        yield from value.flat
    elif dtype.fields is not None:
        for name in dtype.names or ():
            if dtype.fields[name][0].hasobject:
                yield from _array_object_references(value[name])


def _stored_references(value: object) -> list[object]:
    references = get_referents(value)
    value_type = type(value)
    if issubclass(value_type, dict):
        # CPython can omit keys from the GC traversal of string-key dictionaries.
        references.extend(dict.keys(value))
    elif issubclass(value_type, np.ndarray) and np.ndarray.dtype.__get__(value).hasobject:
        base = np.ndarray.base.__get__(value)
        if not issubclass(type(base), np.ndarray) or not np.ndarray.dtype.__get__(base).hasobject:
            # NumPy stores these Python references outside the GC traversal.
            references.extend(_array_object_references(np.ndarray.view(value, type=np.ndarray)))
    return references


@dataclass(frozen=True)
class PipelineMemorySnapshot:
    """Known bytes reachable from a pipeline, including its NumPy storage."""

    known_bytes: int
    numpy_storage_bytes: int


def snapshot_pipeline_memory(pipeline: Pipeline[Any, Any]) -> PipelineMemorySnapshot:
    """Estimate Python-visible storage while a pipeline is idle.

    Native allocations hidden behind bindings are outside this estimate.
    The NumPy storage figure is included in known_bytes.
    """
    pending: list[object] = [pipeline]
    seen: set[int] = set()
    known_bytes = 0
    numpy_storage_bytes = 0

    while pending:
        value = pending.pop()
        identity = id(value)
        if identity in seen or issubclass(type(value), _EXCLUDED_TYPES):
            continue
        seen.add(identity)
        known_bytes += getsizeof(value, 0)

        if isinstance(value, Pipeline):
            pending.append(value.operators)
            continue
        if isinstance(value, FunctionType):
            pending.extend(
                ref for ref in get_referents(value)
                if ref is not value.__globals__ and ref is not value.__builtins__
            )
            continue
        if isinstance(value, np.ndarray):
            if value.flags.owndata:
                numpy_storage_bytes += value.nbytes
            elif value.base is not None:
                pending.append(value.base)
        pending.extend(_stored_references(value))

    return PipelineMemorySnapshot(known_bytes, numpy_storage_bytes)


class _BufferStorage:
    def __init__(self, value: object = None) -> None:
        self.seen: set[int] = set()
        self.ranges: set[tuple[int, int]] = set()
        if value is not None:
            self.add(value)

    def add(self, *values: object) -> None:
        pending = list(values)
        while pending:
            value = pending.pop()
            identity = id(value)
            value_type = type(value)
            if value_type in _SCALAR_TYPES or identity in self.seen or issubclass(value_type, _PAYLOAD_EXCLUDED_TYPES):
                continue
            self.seen.add(identity)

            # Read built-in storage addresses directly, including on subclasses.
            if issubclass(value_type, bytes):
                self._add_range(_BYTES_ADDRESS(value), bytes.__len__(value))
            elif issubclass(value_type, bytearray):
                self._add_range(_BYTEARRAY_ADDRESS(value), bytearray.__len__(value))
            elif issubclass(value_type, array):
                start, length = array.buffer_info(value)
                self._add_range(start, length * array.itemsize.__get__(value))
            elif value_type is memoryview:
                try:
                    pending.append(value.obj)
                except ValueError:
                    pass  # A released view no longer retains a buffer.
            elif issubclass(value_type, np.ndarray):
                base = np.ndarray.base.__get__(value)
                if base is not None:
                    pending.append(base)
                if not issubclass(type(base), _BUFFER_TYPES):
                    # A native owner can expose storage only through the array.
                    self._add_array_range(value)
            else:
                self._add_exported_range(value)

            # Stored references also include buffers in array subclass state.
            pending.extend(_stored_references(value))

    def _add_exported_range(self, value: object) -> None:
        if _HAS_PYTHON_BUFFER_HOOKS:
            # Acquiring or releasing a view can run Python code on Python 3.12+.
            buffer = getattr_static(type(value), "__buffer__", None)
            if not isinstance(buffer, WrapperDescriptorType) or buffer.__name__ != "__buffer__":
                return
            release = getattr_static(type(value), "__release_buffer__", buffer)
            if not isinstance(release, WrapperDescriptorType):
                return
        try:
            view = memoryview(value)
        except Exception:
            # Values without an available buffer can still have stored references.
            return
        with view:
            if view.c_contiguous and view.nbytes:
                self._add_array_range(np.frombuffer(view, dtype=np.uint8))

    def _add_array_range(self, value: np.ndarray) -> None:
        if not np.ndarray.nbytes.__get__(value):
            return
        start = stop = np.ndarray.__array_interface__.__get__(value)["data"][0]
        for length, stride in zip(np.ndarray.shape.__get__(value), np.ndarray.strides.__get__(value)):
            offset = (length - 1) * stride
            start += min(0, offset)
            stop += max(0, offset)
        self.ranges.add((start, stop + np.ndarray.itemsize.__get__(value)))

    def _add_range(self, start: int, size: int) -> None:
        if size:
            self.ranges.add((start, start + size))

    def size(self) -> int:
        total = 0
        end = 0
        for start, stop in sorted(self.ranges):
            total += max(0, stop - max(start, end))
            end = max(end, stop)
        return total

    @staticmethod
    def merge(*storages: _BufferStorage) -> _BufferStorage:
        merged = _BufferStorage()
        for storage in storages:
            merged.seen.update(storage.seen)
            merged.ranges.update(storage.ranges)
        return merged


def _buffer_bytes(value: object) -> int:
    return _BufferStorage(value).size()


def _measure_handoff(
    step_input: object,
    output: object,
    context_in: Mapping[str, object],
    context_out: Mapping[str, object],
) -> MemoryFootprint:
    output_storage = _BufferStorage(output)
    context_storage = _BufferStorage(context_out)

    total_storage = _BufferStorage.merge(output_storage, context_storage)
    # The input can change in place during the step. Read its live storage at the handoff.
    total_storage.add(step_input, context_in)
    return MemoryFootprint(
        output_bytes=output_storage.size(),
        context_bytes=context_storage.size(),
        total_bytes=total_storage.size(),
    )
