"""Storage estimates for pipeline snapshots and invocation traces."""

from __future__ import annotations

import logging
import weakref
from array import array
from collections.abc import Callable, Iterator, Mapping
from ctypes import Array as CtypesArray
from ctypes import Structure, Union, c_void_p, py_object, pythonapi
from dataclasses import dataclass
from gc import get_referents
from inspect import getattr_static
from io import BytesIO
from mmap import mmap
from sys import getsizeof
from types import (
    BuiltinFunctionType,
    CodeType,
    FrameType,
    FunctionType,
    MethodDescriptorType,
    MethodType,
    ModuleType,
    TracebackType,
    WrapperDescriptorType,
)
from typing import Any

import numpy as np

from ml_pipes.pipeline import Pipeline
from ml_pipes.tracing import MemoryFootprint, TraceCollector, TracingConfig

__all__ = ["PipelineMemorySnapshot", "snapshot_pipeline_memory"]

_log = logging.getLogger(__name__)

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
    value_type = type(value)
    if value_type is memoryview:
        try:
            return [value.obj]
        except ValueError:
            return []  # The underlying export may outlive a released view.

    references = get_referents(value)
    if issubclass(value_type, dict):
        # CPython can omit keys from the GC traversal of string-key dictionaries.
        references.extend(dict.keys(value))
    elif issubclass(value_type, np.ndarray):
        dtype = np.ndarray.dtype.__get__(value)
        references.append(dtype)
        if dtype.hasobject:
            base = np.ndarray.base.__get__(value)
            if not issubclass(type(base), np.ndarray) or not np.ndarray.dtype.__get__(base).hasobject:
                # NumPy stores these Python references outside the GC traversal.
                references.extend(_array_object_references(np.ndarray.view(value, type=np.ndarray)))
    elif issubclass(value_type, np.dtype):
        # NumPy exposes metadata and fields through proxies around the stored dictionaries.
        for mapping in (value.metadata, value.fields):
            if mapping is not None:
                references.extend(get_referents(mapping))
        subdtype = value.subdtype
        if subdtype is not None:
            references.append(subdtype[0])
    elif issubclass(value_type, np.void):
        references.append(value.dtype)
        if value.base is not None:
            references.append(value.base)
        elif value.dtype.hasobject:
            references.extend(_array_object_references(np.asarray(value)))
    return references


def _shallow_size(value: object) -> int:
    value_type = type(value)
    if isinstance(getattr_static(value_type, "__sizeof__"), MethodDescriptorType):
        return getsizeof(value, 0)

    # A Python override can include referents that the snapshot sizes separately.
    for base in value_type.__mro__[1:]:
        size_method = vars(base).get("__sizeof__")
        if isinstance(size_method, MethodDescriptorType):
            return size_method(value)
    return object.__sizeof__(value)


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
    numpy_storage = _BufferStorage()
    python_storage = _BufferStorage()
    exposed_storage = _BufferStorage()

    while pending:
        value = pending.pop()
        identity = id(value)
        value_type = type(value)
        if identity in seen or issubclass(value_type, _EXCLUDED_TYPES):
            continue
        seen.add(identity)

        if issubclass(value_type, BytesIO):
            # Holding the backing bytes makes BytesIO omit them from its own size.
            pending.extend(get_referents(value))
            known_bytes += _shallow_size(value)
            continue

        is_numpy_array = issubclass(value_type, np.ndarray)
        if is_numpy_array:
            # Use NumPy's size calculation so the owned buffer is included before subtraction.
            known_bytes += np.ndarray.__sizeof__(value)
        else:
            known_bytes += _shallow_size(value)

        if issubclass(value_type, Pipeline):
            state = Pipeline.__dict__["__dict__"].__get__(value)
            if id(state) not in seen:
                seen.add(id(state))
                known_bytes += _shallow_size(state)
                for name, attribute in state.items():
                    if name not in ("_trace_collector", "_tracing_config"):
                        pending.extend((name, attribute))
            # The remaining direct references include any slots added by a subclass.
            pending.extend(
                ref for ref in get_referents(value)
                if ref is not state and not issubclass(type(ref), (TraceCollector, TracingConfig))
            )
            continue
        if value_type is FunctionType:
            pending.extend(
                ref for ref in get_referents(value)
                if ref is not value.__globals__ and ref is not value.__builtins__
            )
            continue
        if is_numpy_array:
            base = np.ndarray.base.__get__(value)
            if base is not None:
                pending.append(base)
            if type(base) is memoryview or not issubclass(type(base), _BUFFER_TYPES):
                # A view can wrap an exporter whose getsizeof omits the buffer, such as mmap.
                numpy_storage._add_array_range(value)
            if np.ndarray.flags.__get__(value).owndata:
                # Count owned data through the range union.
                known_bytes -= np.ndarray.nbytes.__get__(value)
        elif issubclass(value_type, np.void):
            if value.base is None:
                # Move the owned bytes from the shallow size into the range union.
                known_bytes -= numpy_storage._add_exported_range(value)
            else:
                # getsizeof includes the record's bytes even when they belong to its base.
                known_bytes -= value.nbytes
        elif value_type is memoryview:
            exposed_storage._add_ownerless_view_range(value)
        elif issubclass(value_type, (mmap, CtypesArray, Structure, Union)):
            exposed_storage._add_exported_range(value)
        else:
            python_storage._add_builtin_range(value)
        pending.extend(_stored_references(value))

    # Python exporters already include their storage in getsizeof.
    python_storage_bytes = python_storage.size()
    storage = _BufferStorage.merge(numpy_storage, python_storage)
    storage_bytes = storage.size()
    numpy_storage_bytes = storage_bytes - python_storage_bytes
    if exposed_storage.ranges:
        storage.ranges.update(exposed_storage.ranges)
        storage_bytes = storage.size()
    return PipelineMemorySnapshot(known_bytes + storage_bytes - python_storage_bytes, numpy_storage_bytes)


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

            if issubclass(value_type, np.ndarray):
                base = np.ndarray.base.__get__(value)
                if base is not None:
                    pending.append(base)
                if not issubclass(type(base), _BUFFER_TYPES):
                    # A native owner can expose storage only through the array.
                    self._add_array_range(value)
            elif value_type is memoryview:
                self._add_ownerless_view_range(value)
            elif not self._add_builtin_range(value):
                self._add_exported_range(value)

            # Stored references also include buffers in array subclass state.
            pending.extend(_stored_references(value))

    def _add_builtin_range(self, value: object) -> bool:
        # Read built-in storage addresses directly, including on subclasses.
        value_type = type(value)
        if issubclass(value_type, bytes):
            self._add_range(_BYTES_ADDRESS(value), bytes.__len__(value))
        elif issubclass(value_type, bytearray):
            self._add_range(_BYTEARRAY_ADDRESS(value), bytearray.__len__(value))
        elif issubclass(value_type, array):
            start, length = array.buffer_info(value)
            self._add_range(start, length * array.itemsize.__get__(value))
        else:
            return False
        return True

    def _add_exported_range(self, value: object) -> int:
        if _HAS_PYTHON_BUFFER_HOOKS:
            # Acquiring or releasing a view can run Python code on Python 3.12+.
            buffer = getattr_static(type(value), "__buffer__", None)
            if not isinstance(buffer, WrapperDescriptorType) or buffer.__name__ != "__buffer__":
                return 0
            release = getattr_static(type(value), "__release_buffer__", buffer)
            if not isinstance(release, WrapperDescriptorType):
                return 0
        try:
            view = memoryview(value)
        except Exception:
            # Values without an available buffer can still have stored references.
            return 0
        with view:
            nbytes = view.nbytes
            if view.c_contiguous and nbytes:
                self._add_array_range(np.frombuffer(view, dtype=np.uint8))
                return nbytes
        return 0

    def _add_ownerless_view_range(self, view: memoryview) -> None:
        try:
            if view.obj is not None:
                return
        except ValueError:
            return  # The view has already been released.
        array_view = np.asarray(view)
        if not array_view.flags.owndata:
            self._add_array_range(array_view)

    def _add_array_range(self, value: np.ndarray) -> None:
        nbytes = np.ndarray.nbytes.__get__(value)
        if not nbytes:
            return
        start = stop = np.ndarray.__array_interface__.__get__(value)["data"][0]
        if np.ndarray.flags.__get__(value).owndata:
            self._add_range(start, nbytes)
            return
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


def _buffer_bytes(value: object) -> int | None:
    try:
        return _BufferStorage(value).size()
    except Exception:
        _log.debug("Could not measure input buffers", exc_info=True)
        return None


def _measure_handoff(
    step_input: object,
    output: object,
    context_in: Mapping[str, object],
    context_out: Mapping[str, object],
) -> MemoryFootprint | None:
    try:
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
    except Exception:
        _log.debug("Could not measure handoff buffers", exc_info=True)
        return None
