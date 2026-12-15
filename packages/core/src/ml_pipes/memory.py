"""On-demand estimates of storage retained by a pipeline's operator graph."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from gc import get_referents
from sys import getsizeof
from types import CodeType, FrameType, FunctionType, ModuleType, TracebackType
from typing import Any

import numpy as np

from ml_pipes.pipeline import Pipeline

__all__ = ["PipelineMemorySnapshot", "snapshot_pipeline_memory"]

_EXCLUDED_TYPES = (type, ModuleType, CodeType, FrameType, TracebackType, weakref.ReferenceType, *weakref.ProxyTypes)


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
        pending.extend(get_referents(value))

    return PipelineMemorySnapshot(known_bytes, numpy_storage_bytes)
