from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Generic, Iterable, TypeVar

from ml_pipes._typing.annotation import (
    format_annotation,
    is_assignable,
)
from ml_pipes._typing.signatures import validate_operator_signature
from ml_pipes.context import Context, ContextOp
from ml_pipes.control import SHORT_CIRCUIT
from ml_pipes.inspection.artifacts import InspectionResult
from ml_pipes.operator import Operator, OperatorDescription
from ml_pipes.region import RegionCloser, RegionOpener, RegionTraceLike
from ml_pipes.tracing import (
    InvocationTrace,
    PendingSpan,
    StepSpan,
    TraceCollector,
    TracingConfig,
    _NoOpTrace,
    _extract_shape,
    capture_value,
    freeze_trace,
    operator_config,
)
from ml_pipes.validation import PipelineValidationError, PipelineValidator, TypeContract

if TYPE_CHECKING:
    from ml_pipes.memory import PipelineMemorySnapshot

_log = logging.getLogger(__name__)

__all__ = [
    "Context",
    "Embed",
    "Inline",
    "Operator",
    "OperatorLike",
    "Pipeline",
    "PipelineDescription",
    "RegionCloser",
    "RegionOpener",
    "SHORT_CIRCUIT",
    "embed",
    "inline",
]

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")
NextOutputT = TypeVar("NextOutputT")
PipelineT = TypeVar("PipelineT", bound="Pipeline[Any, Any]")

# An operator is anything the pipeline can execute as a step.
OperatorLike = Callable[..., Any] | ContextOp[Any, Any] | RegionOpener[Any, Any] | RegionCloser[Any, Any] | "Inline"


@dataclass(frozen=True)
class PipelineDescription:
    operators: list[OperatorDescription] = field(default_factory=list)

    def render(
        self,
        *,
        show_defaults: bool = False,
        verbose: bool = False,
    ) -> str:
        if not self.operators:
            return "Pipeline([])"

        lines = ["Pipeline(["]
        for operator in self.operators:
            rendered = operator.render(show_defaults=show_defaults, verbose=verbose)
            operator_lines = rendered.splitlines() or [""]
            for line in operator_lines[:-1]:
                lines.append(f"  {line}")
            lines.append(f"  {operator_lines[-1]},")
        lines.append("])")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.render()

    __str__ = __repr__


class Pipeline(Generic[InputT, OutputT]):
    def __init__(
        self,
        operators: Iterable[OperatorLike],
        auto_validate: bool = False,
    ):
        self.operators = self._flatten(list(operators))
        self._trace_collector: TraceCollector | None = None
        self._tracing_config: TracingConfig | None = None

        self._auto_validate = auto_validate
        if auto_validate:
            self.validate()

    def set_tracing(
        self,
        collector: TraceCollector | None,
    ) -> None:
        """Attach or replace tracing. Pass collector=None to disable."""
        self._trace_collector = collector

    @property
    def trace_collector(self) -> TraceCollector | None:
        """Return the currently attached trace collector, if any."""
        return self._trace_collector

    def extend(self: PipelineT, operators: Iterable[OperatorLike]) -> PipelineT:
        """Append *operators* to this pipeline in place and return self."""
        self.operators.extend(self._flatten(list(operators)))
        if self._auto_validate:
            self.validate()
        return self

    def __rshift__(
        self,
        other: "Pipeline[OutputT, NextOutputT]",
    ) -> "Pipeline[InputT, NextOutputT]":
        """Join two pipelines as isolated blocks: a >> b.

        If self is already a flat join chain (all Embed operators), extend it
        rather than wrapping it, so a >> b >> c stays flat: [Embed(a), Embed(b), Embed(c)].
        """
        if self.operators and all(isinstance(op, Embed) for op in self.operators):
            return Pipeline([*self.operators, Embed(other)])
        return Pipeline([Embed(self), Embed(other)])

    def __add__(
        self,
        other: "Pipeline[OutputT, NextOutputT]",
    ) -> "Pipeline[InputT, NextOutputT]":
        """Combine two pipelines into one flat pipeline with shared context: a + b."""
        return Pipeline([*self.operators, *other.operators])

    def __call__(self, value: InputT) -> OutputT:
        return self._call_with_tracing(
            value,
            collector=self._trace_collector,
            cfg=self._tracing_config,
        )

    def inspect(self, value: InputT, *, capture_input: bool = True) -> InspectionResult:
        """Capture step outputs and buffer sizes, optionally snapshotting the input."""
        trace = InvocationTrace()
        if capture_input:
            lazy = isinstance(value, Iterator)
            trace.spans.append(
                StepSpan(
                    "Input",
                    time.perf_counter(),
                    0.0,
                    output_shape=_extract_shape(value),
                    output_value=repr(value) if lazy else capture_value(value),
                    _is_auxiliary=True,
                )
            )
        cfg = TracingConfig(
            capture_shapes=True,
            _capture_outputs=True,
            capture_config=True,
            capture_memory=True,
        )
        try:
            self._execute(value, trace=trace, cfg=cfg)
        except Exception:
            pass
        return InspectionResult(freeze_trace(trace).spans)

    def memory_snapshot(self) -> PipelineMemorySnapshot:
        """Estimate Python-visible storage retained by this pipeline's operators."""
        from ml_pipes.memory import snapshot_pipeline_memory

        return snapshot_pipeline_memory(self)

    def __repr__(self) -> str:
        return self._describe().render()

    __str__ = __repr__

    def describe(self, *, show_defaults: bool = False, verbose: bool = False) -> PipelineDescription:
        """Describe, print, and return the operator chain."""
        description = self._describe()
        print(description.render(show_defaults=show_defaults, verbose=verbose))
        return description

    def _describe(self) -> PipelineDescription:
        return PipelineDescription(
            operators=[OperatorDescription.from_operator(operator) for operator in self.operators]
        )

    def _call_with_tracing(
        self,
        value: Any,
        *,
        collector: TraceCollector | None,
        cfg: TracingConfig | None,
    ) -> Any:
        if collector is not None and cfg is None:
            cfg = TracingConfig()
        trace = InvocationTrace() if (collector is not None or cfg is not None) else _NoOpTrace()
        try:
            result, trace = self._execute(value, trace=trace, cfg=cfg)
            return result
        finally:
            if collector is not None:
                try:
                    collector.on_trace(freeze_trace(trace))
                except Exception:
                    _log.exception("TraceCollector.on_trace raised; trace dropped")

    def validate(
        self,
        pipeline_input_type: Any = Any,
        strict: bool = False,
        inference: bool = False,
    ) -> TypeContract | None:
        """Validate the pipeline and return its boundary contract.

        Pipeline-input boundary tightening has three modes:
        - Default: start at `Any` and tighten only from the entry boundary
          resolved by the forward pass.
        - Declared input: pass `pipeline_input_type=...` to seed forward
          validation from that type; it participates in compatibility checking
          and can tighten the returned boundary.
        - Inference: pass `inference=True` to allow a backward pass to infer a
          more specific returned pipeline input when the operator chain
          remains transitive.

        Strict mode is orthogonal: it validates operator boundaries, not the
        final tightening mode used to compute the returned input type.

        Validation and runtime dispatch only unpack fixed positional
        boundaries. Non-positional `__call__` parameters such as `*args`,
        keyword-only parameters, and `**kwargs` are not supported because
        Pipeline chains operators by argument position. Variadic tuple
        annotations such as `tuple[T, ...]` remain atomic instead of being
        expanded as multi-parameter boundaries. Validation warns when a
        multi-parameter operator defines positional defaults, because
        Pipeline ignores those defaults for dispatch.
        """
        if not self.operators:
            return None
        return PipelineValidator(self.operators).validate(
            pipeline_input_type=pipeline_input_type,
            strict=strict,
            inference=inference,
        )

    def _execute(
        self,
        value: Any,
        trace: Any,
        cfg: TracingConfig | None,
        region: tuple[int, int] | None = None,
    ) -> tuple[Any, Any]:
        start, end = region if region is not None else (0, len(self.operators))
        context = Context()
        current = value
        last_step = None
        t_start = time.perf_counter()
        trace.start_time = t_start
        try:
            if cfg is not None and cfg.capture_memory:
                try:
                    from ml_pipes.memory import _buffer_bytes
                except Exception:
                    _log.debug("Could not load memory measurements", exc_info=True)
                    cfg = replace(cfg, capture_memory=False)
                else:
                    trace.input_bytes = _buffer_bytes(value)
            i = start
            while i < end:
                last_step = i
                operator = self.operators[i]
                if isinstance(operator, RegionOpener):
                    current, context = self._step_into_region(i, current, context, trace, cfg)
                    i = self._find_region_end(i + 1, type(operator), operator.closing_type) + 1
                else:
                    current, context = self._step(i, current, context, trace, cfg)
                    i += 1

                if current is SHORT_CIRCUIT:
                    break
        finally:
            end_time = time.perf_counter()
            trace.total_duration_s = end_time - t_start

        if cfg is not None and cfg.capture_memory and last_step is not None:
            label = self._label_for(last_step)
            for span in reversed(trace.spans):
                if span.label == label:
                    if not span.error and span.memory_footprint is not None:
                        trace.output_bytes = span.memory_footprint.output_bytes
                    break

        return current, trace

    def _step_into_region(
        self,
        i: int,
        current: Any,
        context: Context,
        trace: Any,
        cfg: TracingConfig | None,
    ) -> tuple[Any, Context]:
        operator = self.operators[i]
        label = self._label_for(i)
        region_start = i + 1
        region_end = self._find_region_end(region_start, type(operator), operator.closing_type)
        capture_memory = cfg is not None and cfg.capture_memory
        child_cfg = replace(cfg) if cfg is not None else None

        # Bounded executor: the operator can only run operators within its own region.
        def execute_region(value: Any, child_trace: RegionTraceLike) -> tuple[Any, RegionTraceLike]:
            return self._execute(value, trace=child_trace, cfg=child_cfg, region=(region_start, region_end))

        if capture_memory:
            first_span = len(trace.spans)
            start_time = time.perf_counter()
        result = operator.run_region(current, label, execute_region, trace, child_cfg)
        if capture_memory:
            for index in range(first_span, len(trace.spans)):
                span = trace.spans[index]
                if span.label == label:
                    if span.memory_footprint is None and isinstance(span, StepSpan):
                        # Batch can publish the same span to several caller traces.
                        span = replace(span)
                        trace.spans[index] = span
                    break
            else:
                span = StepSpan(
                    label, start_time, time.perf_counter() - start_time, operator_type=type(operator)
                )
                trace.spans.append(span)
            if span.memory_footprint is None and not (isinstance(span, PendingSpan) and span.is_closed):
                from ml_pipes.memory import _measure_handoff

                span.memory_footprint = _measure_handoff(current, result, context.values, context.values)

        if cfg and cfg._capture_outputs:
            closer = self.operators[region_end]
            lazy = isinstance(result, Iterator)
            trace.spans.append(
                StepSpan(
                    self._label_for(region_end),
                    time.perf_counter(),
                    0.0,
                    operator_config=operator_config(closer) if cfg.capture_config else {},
                    output_shape=_extract_shape(result) if cfg.capture_shapes else None,
                    output_value=repr(result) if lazy else capture_value(result),
                    operator_type=type(closer),
                    _is_auxiliary=True,
                )
            )
        return result, context

    def _label_for(self, i: int) -> str:
        op = self.operators[i]
        name = op.__name__ if inspect.isfunction(op) or inspect.ismethod(op) else type(op).__name__
        return f"{i}:{name}"

    def _step(
        self,
        i: int,
        current: Any,
        context: Context,
        trace: Any,
        cfg: TracingConfig | None,
    ) -> tuple[Any, Context]:
        operator = self.operators[i]
        label = self._label_for(i)
        capture = cfg.capture_shapes if cfg else False
        t = time.perf_counter()
        try:
            if isinstance(operator, ContextOp):
                result, ctx_out = operator.apply(current, context)
            else:
                args = self._build_call_args(operator, current, label)
                result = operator(*args)
                ctx_out = context
        except Exception:
            trace.spans.append(
                StepSpan(
                    label, t, time.perf_counter() - t, error=True, operator_type=type(operator)
                )
            )
            raise
        duration_s = time.perf_counter() - t
        footprint = None
        if cfg and cfg.capture_memory:
            from ml_pipes.memory import _measure_handoff

            footprint = _measure_handoff(current, result, context.values, ctx_out.values)
        trace.spans.append(
            StepSpan(
                label,
                t,
                duration_s,
                operator_config=operator_config(operator) if (cfg and cfg.capture_config) else {},
                input_shape=_extract_shape(current) if capture else None,
                output_shape=_extract_shape(result) if capture else None,
                output_value=capture_value(result) if (cfg and cfg._capture_outputs) else None,
                operator_type=type(operator),
                memory_footprint=footprint,
            )
        )
        return result, ctx_out

    def _find_region_end(self, start: int, opening_op: type, closing_op: type) -> int:
        """Return the index of the closing op that matches the opener at *start*."""
        depth = 1
        j = start
        while j < len(self.operators) and depth > 0:
            op = self.operators[j]
            if isinstance(op, opening_op):
                depth += 1
            elif isinstance(op, closing_op):
                depth -= 1
            j += 1
        return j - 1

    @staticmethod
    def _flatten(operators: list[OperatorLike]) -> list[OperatorLike]:
        flat = []
        for op in operators:
            if isinstance(op, Inline):
                flat += Pipeline._flatten(op.pipeline.operators)
            else:
                flat.append(op)
        return flat

    @staticmethod
    def _build_call_args(operator: Callable[..., Any], current: Any, label: str) -> tuple[Any, ...]:
        parameters = validate_operator_signature(
            operator,
            label=label,
            error_type=TypeError,
        )
        if len(parameters) == 1:
            return (current,)
        if isinstance(current, tuple):
            if len(current) != len(parameters):
                raise TypeError(
                    f"Pipeline step {label} expects {len(parameters)} positional arguments, "
                    f"but got current={current!r} (tuple of length {len(current)})"
                )
            return current
        raise TypeError(
            f"Pipeline step {label} expects {len(parameters)} positional arguments, "
            f"but got current={current!r}"
        )

class Inline(Generic[InputT, OutputT]):
    """
    Marker that expands a pipeline's operators into the parent at construction time.

    Example::

        preprocess = Pipeline([Resize(), Normalize()])

        full = Pipeline([
            Decode(),
            Inline(preprocess),
            Infer(...),
        ])
        # full.operators == [Decode(), Resize(), Normalize(), Infer(...)]
    """

    def __init__(self, pipeline: Pipeline[InputT, OutputT]) -> None:
        self.pipeline = pipeline


def inline(pipeline: Pipeline[InputT, OutputT]) -> Inline[InputT, OutputT]:
    """Inline *pipeline* as a flattening marker inside a pipeline definition (a + b equivalent)."""
    return Inline(pipeline)


@Operator
class Embed(Generic[InputT, OutputT]):
    """
    Embed a pipeline as a single isolated step inside an outer pipeline.

    The inner pipeline always starts with a fresh context (that is how
    Pipeline.__call__ works), so inner Store/Recall values are naturally
    invisible outside and outer context values are invisible inside.

    Example::

        preprocess = Pipeline([Decode(), Resize(), Normalize()])
        infer      = Pipeline([Infer("model.onnx"), Extract("output0")])

        full = Pipeline([
            embed(preprocess),
            embed(infer),
            NMS(...),
        ])
    """

    def __init__(self, pipeline: Pipeline[InputT, OutputT]) -> None:
        self.pipeline = pipeline

    def __call__(self, value: InputT) -> OutputT:
        return self.pipeline(value)

    def resolve_contract(
        self,
        upstream_annotation: Any | None,
        validation_error_type: type[Exception],
    ) -> tuple[tuple[Any, ...], Any]:
        try:
            type_contract = self.pipeline.validate(
                pipeline_input_type=Any if upstream_annotation is None else upstream_annotation,
                inference=True,
            )
        except PipelineValidationError as exc:
            raise validation_error_type(
                f"Validation error inside Embed: {exc}"
            ) from exc

        if type_contract is None:
            return (Any,), upstream_annotation

        if upstream_annotation is not None and not is_assignable(
            upstream_annotation,
            type_contract.input_type,
        ):
            raise validation_error_type(
                f"Pipeline contract mismatch: incoming type "
                f"{format_annotation(upstream_annotation)} is incompatible with "
                f"embed() input {format_annotation(type_contract.input_type)}"
            )

        return (type_contract.input_type,), type_contract.output_type


def embed(pipeline: Pipeline[InputT, OutputT]) -> Embed[InputT, OutputT]:
    """Embed *pipeline* as an isolated step inside another pipeline."""
    return Embed(pipeline)
