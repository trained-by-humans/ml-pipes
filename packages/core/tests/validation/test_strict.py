from dataclasses import dataclass
from typing import Any, TypeVar, get_args, get_origin

import numpy as np
import pytest
from numpy.typing import NDArray

from ml_pipes.core import Pipeline
from ml_pipes.standard import (
    Batch,
    Recall,
    SideEffectOp,
    Store,
    UnBatch,
)
from ml_pipes.validation import PipelineValidationError
from ml_pipes.context import ContextOp, Context


T = TypeVar("T")
_Image = NDArray[np.uint8]
_ImageT = TypeVar("_ImageT", bound=_Image)
_BroadListT = TypeVar("_BroadListT", bound=list[Any])


class IntToString:
    def __call__(self, value: int) -> str:
        return str(value)


class StringToFloat:
    def __call__(self, value: str) -> float:
        return float(value)


class VagueOp:
    def __call__(self, value: Any) -> Any:
        return value


class VagueInputOp:
    def __call__(self, value: Any) -> str:
        return str(value)


class VagueOutputOp:
    def __call__(self, value: str) -> Any:
        return value


class PassthroughOp(ContextOp):
    def apply(self, current: Any, context: Context) -> tuple[Any, Context]:
        return current, context

    def resolve_contract(self, upstream_annotation, stored_annotations, error_type):
        return (Any,), upstream_annotation  # accept anything, promise to return what I received


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_strict_accepts_fully_typed_pipeline():
    Pipeline([IntToString(), StringToFloat()]).validate(strict=True)


def test_strict_skips_store_and_recall():
    Pipeline([IntToString(), Store("x"), Recall("x")]).validate(strict=True)


def test_strict_accepts_leading_batch_region_with_declared_input():
    class ListIdentity:
        def __call__(self, values: list[int]) -> list[int]:
            return values

    contract = Pipeline([Batch(size=2), ListIdentity(), UnBatch()]).validate(
        strict=True,
        pipeline_input_type=int,
    )

    assert contract.output_type is int


def test_strict_accepts_passthrough_resolve_contract():
    Pipeline([IntToString(), PassthroughOp(), StringToFloat()]).validate(strict=True)


def test_strict_rejects_unknown_output_from_leading_store_even_with_typed_consumer():
    with pytest.raises(PipelineValidationError, match="0:Store: output type is unresolved"):
        Pipeline([Store("x"), IntToString(), StringToFloat()]).validate(strict=True)


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------

def test_strict_rejects_vague_input_before_vague_output():
    # Input is checked first — the input violation fires even when output is also vague.
    with pytest.raises(PipelineValidationError, match="input type is unresolved"):
        Pipeline([VagueOp()]).validate(strict=True)


def test_strict_rejects_vague_input_only():
    with pytest.raises(PipelineValidationError, match="input type is unresolved"):
        Pipeline([VagueInputOp()]).validate(strict=True)


def test_strict_rejects_vague_output_only():
    with pytest.raises(PipelineValidationError, match="output type is unresolved") as error:
        Pipeline([IntToString(), VagueOutputOp()]).validate(strict=True)

    assert "concrete return annotation" in str(error.value)
    assert "upstream" not in str(error.value)


def test_strict_rejects_vague_output_between_typed_ops():
    with pytest.raises(PipelineValidationError, match="1:VagueOutputOp"):
        Pipeline([IntToString(), VagueOutputOp(), StringToFloat()]).validate(strict=True)


def test_strict_error_includes_operator_label():
    with pytest.raises(PipelineValidationError, match="1:VagueOutputOp"):
        Pipeline([IntToString(), VagueOutputOp()]).validate(strict=True)


def test_strict_error_includes_fix_hint():
    with pytest.raises(PipelineValidationError, match="resolve_contract"):
        Pipeline([VagueOp()]).validate(strict=True)


def test_strict_rejects_fully_transitive_pipeline_with_unknown_input():
    with pytest.raises(PipelineValidationError, match="0:Store: output type is unresolved") as error:
        Pipeline([Store("x"), Recall("x")]).validate(strict=True)

    assert (
        "If the resolver derives its output from the upstream type, declare a concrete pipeline_input_type."
        in str(error.value)
    )


def test_strict_skips_transitive_boundaries_and_rejects_first_opaque_vague_operator():
    with pytest.raises(PipelineValidationError, match="2:VagueOp"):
        Pipeline([Store("x"), PassthroughOp(), VagueOp()]).validate(
            strict=True,
            pipeline_input_type=int,
        )


def test_strict_accepts_fully_transitive_dynamic_chain_with_declared_input():
    contract = Pipeline([Store("x"), PassthroughOp(), Recall("x")]).validate(
        strict=True,
        pipeline_input_type=int,
    )

    assert contract.output_type == (int, int)


def test_strict_does_not_try_a_synthetic_input_for_a_resolver():
    seen = []

    class IntOnlyContract:
        def __call__(self, value: Any) -> Any:
            return value

        def resolve_contract(self, upstream_annotation, validation_error_type):
            seen.append(upstream_annotation)
            return (Any,), int if upstream_annotation is int else Any

    pipeline = Pipeline([IntOnlyContract()])
    with pytest.raises(PipelineValidationError, match="output type is unresolved"):
        pipeline.validate(strict=True)
    assert seen == [Any]

    contract = pipeline.validate(strict=True, pipeline_input_type=int)
    assert contract.output_type is int


def test_strict_requires_a_concrete_typevar_binding_or_bound():
    def identity(values: list[T]) -> list[T]:
        return values

    def broad_bound(values: _BroadListT) -> _BroadListT:
        return values

    for op in (identity, broad_bound):
        pipeline = Pipeline([op])
        with pytest.raises(PipelineValidationError, match="input type is unresolved"):
            pipeline.validate(strict=True)
        contract = pipeline.validate(strict=True, pipeline_input_type=list[int])
        assert contract.output_type == list[int]


def test_strict_rejects_an_unbound_output_typevar():
    def produce(value: int) -> list[T]:
        return []

    with pytest.raises(PipelineValidationError, match="output type is unresolved"):
        Pipeline([produce]).validate(strict=True)


def _generic_image_identity(image: _ImageT) -> _ImageT:
    return image


class _ResolvedImageIdentity:
    def __call__(self, image: _Image) -> _Image:
        return image

    def resolve_contract(self, upstream_annotation, validation_error_type):
        return (_Image,), upstream_annotation


@pytest.mark.parametrize(
    "operator",
    [_generic_image_identity, _ResolvedImageIdentity()],
    ids=["generic", "resolver"],
)
def test_strict_image_passthrough_requires_the_dtype(operator):
    pipeline = Pipeline([operator])

    pipeline.validate(pipeline_input_type=np.ndarray)
    with pytest.raises(PipelineValidationError, match="type is unresolved"):
        pipeline.validate(pipeline_input_type=np.ndarray, strict=True)

    contract = pipeline.validate(pipeline_input_type=_Image, strict=True)
    # NumPy versions spell NDArray's shape differently. Strict mode checks dtype.
    for annotation in (contract.input_type, contract.output_type):
        assert get_origin(annotation) is np.ndarray
        _, dtype = get_args(annotation)
        assert dtype == np.dtype[np.uint8]

    with pytest.raises(PipelineValidationError, match="contract mismatch"):
        pipeline.validate(pipeline_input_type=NDArray[np.float32], strict=True)


# ---------------------------------------------------------------------------
# Integration with auto_validate
# ---------------------------------------------------------------------------

def test_strict_validate_can_run_on_auto_validated_pipeline():
    pipeline = Pipeline([VagueOp()], auto_validate=True)

    with pytest.raises(PipelineValidationError, match="Strict mode violation"):
        pipeline.validate(strict=True)


def test_strict_validate_can_run_after_auto_validated_extend():
    pipeline = Pipeline([IntToString()], auto_validate=True)
    pipeline.extend([VagueOutputOp()])

    with pytest.raises(PipelineValidationError, match="Strict mode violation"):
        pipeline.validate(strict=True)


def test_auto_validate_remains_non_strict():
    Pipeline([VagueOp()], auto_validate=True)


def test_auto_validated_extend_remains_non_strict():
    pipeline = Pipeline([IntToString()], auto_validate=True)
    pipeline.extend([VagueOutputOp()])


def test_non_strict_accepts_vague_op():
    Pipeline([VagueOp()]).validate()  # must not raise


def test_vague_op_between_typed_ops_is_accepted():
    Pipeline([IntToString(), VagueOp(), StringToFloat()]).validate()


def test_vague_op_between_typed_ops_rejected_in_strict_mode():
    with pytest.raises(PipelineValidationError, match="Strict mode violation"):
        Pipeline([IntToString(), VagueOp(), StringToFloat()]).validate(strict=True)


# ---------------------------------------------------------------------------
# Generic container types with Any args are vague
# ---------------------------------------------------------------------------

class ReturnsListAny:
    def __call__(self, value: int) -> list[Any]:
        return [value]


class ReturnsTupleWithAny:
    def __call__(self, value: int) -> tuple[int, Any]:
        return value, value


class AcceptsListAny:
    def __call__(self, value: list[Any]) -> int:
        return len(value)


class ReturnsListInt:
    def __call__(self, value: int) -> list[int]:
        return [value]


def test_strict_rejects_list_any_output():
    with pytest.raises(PipelineValidationError, match="output type is unresolved"):
        Pipeline([ReturnsListAny()]).validate(strict=True)


def test_strict_rejects_tuple_with_any_output():
    with pytest.raises(PipelineValidationError, match="output type is unresolved"):
        Pipeline([ReturnsTupleWithAny()]).validate(strict=True)


def test_strict_rejects_dynamic_tuple_output_with_any():
    class DynamicTupleWithAnyOutput:
        def __call__(self, value: int) -> tuple[int, Any]:
            return value, value

        def resolve_contract(self, upstream_annotation, validation_error_type):
            return (int,), (int, Any)

    with pytest.raises(PipelineValidationError, match="output type is unresolved") as error:
        Pipeline([DynamicTupleWithAnyOutput()]).validate(strict=True)

    assert "make resolve_contract() return a concrete output type" in str(error.value)


def test_strict_rejects_partially_unresolved_transitive_tuple_output():
    class PartiallyResolvedDynamicTupleOutput:
        def __call__(self, value: int) -> tuple[int, Any]:
            return value, value

        def resolve_contract(self, upstream_annotation, validation_error_type):
            return (int,), (upstream_annotation, Any)

    with pytest.raises(PipelineValidationError, match="output type is unresolved") as error:
        Pipeline([PartiallyResolvedDynamicTupleOutput()]).validate(strict=True, pipeline_input_type=int)

    assert "make resolve_contract() return a concrete output type" in str(error.value)
    assert "upstream" not in str(error.value)


def test_strict_rejects_list_any_input():
    with pytest.raises(PipelineValidationError, match="input type is unresolved"):
        Pipeline([AcceptsListAny()]).validate(strict=True)


def test_strict_accepts_concrete_generic():
    Pipeline([ReturnsListInt()]).validate(strict=True)  # must not raise


# ---------------------------------------------------------------------------
# SideEffectOp
# ---------------------------------------------------------------------------

class RecordingEffect(SideEffectOp[str]):
    def __init__(self):
        self.calls: list[str] = []

    def effect(self, payload: str) -> None:
        self.calls.append(payload)


@dataclass(frozen=True)
class ImageLikePayload:
    pixels: object
    color_space: str
    layout: str


class RecordingImageEffect(SideEffectOp[ImageLikePayload]):
    def effect(self, payload: ImageLikePayload) -> None:
        del payload


def _is_unresolved_object_list(annotation: Any) -> bool:
    return annotation is list or (get_origin(annotation) is list and annotation != list[dict[str, object]])


class ObjectListLogger(SideEffectOp[Any]):
    def effect(self, payload: Any) -> None:
        del payload

    def resolve_contract(self, upstream_annotation, validation_error_type):
        del validation_error_type

        concrete_objects = list[dict[str, object]]
        if upstream_annotation is Any or _is_unresolved_object_list(upstream_annotation):
            return (concrete_objects,), concrete_objects

        return (upstream_annotation,), upstream_annotation


def test_side_effect_op_rejects_call_override():
    with pytest.raises(TypeError, match="must not override __call__"):
        class BadEffect(SideEffectOp[str]):
            def __call__(self, payload: str) -> str:
                return payload

            def effect(self, payload: str) -> None:
                pass


def test_side_effect_op_threads_type():
    # SideEffectOp should pass strict mode and preserve the upstream type.
    op = RecordingEffect()
    Pipeline([IntToString(), op, StringToFloat()]).validate(strict=True)


def test_side_effect_op_returns_input_unchanged():
    op = RecordingEffect()
    pipeline = Pipeline([IntToString(), op])
    result = pipeline(42)
    assert result == "42"
    assert op.calls == ["42"]


def test_side_effect_op_accepts_structured_payload_in_strict_mode():
    class MakeImage:
        def __call__(self, value: int) -> ImageLikePayload:
            return ImageLikePayload(pixels=value, color_space="BGR", layout="HWC")

    Pipeline([MakeImage(), RecordingImageEffect()]).validate(strict=True)


def test_side_effect_op_contract_override_passes_strict_validation():
    class MakeDetections:
        def __call__(self, value: int) -> list[dict[str, object]]:
            return []

    Pipeline([MakeDetections(), ObjectListLogger()]).validate(strict=True)
