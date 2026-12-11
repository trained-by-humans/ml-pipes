from __future__ import annotations

import base64
import os
import re
import sys
import warnings
from copy import deepcopy
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from ml_pipes.inspection import (
    GroupBlock,
    HtmlRenderer,
    ImageBlock,
    InspectionWarning,
    InspectionResult,
    PipelineInspector,
    StepView,
    TextBlock,
    ndarray_image_formatter,
    pydantic_model_formatter,
)
from ml_pipes.inspection._global_registry import register_value_formatter
from ml_pipes.inspection.registry import FormatterRegistry
from ml_pipes.tracing import StepSpan


class _PydanticBaseModel:
    pass


class _PydanticV2Model(_PydanticBaseModel):
    model_fields = {"label": object(), "payload": object()}

    def __init__(self, label: str, payload: object) -> None:
        self.label = label
        self.payload = payload


class _PydanticV1Model:
    __fields__ = {"score": object()}

    def __init__(self, score: float) -> None:
        self.score = score


def _inspection_result() -> InspectionResult:
    return InspectionResult(
        [
            StepSpan(
                label="0:Example",
                start_time=0.0,
                duration_s=0.01,
                output_value={"label": "spam", "msg": "hello"},
            )
        ]
    )


def _fake_mkstemp_factory(tmp_path: Path):
    counter = {"value": 0}

    def fake_mkstemp(suffix: str = "", prefix: str = "tmp", dir: str | None = None, text: bool = False) -> tuple[int, str]:
        path = tmp_path / f"{prefix}{counter['value']}{suffix}"
        counter["value"] += 1
        fd = os.open(path, os.O_CREAT | os.O_TRUNC | os.O_RDWR)
        return fd, str(path)

    return fake_mkstemp


def _saved_reports(tmp_path: Path) -> list[Path]:
    return sorted(tmp_path.glob("ml_pipes_inspect_*.html"))


def test_pipeline_inspector_render_defaults_to_horizontal_orientation():
    html = PipelineInspector().render(_inspection_result())

    assert '<div class="insp-container insp-container--horizontal">' in html


@pytest.mark.parametrize("save_api", ["inspector", "renderer"])
def test_saved_report_defaults_to_noindex_and_allows_opt_in(tmp_path: Path, save_api: str) -> None:
    inspector = PipelineInspector()
    result = _inspection_result()
    fragment = inspector.render(result, orientation="vertical")
    if save_api == "inspector":
        save = inspector.save
        report_data = result
    else:
        save = HtmlRenderer().save
        report_data = inspector.build_views(result)

    default = save(report_data, tmp_path / "default.html", "vertical").read_text(encoding="utf-8")
    default_head, separator, default_body = default.partition("</head><body>")
    assert separator
    assert default_head.count('<meta name="robots" content="noindex">') == 1
    assert default.count('name="robots"') == 1
    assert default_body == f"{fragment}</body></html>"

    published = save(report_data, tmp_path / "published.html", "vertical", indexable=True)
    published_head, separator, published_body = published.read_text(encoding="utf-8").partition("</head><body>")
    assert separator
    assert 'name="robots"' not in published_head
    assert published_body == default_body


def test_pipeline_inspector_can_register_bgr_ndarray_image_formatter() -> None:
    inspector = PipelineInspector().register_value_formatter(
        np.ndarray,
        ndarray_image_formatter(default_color_space="BGR"),
    )
    result = InspectionResult(
        [
            StepSpan(
                label="0:identity",
                start_time=0.0,
                duration_s=0.01,
                output_value=np.full((2, 3, 3), (0, 0, 255), dtype=np.uint8),
            )
        ]
    )

    block = inspector.build_views(result)[0].blocks[0]

    assert isinstance(block, ImageBlock)
    assert block.title == "ndarray  3×2  BGR"
    assert np.array_equal(block.array[0, 0], [255, 0, 0])


def test_global_value_formatter_applies_to_pipeline_inspectors() -> None:
    class Packet:
        pass

    inspector = PipelineInspector()
    register_value_formatter(Packet, lambda _value: [TextBlock("packet", [("source", "global")])])

    blocks = inspector._value_to_blocks(Packet())

    assert blocks == [TextBlock("packet", [("source", "global")])]


def test_formatter_registry_requires_explicit_value_formatter_override() -> None:
    registry = FormatterRegistry()
    formatter = lambda _value: [TextBlock("packet", [])]

    registry.register_value_formatter(str, formatter)

    with pytest.raises(
        ValueError,
        match=(
            "A value formatter is already registered for type 'builtins\\.str'\\. "
            "Set override=True to explicitly replace it\\."
        ),
    ):
        registry.register_value_formatter(str, formatter)

    registry.register_value_formatter(str, formatter, override=True)


def test_formatter_registry_requires_explicit_step_formatter_override() -> None:
    class PacketOp:
        pass

    registry = FormatterRegistry()
    formatter = lambda span, last_image: (
        StepView(span.label, {}, [TextBlock("packet", [])]),
        last_image,
    )

    registry.register_step_formatter(PacketOp, formatter)

    with pytest.raises(
        ValueError,
        match="A step formatter is already registered.*override=True to explicitly replace it",
    ):
        registry.register_step_formatter(PacketOp, formatter)

    registry.register_step_formatter(PacketOp, formatter, override=True)


def test_pipeline_inspector_render_supports_vertical_orientation():
    html = PipelineInspector().render(_inspection_result(), orientation="vertical")

    assert '<div class="insp-container insp-container--vertical">' in html


def test_pipeline_inspector_render_normalizes_orientation():
    html = PipelineInspector().render(_inspection_result(), orientation=" Vertical ")

    assert '<div class="insp-container insp-container--vertical">' in html


def test_pipeline_inspector_show_delegates_to_renderer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inspector = PipelineInspector()
    shown: dict[str, object] = {}

    def fake_show(views: list[StepView], orientation: str = "horizontal") -> None:
        shown["labels"] = [view.label for view in views]
        shown["orientation"] = orientation

    monkeypatch.setattr(inspector._renderer, "show", fake_show)

    result = _inspection_result()
    inspector.show(result, orientation=" Vertical ")

    assert shown == {
        "labels": ["0:Example"],
        "orientation": "vertical",
    }


def test_html_renderer_show_displays_html_in_jupyter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shown: dict[str, object] = {}

    fake_display_module = ModuleType("IPython.display")

    def fake_html(value: str) -> str:
        shown["html"] = value
        return value

    def fake_display(value: object) -> None:
        shown["displayed"] = value

    fake_display_module.HTML = fake_html
    fake_display_module.display = fake_display
    fake_ipython_module = ModuleType("IPython")
    fake_ipython_module.display = fake_display_module

    monkeypatch.setitem(sys.modules, "IPython", fake_ipython_module)
    monkeypatch.setitem(sys.modules, "IPython.display", fake_display_module)
    monkeypatch.setattr("ml_pipes.inspection.html_renderer._IN_JUPYTER", True)
    monkeypatch.setattr(
        HtmlRenderer,
        "render",
        lambda self, views, orientation="horizontal": f"<html data-orientation='{orientation}'></html>",
    )

    HtmlRenderer().show([], orientation="vertical")

    assert shown == {
        "html": "<html data-orientation='vertical'></html>",
        "displayed": "<html data-orientation='vertical'></html>",
    }


def test_html_renderer_show_announces_saved_report_and_browser_open_outside_jupyter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("ml_pipes.inspection.html_renderer._IN_JUPYTER", False)
    monkeypatch.setattr(
        "ml_pipes.inspection.html_renderer.tempfile.mkstemp",
        _fake_mkstemp_factory(tmp_path),
    )

    opened: dict[str, str] = {}

    def fake_open(uri: str) -> bool:
        opened["uri"] = uri
        return True

    monkeypatch.setattr("ml_pipes.inspection.html_renderer.webbrowser.open", fake_open)

    HtmlRenderer().show(
        [StepView(label="0:Example", operator_config={}, blocks=[TextBlock("dict", [("label", "spam")])])]
    )
    captured = capsys.readouterr()

    reports = _saved_reports(tmp_path)
    assert len(reports) == 1
    report = reports[0]
    assert report.exists()
    assert opened["uri"] == report.as_uri()
    assert f"Inspection report saved to: {report}" in captured.err
    assert "Opening inspection report in browser..." in captured.err
    assert "Browser launch was not confirmed." not in captured.err
    assert "<title>Pipeline inspection</title>" in report.read_text(encoding="utf-8")


def test_html_renderer_show_warns_when_browser_launch_is_not_confirmed_outside_jupyter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("ml_pipes.inspection.html_renderer._IN_JUPYTER", False)
    monkeypatch.setattr(
        "ml_pipes.inspection.html_renderer.tempfile.mkstemp",
        _fake_mkstemp_factory(tmp_path),
    )
    monkeypatch.setattr("ml_pipes.inspection.html_renderer.webbrowser.open", lambda _uri: False)

    HtmlRenderer().show(
        [StepView(label="0:Example", operator_config={}, blocks=[TextBlock("dict", [("label", "spam")])])]
    )
    captured = capsys.readouterr()
    reports = _saved_reports(tmp_path)

    assert len(reports) == 1
    report = reports[0]
    assert report.exists()
    assert f"Inspection report saved to: {report}" in captured.err
    assert "Opening inspection report in browser..." in captured.err
    assert "Browser launch was not confirmed. If nothing opened, use the saved report path above." in captured.err


def test_html_renderer_rejects_unknown_orientation():
    with pytest.raises(ValueError, match="Invalid inspection orientation"):
        HtmlRenderer().render([], orientation="diagonal")


def test_html_renderer_vertical_layout_widens_cards_for_tabular_output():
    html = HtmlRenderer().render(
        [StepView(label="0:Example", operator_config={}, blocks=[TextBlock("dict", [("a", "b")])])],
        orientation="vertical",
    )

    assert '<div class="insp-container insp-container--vertical">' in html
    assert "width: calc(100% - 8px);" in html


@dataclass
class _Stats:
    scanned: int
    kept: int


@dataclass
class _Run:
    stats: _Stats
    started_at: float


def test_pipeline_inspector_formats_nested_dataclass_as_group_blocks():
    blocks = PipelineInspector()._value_to_blocks(_Run(stats=_Stats(scanned=0, kept=1), started_at=2.5))

    assert len(blocks) == 1
    assert isinstance(blocks[0], GroupBlock)
    assert blocks[0].title == "_Run"
    assert [child.title for child in blocks[0].children] == ["stats: _Stats", ""]

    stats_group = blocks[0].children[0]
    assert isinstance(stats_group, GroupBlock)
    assert [child.title for child in stats_group.children] == ["", ""]
    assert all(isinstance(child, TextBlock) for child in stats_group.children)
    assert stats_group.children[0].rows == [("scanned", "0")]
    assert stats_group.children[1].rows == [("kept", "1")]

    started_at = blocks[0].children[1]
    assert isinstance(started_at, TextBlock)
    assert started_at.rows == [("started_at", "2.5")]


def test_pipeline_inspector_formats_mapping_as_group_blocks():
    blocks = PipelineInspector()._value_to_blocks({"stats": {"kept": 1}, "started_at": 2.5})

    assert len(blocks) == 1
    assert isinstance(blocks[0], GroupBlock)
    assert blocks[0].title == "dict"
    assert [child.title for child in blocks[0].children] == ["stats: dict", ""]

    stats_group = blocks[0].children[0]
    assert isinstance(stats_group, GroupBlock)
    assert [child.title for child in stats_group.children] == [""]
    assert isinstance(stats_group.children[0], TextBlock)
    assert stats_group.children[0].rows == [("kept", "1")]

    started_at = blocks[0].children[1]
    assert isinstance(started_at, TextBlock)
    assert started_at.rows == [("started_at", "2.5")]


def test_pydantic_model_formatter_renders_declared_v2_fields_without_limits():
    inspector = PipelineInspector().register_value_formatter(
        _PydanticBaseModel,
        pydantic_model_formatter(),
    )
    value = _PydanticV2Model(
        "detected",
        {"predictions": [{"class": "person"} for _ in range(13)]},
    )

    blocks = inspector._value_to_blocks(value)

    assert len(blocks) == 1
    assert isinstance(blocks[0], GroupBlock)
    assert blocks[0].title == "_PydanticV2Model"
    assert blocks[0].children[0] == TextBlock("", [("label", "detected")])

    payload = blocks[0].children[1]
    assert isinstance(payload, GroupBlock)
    assert payload.title == "payload: dict"
    predictions = payload.children[0]
    assert isinstance(predictions, GroupBlock)
    assert predictions.title == "predictions: list[dict]  ×13"
    assert len(predictions.children) == 13
    assert [child.title for child in predictions.children[:3]] == ["[0]", "[1]", "[2]"]


def test_pydantic_model_formatter_renders_declared_v1_fields():
    inspector = PipelineInspector().register_value_formatter(
        _PydanticV1Model,
        pydantic_model_formatter(),
    )

    blocks = inspector._value_to_blocks(_PydanticV1Model(0.9))

    assert blocks == [GroupBlock("_PydanticV1Model", [TextBlock("", [("score", "0.9")])])]


def test_pydantic_list_preserves_all_items_for_renderers():
    inspector = PipelineInspector().register_value_formatter(
        _PydanticBaseModel,
        pydantic_model_formatter(),
    )
    result = InspectionResult(
        [
            StepSpan(
                label="0:response",
                start_time=0.0,
                duration_s=0.01,
                output_value=_PydanticV2Model(
                    "detected",
                    [{"class": "person"} for _ in range(10)],
                ),
            )
        ]
    )

    block = inspector.build_views(result)[0].blocks[0]

    assert isinstance(block, GroupBlock)
    predictions = block.children[1]
    assert isinstance(predictions, GroupBlock)
    assert predictions.title == "payload: list[dict]  ×10"
    assert len(predictions.children) == 10
    html = HtmlRenderer().render([StepView("response", {}, [block])])
    assert html.count('<details class="insp-group insp-list-item">') == 10
    assert '<button class="insp-list-more"' in html
    assert "+4 more" in html


def test_pydantic_model_formatter_detects_cycles():
    payload: dict[str, object] = {}
    payload["self"] = payload
    cyclic = PipelineInspector().register_value_formatter(
        _PydanticBaseModel,
        pydantic_model_formatter(),
    )
    cyclic_blocks = cyclic._value_to_blocks(_PydanticV2Model("detected", payload))

    payload_group = cyclic_blocks[0]
    assert isinstance(payload_group, GroupBlock)
    recursive = payload_group.children[1]
    assert isinstance(recursive, GroupBlock)
    assert recursive.children == [TextBlock("", [("self", "<recursive dict>")])]


def test_pydantic_model_formatter_can_be_overridden_for_a_concrete_model():
    class ConcretePydanticModel(_PydanticV2Model):
        pass

    inspector = PipelineInspector().register_value_formatter(
        _PydanticBaseModel,
        pydantic_model_formatter(),
    ).register_value_formatter(
        ConcretePydanticModel,
        lambda _value: [TextBlock("custom", [("source", "application")])],
    )

    assert inspector._value_to_blocks(ConcretePydanticModel("detected", {})) == [
        TextBlock("custom", [("source", "application")])
    ]


def test_pipeline_inspector_warns_and_falls_back_for_unavailable_pydantic_models():
    class MissingPydanticBaseModel:
        pass

    MissingPydanticBaseModel.__name__ = "BaseModel"
    MissingPydanticBaseModel.__module__ = "pydantic.main"

    class MissingPydanticModel(MissingPydanticBaseModel):
        pass

    inspector = PipelineInspector()
    inspector.register_value_formatter(object, lambda _value: [TextBlock("object", [("", "unexpected")])])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = inspector._value_to_blocks(MissingPydanticModel())
        second = inspector._value_to_blocks(MissingPydanticModel())

    matching = [warning for warning in caught if issubclass(warning.category, InspectionWarning)]
    assert len(matching) == 1
    assert "Pydantic is unavailable" in str(matching[0].message)
    assert first[0].title == "MissingPydanticModel"
    assert second[0].title == "MissingPydanticModel"


def test_pipeline_inspector_keeps_full_scalar_text_before_compaction():
    text = "x" * 121

    blocks = PipelineInspector()._value_to_blocks(text)

    assert blocks == [TextBlock("str", [("", text)])]


def test_pipeline_inspector_build_views_preserves_long_scalar_text():
    text = "x" * 121
    result = InspectionResult(
        [
            StepSpan(
                label="0:Example",
                start_time=0.0,
                duration_s=0.01,
                output_value=text,
            )
        ]
    )

    views = PipelineInspector().build_views(result)

    assert views[0].blocks == [TextBlock("str", [("", text)])]
    html = HtmlRenderer().render(views)
    assert ("x" * 120) + "…" in html
    assert text not in html


def test_pipeline_inspector_keeps_all_mapping_members_before_compaction():
    payload = {f"k{i}": i for i in range(13)}

    blocks = PipelineInspector()._value_to_blocks(payload)

    assert len(blocks) == 1
    assert isinstance(blocks[0], GroupBlock)
    assert blocks[0].title == "dict"
    assert len(blocks[0].children) == 13
    assert all(child.title != "…" for child in blocks[0].children)


def test_pipeline_inspector_build_views_preserves_large_mapping():
    payload = {f"k{i}": i for i in range(13)}
    result = InspectionResult(
        [
            StepSpan(
                label="0:Example",
                start_time=0.0,
                duration_s=0.01,
                output_value=payload,
            )
        ]
    )

    views = PipelineInspector().build_views(result)

    assert len(views) == 1
    assert len(views[0].blocks) == 1
    block = views[0].blocks[0]
    assert isinstance(block, GroupBlock)
    assert block.title == "dict"
    assert len(block.children) == 13
    assert isinstance(block.children[-1], TextBlock)
    assert block.children[-1].rows == [("k12", "12")]
    html = HtmlRenderer().render(views)
    assert "+1 more" in html
    assert "k12" not in html


def test_pipeline_inspector_build_views_handles_cyclic_mappings():
    payload: dict[str, object] = {"label": "spam"}
    payload["self"] = payload
    result = InspectionResult(
        [
            StepSpan(
                label="0:Example",
                start_time=0.0,
                duration_s=0.01,
                output_value=payload,
            )
        ]
    )

    views = PipelineInspector().build_views(result)

    assert len(views) == 1
    assert len(views[0].blocks) == 1
    block = views[0].blocks[0]
    assert isinstance(block, GroupBlock)
    assert block.title == "dict"
    assert len(block.children) == 2
    assert isinstance(block.children[0], TextBlock)
    assert block.children[0].rows == [("label", "spam")]
    assert isinstance(block.children[1], TextBlock)
    assert block.children[1].rows == [("self", "<recursive dict>")]


def test_pipeline_inspector_formats_cyclic_lists_without_recursing_forever():
    payload: list[object] = []
    payload.append(payload)

    blocks = PipelineInspector()._value_to_blocks(payload)

    assert len(blocks) == 1
    assert isinstance(blocks[0], GroupBlock)
    assert blocks[0].title == "list[list]  ×1"
    assert len(blocks[0].children) == 1

    item = blocks[0].children[0]
    assert isinstance(item, GroupBlock)
    assert item.title == "[0]"
    assert len(item.children) == 1

    nested = item.children[0]
    assert isinstance(nested, GroupBlock)
    assert nested.title == "list[list]  ×1"
    assert len(nested.children) == 1
    assert isinstance(nested.children[0], TextBlock)
    assert nested.children[0].rows == [("", "<recursive list>")]


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_html_renderer_renders_group_block_boundaries(orientation):
    html = HtmlRenderer().render(
        [
            StepView(
                label="0:Example",
                operator_config={},
                blocks=[
                    GroupBlock(
                        title="run: _Run",
                        children=[
                            GroupBlock(
                                title="stats: _Stats",
                                children=[TextBlock("kept", [("", "1")])],
                            )
                        ],
                    )
                ],
            )
        ],
        orientation=orientation,
    )

    assert html.count('<details class="insp-group" open>') == 2
    assert HtmlRenderer().initial_expanded_depth == 2
    assert html.count('</details>') == 2
    assert html.count('<summary style=') == 2
    assert "run: _Run" in html
    assert "stats: _Stats" in html
    assert "kept" in html


@pytest.mark.parametrize("depth", [0, 1, 2, 3, 4, 99])
def test_html_renderer_initial_expansion_follows_rendered_depth_including_batches(depth):
    items = [GroupBlock(f"[{i}]", [GroupBlock("Record", [
        GroupBlock("field: dict", [TextBlock("", [("value", "kept")])]),
    ])]) for i in range(7)]
    views = [StepView("depth", {}, [GroupBlock("Root", [
        GroupBlock("Nested", [GroupBlock("Deep", [])]),
        GroupBlock("list[Record]  ×7", items),
    ])])]
    original = deepcopy(views)

    html = HtmlRenderer(initial_expanded_depth=depth).render(views)

    class Disclosures(HTMLParser):
        def __init__(self):
            super().__init__()
            self.depth = 0
            self.states = []

        def handle_starttag(self, tag, attrs):
            if tag == "details":
                self.states.append((self.depth, "open" in dict(attrs)))
                self.depth += 1

        def handle_endtag(self, tag):
            if tag == "details":
                self.depth -= 1

    parser = Disclosures()
    parser.feed(html)
    assert len(parser.states) == 18
    assert max(level for level, _ in parser.states) == 3
    assert all(is_open == (level < depth) for level, is_open in parser.states)
    assert '<template class="insp-list-batch" data-count="1">' in html
    assert "kept" in html
    assert views == original


@pytest.mark.parametrize("depth", [-1, 1.5, True, "1", None])
def test_html_renderer_rejects_invalid_initial_expanded_depth(depth):
    with pytest.raises(ValueError, match="initial_expanded_depth must be a non-negative integer"):
        HtmlRenderer(initial_expanded_depth=depth)


def test_html_renderer_renders_empty_dim_group_as_open_disclosure_without_mutation():
    views = [StepView("empty", {}, [GroupBlock("metadata <&>", [], dim=True)])]
    original = deepcopy(views)

    html = HtmlRenderer().render(views)

    assert '<details class="insp-group insp-group--dim" open>' in html
    assert 'metadata &lt;&amp;&gt;</summary>' in html
    assert '<div class="insp-group-empty">empty</div>' in html
    assert views == original


def test_html_renderer_coalesces_inline_group_rows_into_one_table():
    html = HtmlRenderer().render(
        [
            StepView(
                label="0:Example",
                operator_config={},
                blocks=[
                    GroupBlock(
                        title="run: _Run",
                        children=[
                            TextBlock("", [("items", "<generator object ...>")]),
                            TextBlock("", [("kept", "0")]),
                            GroupBlock(
                                title="stats: _Stats",
                                children=[TextBlock("", [("matched_filter", "0")])],
                            ),
                        ],
                    )
                ],
            )
        ],
        orientation="vertical",
    )

    assert html.count('class="insp-inline-grid"') == 2
    assert "items" in html
    assert "kept" in html
    assert "matched_filter" in html


def test_pipeline_inspector_maps_list_of_mappings_to_group_blocks():
    blocks = PipelineInspector()._value_to_blocks([{"label": "spam"}, {"label": "ham"}])

    assert len(blocks) == 1
    assert isinstance(blocks[0], GroupBlock)
    assert blocks[0].title == "list[dict]  ×2"
    assert [child.title for child in blocks[0].children] == ["[0]", "[1]"]

    first = blocks[0].children[0]
    assert isinstance(first, GroupBlock)
    assert len(first.children) == 1
    assert isinstance(first.children[0], GroupBlock)
    assert first.children[0].title == "dict"


def test_pipeline_inspector_build_views_preserves_structured_list_items():
    result = InspectionResult(
        [
            StepSpan(
                label="0:Example",
                start_time=0.0,
                duration_s=0.01,
                output_value=[{"label": "spam"}, {"label": "ham"}],
            )
        ]
    )

    views = PipelineInspector().build_views(result)

    block = views[0].blocks[0]
    assert isinstance(block, GroupBlock)
    assert block.title == "list[dict]  ×2"
    assert block.children == [
        GroupBlock("[0]", [GroupBlock("dict", [TextBlock("", [("label", "spam")])])]),
        GroupBlock("[1]", [GroupBlock("dict", [TextBlock("", [("label", "ham")])])]),
    ]
    html = HtmlRenderer().render(views)
    assert "<summary>[0] dict</summary>" in html
    assert "<summary>[1] dict</summary>" in html
    assert "spam" in html
    assert "ham" in html


def test_pipeline_inspector_build_views_preserves_list_of_strings_with_registered_formatter():
    inspector = PipelineInspector().register_value_formatter(
        str,
        lambda value: [TextBlock("str", [("", value)])],
    )
    result = InspectionResult(
        [
            StepSpan(
                label="0:Example",
                start_time=0.0,
                duration_s=0.01,
                output_value=["hello", "world"],
            )
        ]
    )

    views = inspector.build_views(result)

    assert views[0].blocks == [GroupBlock("list[str]  ×2", [
        GroupBlock("[0]", [TextBlock("str", [("", "hello")])]),
        GroupBlock("[1]", [TextBlock("str", [("", "world")])]),
    ])]
    html = HtmlRenderer().render(views)
    assert '<details class="insp-group insp-list" open>' in html
    assert '<details class="insp-group insp-list-item"' not in html
    assert "hello" in html
    assert "world" in html


def test_pipeline_inspector_build_views_preserves_metadata_for_list_of_image_records():
    payload = [
        {
            "label": "cat",
            "score": 0.91,
            "crop": np.zeros((4, 4, 3), dtype=np.uint8),
        },
        {
            "label": "dog",
            "score": 0.87,
            "crop": np.zeros((4, 4, 3), dtype=np.uint8),
        },
    ]
    result = InspectionResult(
        [
            StepSpan(
                label="0:Example",
                start_time=0.0,
                duration_s=0.01,
                output_value=payload,
            )
        ]
    )

    views = PipelineInspector().build_views(result)

    assert len(views) == 1
    block = views[0].blocks[0]
    assert isinstance(block, GroupBlock)
    first_record = block.children[0].children[0]
    assert isinstance(first_record, GroupBlock)
    assert first_record.children[:2] == [
        TextBlock("", [("label", "cat")]),
        TextBlock("", [("score", "0.91")]),
    ]
    crop = first_record.children[2]
    assert isinstance(crop, GroupBlock)
    assert isinstance(crop.children[0], ImageBlock)
    html = HtmlRenderer().render(views)
    assert html.count('<details class="insp-group insp-list-item" open>') == 2
    assert html.count('<img ') == 2
    assert "cat" in html
    assert "dog" in html


@pytest.mark.parametrize("name", [
    "max_items_per_collection", "max_fields_per_item", "max_chars_per_field", "max_images_per_grid",
])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_html_renderer_rejects_invalid_preview_limits(name, value):
    with pytest.raises(ValueError, match=f"{name} must be a positive integer"):
        HtmlRenderer(**{name: value})


def test_html_renderer_preview_limits_are_per_instance_and_preserve_views():
    fields = [TextBlock("", [(f"field_{i}", "abcdefgh")]) for i in range(4)]
    views = [StepView("custom", {}, [GroupBlock("list[Record]  ×7", [
        GroupBlock(f"[{i}]", [GroupBlock("Record", fields)]) for i in range(7)
    ])])]
    original = deepcopy(views)
    renderer = HtmlRenderer(max_items_per_collection=2, max_fields_per_item=1, max_chars_per_field=3)

    html = renderer.render(views)

    preview, remaining = html.split('<button class="insp-list-more"', 1)
    assert "[1] Record" in preview
    assert "[2] Record" not in preview
    assert '>+5 more</button>' in remaining
    assert remaining.count('data-count="2"') == 2
    assert remaining.count('data-count="1"') == 1
    assert "field_0" in html
    assert "field_1" not in html
    assert "abc…" in html
    assert "abcdefgh" not in html
    assert "+3 more" in html

    table_html = renderer.render([StepView("table", {}, [TextBlock("table", [
        (f"row_{i}", "abcdefgh") for i in range(4)
    ])])])
    assert "row_0" in table_html
    assert "row_1" not in table_html
    assert "abc…" in table_html
    assert "+3 more" in table_html

    default_html = HtmlRenderer().render(views)
    default_preview = default_html.split('<button class="insp-list-more"', 1)[0]
    assert "[5] Record" in default_preview
    assert "field_3" in default_html
    assert "abcdefgh" in default_html
    assert views == original


def test_html_renderer_configures_image_grid_preview():
    result = InspectionResult([StepSpan(
        "images", 0.0, 0.01,
        output_value=[np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(3)],
    )])
    views = PipelineInspector().build_views(result)

    html = HtmlRenderer(max_images_per_grid=1).render(views)

    assert "showing 1 out of 3" in html
    assert html.count('<img ') == 1
    assert "showing" not in HtmlRenderer().render(views)
    assert len(views[0].blocks[0].children) == 3


@pytest.mark.parametrize("shape, count, columns", [
    ((240, 120), 8, 4),
    ((120, 240), 8, 2),
    ((120, 120), 8, 3),
    ((240, 120), 1, 1),
])
def test_html_renderer_image_grid_fits_preview_bounds_and_preserves_order(shape, count, columns):
    from ml_pipes.inspection.html_renderer import cv2

    images = [np.full((*shape, 3), i * 20, dtype=np.uint8) for i in range(count)]
    blocks = PipelineInspector()._value_to_blocks(images)
    html = HtmlRenderer().render([StepView("images", {}, blocks)])

    encoded = re.search(r'data:image/png;base64,([^"\s]+)', html)
    assert encoded is not None
    grid = cv2.imdecode(np.frombuffer(base64.b64decode(encoded.group(1)), dtype=np.uint8), cv2.IMREAD_COLOR)
    rows = (count + columns - 1) // columns
    height, width = shape
    assert grid.shape == (rows * height + 2 * (rows - 1), columns * width + 2 * (columns - 1), 3)
    for index in range(count):
        row, column = divmod(index, columns)
        assert np.all(grid[row * (height + 2), column * (width + 2)] == index * 20)
    assert "showing" not in html


def test_pipeline_inspector_preserves_images_and_renderer_limits_grid_preview():
    result = InspectionResult(
        [
            StepSpan(
                label="0:Example",
                start_time=0.0,
                duration_s=0.01,
                output_value=[np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(13)],
            )
        ]
    )

    views = PipelineInspector().build_views(result)

    assert len(views) == 1
    assert len(views[0].blocks) == 1
    block = views[0].blocks[0]
    assert isinstance(block, GroupBlock)
    assert len(block.children) == 13
    assert all(isinstance(item.children[0], ImageBlock) for item in block.children)
    html = HtmlRenderer().render(views)
    assert "ndarray  ×13  (showing 12 out of 13)" in html
    assert html.count('<img ') == 1


def test_pipeline_inspector_keeps_all_list_items_before_compaction():
    blocks = PipelineInspector()._value_to_blocks([{"label": str(i)} for i in range(13)])

    assert len(blocks) == 1
    assert isinstance(blocks[0], GroupBlock)
    assert blocks[0].title == "list[dict]  ×13"
    assert len(blocks[0].children) == 13
    assert [child.title for child in blocks[0].children[:3]] == ["[0]", "[1]", "[2]"]
    assert blocks[0].children[-1].title == "[12]"


def test_pipeline_inspector_preserves_large_list_and_renderer_limits_preview():
    result = InspectionResult(
        [
            StepSpan(
                label="0:Example",
                start_time=0.0,
                duration_s=0.01,
                output_value=[{"label": str(i)} for i in range(13)],
            )
        ]
    )

    views = PipelineInspector().build_views(result)

    assert len(views) == 1
    assert len(views[0].blocks) == 1
    block = views[0].blocks[0]
    assert isinstance(block, GroupBlock)
    assert block.title == "list[dict]  ×13"
    assert len(block.children) == 13
    assert block.children[-1].title == "[12]"
    html = HtmlRenderer().render(views)
    assert html.count('<details class="insp-group insp-list-item" open>') == 13
    assert "+7 more" in html
    preview, remaining = html.split('<button class="insp-list-more"', 1)
    assert "[6]" not in preview
    assert "<summary>[6] dict</summary>" in remaining
    assert "<summary>[12] dict</summary>" in remaining


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_html_renderer_renders_closed_list_disclosures_without_mutating_views(orientation):
    fields = [TextBlock("", [(f"field_{i}", str(i))]) for i in range(13)]
    fields[0] = TextBlock("", [("field_0", "x" * 121)])
    views = [StepView("predictions", {}, [GroupBlock("list[Prediction]  ×7", [
        GroupBlock(f"[{i}]", [GroupBlock("Prediction <&>", fields)]) for i in range(7)
    ])])]
    original = deepcopy(views)

    html = HtmlRenderer(initial_expanded_depth=1).render(views, orientation=orientation)

    class Disclosures(HTMLParser):
        def __init__(self):
            super().__init__()
            self.details = []

        def handle_starttag(self, tag, attrs):
            if tag == "details":
                self.details.append(dict(attrs))

    parser = Disclosures()
    parser.feed(html)
    assert len(parser.details) == 8
    lists = [attrs for attrs in parser.details if "insp-list" in attrs["class"].split()]
    entries = [attrs for attrs in parser.details if "insp-list-item" in attrs["class"].split()]
    assert len(lists) == 1
    assert "open" in lists[0]
    assert len(entries) == 7
    assert all("open" not in attrs and "name" not in attrs for attrs in entries)
    assert "<summary>[0] Prediction &lt;&amp;&gt;</summary>" in html
    assert "field_11" in html
    assert "field_12" not in html
    preview, remaining = html.split('<button class="insp-list-more"', 1)
    assert "[6]" not in preview
    assert "<summary>[6] Prediction &lt;&amp;&gt;</summary>" in remaining
    assert ("x" * 120) + "…" in html
    assert "x" * 121 not in html
    assert "+1 more" in html
    assert views == original


@pytest.mark.parametrize("length", [0, 6, 7, 12, 13, 19])
@pytest.mark.parametrize("item_kind", ["scalar", "structured", "mixed"])
def test_html_renderer_list_remainder_contains_all_entries(length, item_kind):
    payload = [
        {"label": f"item-{i}"} if item_kind == "structured" or (item_kind == "mixed" and i % 2)
        else f"item-{i}"
        for i in range(length)
    ]
    result = InspectionResult([StepSpan("list", 0.0, 0.01, output_value=payload)])
    views = PipelineInspector().build_views(result)
    original = deepcopy(views)

    html = HtmlRenderer().render(views)

    if length <= 6:
        assert '<button class="insp-list-more"' not in html
    else:
        preview, remaining = html.split('<button class="insp-list-more"', 1)
        assert f'data-remaining="{length - 6}"' in remaining
        assert f'>+{length - 6} more</button>' in remaining
        assert '<template class="insp-list-batch"' in remaining
        class Batches(HTMLParser):
            def __init__(self):
                super().__init__()
                self.sizes = []

            def handle_starttag(self, tag, attrs):
                if tag == "template":
                    self.sizes.append(int(dict(attrs)["data-count"]))

        batches = Batches()
        batches.feed(remaining)
        assert batches.sizes == [min(6, length - start) for start in range(6, length, 6)]
        assert 'Show fewer' not in html
        assert "item-5" in preview
        assert "item-6" not in preview
        assert "item-6" in remaining
        assert f"item-{length - 1}" in remaining
    assert views == original


def test_html_renderer_nested_list_remainders_remain_independent():
    payload = [0] * 6 + [[{"label": f"nested-{i}"} for i in range(8)]]
    result = InspectionResult([StepSpan("nested", 0.0, 0.01, output_value=payload)])

    html = PipelineInspector().render(result)

    assert html.count('<button class="insp-list-more"') == 2
    assert '>+1 more</button>' in html
    assert '>+2 more</button>' in html
    assert '<summary>[6] list[dict]  ×8</summary>' in html
    assert "nested-7" in html


def test_html_renderer_handles_mixed_items_nested_lists_and_recursive_references():
    payload = ["plain", {"text": "<script>"}, [{"score": 0.9}], []]
    payload[3].append(payload[3])
    result = InspectionResult([StepSpan("mixed", 0.0, 0.01, output_value=payload)])
    views = PipelineInspector().build_views(result)

    html = HtmlRenderer().render(views)

    assert '<div class="insp-inline-key">[0]</div>' in html
    assert '<div class="insp-inline-val">plain</div>' in html
    assert "<summary>[1] dict</summary>" in html
    assert "&lt;script&gt;" in html
    assert "<script>" not in html.split('<div class="insp-container', 1)[1]
    assert "<summary>[2] list[dict]  ×1</summary>" in html
    assert "score" in html
    assert "&lt;recursive list&gt;" in html


@pytest.mark.parametrize("title", ["custom table", ""])
def test_html_renderer_limits_rows_in_direct_text_blocks(title):
    block = TextBlock(title, [(f"field_{i}", "y" * 121) for i in range(13)])
    view = StepView("custom", {}, [GroupBlock("container", [block])])
    original = deepcopy(view)

    html = HtmlRenderer().render([view])

    assert "field_11" in html
    assert "field_12" not in html
    assert "+1 more" in html
    assert ("y" * 120) + "…" in html
    assert "y" * 121 not in html
    assert view == original


def test_pipeline_inspector_preserves_deep_pydantic_content_for_custom_renderers():
    inspector = PipelineInspector().register_value_formatter(_PydanticBaseModel, pydantic_model_formatter())
    payload = [{f"field_{i}": "z" * 121 for i in range(13)} for _ in range(13)]
    for _ in range(8):
        payload = {"nested": payload}
    result = InspectionResult([StepSpan("response", 0.0, 0.01, output_value=_PydanticV2Model("ok", payload))])
    views = inspector.build_views(result)

    # A renderer can traverse the complete tree independently of HTML policy.
    class FullRenderer:
        def render(self, views, orientation="horizontal"):
            block = views[0].blocks[0].children[1]
            for _ in range(8):
                block = block.children[0]
            assert len(block.children) == 13
            last_record = block.children[-1].children[0]
            assert len(last_record.children) == 13
            return last_record.children[-1].rows[0][1]

    assert FullRenderer().render(views) == "z" * 121
    html = HtmlRenderer().render(views)
    assert "+7 more" in html
    assert "+1 more" in html


@pytest.mark.parametrize("count", [2, 13])
def test_pipeline_inspector_carries_grid_from_complete_image_list(count):
    source = [np.full((2, 3, 3), index, dtype=np.uint8) for index in range(count)]
    result = InspectionResult([
        StepSpan("images", 0.0, 0.01, output_value=source),
        StepSpan("text", 0.01, 0.01, output_value="done"),
    ])

    views = PipelineInspector().build_views(result)

    assert isinstance(views[0].blocks[0], GroupBlock)
    assert len(views[0].blocks[0].children) == count
    assert np.array_equal(views[0].blocks[0].children[-1].children[0].array, source[-1])
    carried = views[1].blocks[0]
    assert isinstance(carried, ImageBlock)
    assert carried.dim
    for index in range(min(count, 12)):
        assert np.count_nonzero(np.all(carried.array == index, axis=-1)) == 6
    if count > 12:
        assert not np.any(np.all(carried.array == 12, axis=-1))
    html = HtmlRenderer().render(views)
    assert f"ndarray  ×{count}" in html
    assert "↑ previous" in html
    assert html.count('<img ') == 2
    images = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
    assert images[0] == images[1]


def test_view_blocks_and_steps_expose_summary_text():
    dict_block = TextBlock("dict", [("label", "spam"), ("msg", "hello"), ("lang", "en"), ("skip", "x")])
    group_block = GroupBlock(
        "packet",
        [
            TextBlock("", [("label", "spam")]),
            TextBlock("", [("score", "0.9")]),
            TextBlock("", [("keep", "yes")]),
        ],
    )
    step = StepView(label="0:Example", operator_config={}, blocks=[dict_block, group_block])
    error_step = StepView(label="1:Error", operator_config={}, blocks=[], error=True)

    assert dict_block.summary() == "dict  label spam  |  msg hello  |  lang en"
    assert group_block.summary() == "packet  label spam  |  score 0.9  |  +1 more"
    assert step.summary() == "dict  label spam  |  msg hello  |  lang en  |  packet  label spam  |  score 0.9  |  +1 more"
    assert error_step.summary() == "[ERROR]"


def test_html_renderer_renders_top_level_leaf_text_block_as_single_inline_row():
    html = HtmlRenderer().render(
        [
            StepView(
                label="0:Example",
                operator_config={},
                blocks=[TextBlock("str", [("", "<generator object ...>")])],
            )
        ],
        orientation="vertical",
    )

    assert html.count('class="insp-inline-grid"') == 1
    assert "str" in html
    assert "&lt;generator object ...&gt;" in html


def test_pipeline_inspector_register_value_formatter_overrides_value_rendering():
    class _Packet:
        def __init__(self, label: str) -> None:
            self.label = label

    inspector = PipelineInspector().register_value_formatter(
        value_type=_Packet,
        formatter=lambda value: [TextBlock("packet", [("label", value.label)])],
    )

    blocks = inspector._value_to_blocks(_Packet("spam"))

    assert blocks == [TextBlock("packet", [("label", "spam")])]


def test_formatter_registry_uses_parent_value_formatter_when_local_registry_has_none():
    class _Packet:
        def __init__(self, label: str) -> None:
            self.label = label

    parent = FormatterRegistry()
    parent.register_value_formatter(
        _Packet,
        lambda value: [TextBlock("packet", [("label", value.label)])],
    )
    child = FormatterRegistry(parent=parent)

    formatter = child.find_value_formatter(_Packet)

    assert formatter is not None
    assert formatter(_Packet("spam")) == [TextBlock("packet", [("label", "spam")])]


def test_formatter_registry_prefers_exact_parent_value_formatter_before_local_subclass_formatter():
    class _PacketBase:
        def __init__(self, label: str) -> None:
            self.label = label

    class _Packet(_PacketBase):
        pass

    parent = FormatterRegistry()
    parent.register_value_formatter(
        _Packet,
        lambda value: [TextBlock("packet", [("label", value.label)])],
    )
    child = FormatterRegistry(parent=parent)
    child.register_value_formatter(
        _PacketBase,
        lambda value: [TextBlock("base", [("label", value.label)])],
    )

    formatter = child.find_value_formatter(_Packet)

    assert formatter is not None
    assert formatter(_Packet("spam")) == [TextBlock("packet", [("label", "spam")])]


def test_formatter_registry_prefers_more_specific_parent_value_formatter_before_local_object_fallback():
    class _PacketBase:
        def __init__(self, label: str) -> None:
            self.label = label

    class _Packet(_PacketBase):
        pass

    parent = FormatterRegistry()
    parent.register_value_formatter(
        _PacketBase,
        lambda value: [TextBlock("base", [("label", value.label)])],
    )
    child = FormatterRegistry(parent=parent)
    child.register_value_formatter(
        object,
        lambda value: [TextBlock("fallback", [("label", type(value).__name__)])],
    )

    formatter = child.find_value_formatter(_Packet)

    assert formatter is not None
    assert formatter(_Packet("spam")) == [TextBlock("base", [("label", "spam")])]


def test_pipeline_inspector_register_step_formatter_overrides_step_rendering():
    class _PacketOp:
        pass

    inspector = PipelineInspector().register_step_formatter(
        _PacketOp,
        lambda span, _last_image: (
            StepView(
                label=span.label,
                operator_config={"source": "custom"},
                blocks=[TextBlock("packet", [("label", str(span.output_value))])],
            ),
            None,
        ),
    )
    result = InspectionResult(
        [
            StepSpan(
                label="0:PacketOp",
                start_time=0.0,
                duration_s=0.01,
                output_value="spam",
                operator_type=_PacketOp,
            )
        ]
    )

    views = inspector.build_views(result)

    assert len(views) == 1
    assert views[0].operator_config == {"source": "custom"}
    assert views[0].blocks == [TextBlock("packet", [("label", "spam")])]


def test_formatter_registry_prefers_exact_parent_step_formatter_before_local_subclass_formatter():
    class _PacketOpBase:
        pass

    class _PacketOp(_PacketOpBase):
        pass

    parent = FormatterRegistry()
    parent.register_step_formatter(
        _PacketOp,
        lambda span, last_image: (
            StepView(
                label=span.label,
                operator_config={"source": "exact"},
                blocks=[TextBlock("packet", [("label", str(span.output_value))])],
            ),
            last_image,
        ),
    )
    child = FormatterRegistry(parent=parent)
    child.register_step_formatter(
        _PacketOpBase,
        lambda span, last_image: (
            StepView(
                label=span.label,
                operator_config={"source": "base"},
                blocks=[TextBlock("packet", [("label", str(span.output_value))])],
            ),
            last_image,
        ),
    )

    formatter = child.find_step_formatter(_PacketOp)

    assert formatter is not None
    view, last_image = formatter(
        StepSpan(
            label="0:PacketOp",
            start_time=0.0,
            duration_s=0.01,
            output_value="spam",
            operator_type=_PacketOp,
        ),
        None,
    )
    assert view.operator_config == {"source": "exact"}
    assert view.blocks == [TextBlock("packet", [("label", "spam")])]
    assert last_image is None


def test_formatter_registry_prefers_more_specific_parent_step_formatter_before_local_object_fallback():
    class _PacketOpBase:
        pass

    class _PacketOp(_PacketOpBase):
        pass

    parent = FormatterRegistry()
    parent.register_step_formatter(
        _PacketOpBase,
        lambda span, last_image: (
            StepView(
                label=span.label,
                operator_config={"source": "base"},
                blocks=[TextBlock("packet", [("label", str(span.output_value))])],
            ),
            last_image,
        ),
    )
    child = FormatterRegistry(parent=parent)
    child.register_step_formatter(
        object,
        lambda span, last_image: (
            StepView(
                label=span.label,
                operator_config={"source": "fallback"},
                blocks=[TextBlock("packet", [("label", str(span.output_value))])],
            ),
            last_image,
        ),
    )

    formatter = child.find_step_formatter(_PacketOp)

    assert formatter is not None
    view, last_image = formatter(
        StepSpan(
            label="0:PacketOp",
            start_time=0.0,
            duration_s=0.01,
            output_value="spam",
            operator_type=_PacketOp,
        ),
        None,
    )
    assert view.operator_config == {"source": "base"}
    assert view.blocks == [TextBlock("packet", [("label", "spam")])]
    assert last_image is None
