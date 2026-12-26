# Inspection

Inspection runs a pipeline once and captures step timings, buffer sizes, and
output snapshots. Use [tracing](tracing.md) for ongoing monitoring of timings
and failures.

## Quick Example

> [!NOTE]
> `Pipeline.inspect()` captures results without extra dependencies. To view or
> render them, install the `inspection` extra with the package chain you use,
> for example `ml-pipes[inspection,onnx,vision]`. Package modules register
> their specialized formatters when you import them.

Inspect a YOLOv8-style pipeline in the same way you run it: call `inspect()`
with the pipeline input, then view the captured result.

```python
from pathlib import Path

from ml_pipes.core import Pipeline
from ml_pipes.inspection import PipelineInspector
from ml_pipes.standard import Recall, Store
from ml_pipes.vision import Decode, DrawBoxes, LoadFile, SaveImage

pipeline = Pipeline(
    [
        LoadFile(),
        Decode(),
        Store("source_image"),
        # ... YOLOv8 preprocessing, inference, and postprocessing ...
        Recall("source_image", prepend=True),
        DrawBoxes(),
        SaveImage(Path("annotated.jpg"), at=0),
    ]
)

result = pipeline.inspect(<PATH/TO/IMAGE>)
PipelineInspector().show(result)
```

For a complete runnable inspection example, see
[`examples/run_inspect.py`](https://github.com/trained-by-humans/ml-pipes/blob/main/examples/run_inspect.py).

![Inspection report overview](https://raw.githubusercontent.com/trained-by-humans/ml-pipes/main/.github/assets/yolo8_tiled_inspection_overview.png)

## When Inspection Is Useful

Use inspection when you want to:

- understand how the pipeline mutates data at each boundary
- measure the memory footprint of a pipeline invocation
- identify the stage at which an unwanted change was introduced or the result
  began to drift from expectations
- double-check important stages to make sure they are working as expected
- share the awesome pipeline you have built with others

## Viewing An Inspection Result

`PipelineInspector.show()` displays the built-in HTML report inline in Jupyter
when available; otherwise it opens a browser report. Use it for an immediate,
interactive look at the result.

```python
from ml_pipes.inspection import PipelineInspector

PipelineInspector().show(result, orientation="horizontal")
```

The report presents key information at a glance. Expand collections or objects
to explore their contents, and click `+x more` to reveal more entries.

### Save And Load A Captured Run

`InspectionResult` is captured data, separate from presentation. Persist it
when you want to inspect a run later or render it in a different environment.

```python
from ml_pipes.inspection import InspectionResult

# Save result
result.dump("inspection.pkl")

# Load and show result
saved_result = InspectionResult.load("inspection.pkl")
PipelineInspector().show(saved_result)
```

> [!CAUTION]
> Inspection results are serialized with Python pickle. Load only inspection
> files from sources you trust.

## What Inspection Captures

Inspection builds on the step information recorded by tracing. It snapshots
each successful step's output so you can see what passed through the pipeline.
Region output snapshots appear at the closing boundary.

> [!TIP]
> Inspection also captures the pipeline input. Pass `capture_input=False` to
> omit the initial input snapshot.

Inspection also measures the size of live data buffers at each step boundary
in bytes. If a measurement is unavailable, inspection still captures the step's
output.

| Measurement | What it represents |
|---|---|
| Output | Buffers in the value the step returns |
| Context | Buffers kept in context for the next step |
| Total | Unique buffers held by the step's input, output, and context at the handoff, including buffers still held by the incoming context |

For example, if a step returns an image and stores that same image in context,
the image contributes once to the total. Read the measurements through each
step's `memory_footprint` in `result.spans`. For process-wide memory, see
[Process resources](tracing.md#process-resources).

In the combined child trace for `PerItem`, `LazyPerItem`, or `Scatter`, each
step shows the average across items with a measurement for that step.

> [!CAUTION]
> Inspection describes iterators without consuming them. An unconsumed lazy
> region shows only its outer handoff. If a later step materializes the items,
> inspection captures and measures them there. See [Pending Spans](tracing.md#pending-spans).

## How Inspection Works

As mentioned previously `Pipeline.inspect(value)` works by tracing one pipeline execution.
`PipelineInspector` coordinates the following components to turn pipeline traces into a report:

- **Formatters** translate captured values into output blocks.
- **`PipelineInspector`** assembles the blocks into `StepView` trees, preserving
  all formatted fields, list entries, text, and nesting.
- **Renderers** turn those views into a presentation, such as the built-in HTML
  report. They control display limits and expansion; the HTML renderer does not
  modify the supplied views.

The inspection data flows end to end:

```text
[input] -> Pipeline.inspect() -> [InspectionResult] -> PipelineInspector.build_views() -> [list[StepView]] -> Renderer.render() -> [HTML report]
```

> [!CAUTION]
> Inspection runs the complete pipeline and retains a snapshot of every step
> output. It therefore adds execution work and can consume substantial memory,
> especially for large images, tensors, batches, or nested regions. Use it for
> focused debugging and representative inputs rather than memory-sensitive or
> high-throughput production paths.

## Renderers

Renderers turn formatted `StepView` trees into reports. They control layout and
presentation, allowing the same inspection data to be displayed in different
formats or environments.

### Built-In HTML Renderer

The built-in `HtmlRenderer` produces a self-contained browser report. The
default `PipelineInspector` uses it for `render()`, `save()`, and `show()`.

`HtmlRenderer` accepts configuration per instance:

- `max_images_per_grid`: images shown per grid.
- `max_items_per_collection`: list or tuple entries shown initially and added with each `+x more` click.
- `max_fields_per_item`: group children and key/value rows shown at each nesting level.
- `max_chars_per_field`: characters shown per field value.
- `initial_expanded_depth`: nesting levels that start expanded.

Renderers receive the complete formatted blocks.

```python
inspector = PipelineInspector()

html = inspector.render(result, orientation="horizontal")
inspector.save(result, "inspection.html", orientation="horizontal")
```

The built-in `save()` methods add a `noindex` directive to the saved document
by default. Readers can still open the report from a direct link, and search
engines must be able to fetch the file to read the directive.

To leave indexing to your site's policy, pass `indexable=True` to either
`PipelineInspector.save()` or `HtmlRenderer.save()`.

```python
inspector.save(result, "report.html", indexable=True)
```

To customize the previews, render the views with a configured instance:

```python
from ml_pipes.inspection import HtmlRenderer

renderer = HtmlRenderer(max_items_per_collection=10, max_chars_per_field=200)
html = renderer.render(inspector.build_views(result))
```

### Adding Custom Renderers

For a different presentation, call `inspector.build_views(result)` and pass the
resulting `StepView` tree to an implementation of the `Renderer` protocol.

```python
from ml_pipes.inspection import Orientation, Renderer, StepView


class MyCustomRenderer(Renderer):
    def render(self, views: list[StepView], orientation: Orientation = "horizontal") -> str:
        return ...

views = inspector.build_views(result)
report = MyCustomRenderer().render(views)
```

## Formatters

Formatters translate captured values and operator steps into the output blocks
that renderers present. Value formatters describe values by type, while step
formatters can provide a specialized view for a particular operator.

Out of the box, inspection can render:

- primitive and otherwise unformatted values as text
- structured tuples and lists as indexed groups; primitive tuples as compact text
- mappings and dataclasses as named groups
- Pydantic v1 and v2 models as groups of their declared public fields when
  Pydantic is installed
- nested structures, with recursive-reference protection; renderers control
  preview compaction

### Built-In Formatters

Core adds specialized formatting for:

- `bytes`, rendered with a size summary
- NumPy arrays, rendered with shape and dtype; three-channel HWC `uint8`
  arrays also receive an RGB image preview by default
- region operators, rendered with a region execution summary

Package modules add formatters for their own value types when imported. For
example, Vision renders `ImagePayload` using its explicit colour-space and
layout metadata.

### Adding Custom Formatters

Register a value formatter on a `PipelineInspector` instance to control how a
value type is represented in that inspector's output. The registration does
not change the pipeline or the captured `InspectionResult`.

```python
from ml_pipes.inspection import PipelineInspector, TextBlock

# Format values by type.
inspector = PipelineInspector().register_value_formatter(
    str,
    lambda value: [TextBlock("str", [("", value)])],
)
# Format a complete operator step.
inspector.register_step_formatter(MyOperator, format_my_operator_step)
```

> [!IMPORTANT]
> Registering a formatter for the same type twice raises an error by default.
> Set `override=True` only when you intentionally want to replace that
> inspector's existing formatter.

### Pydantic Models

When Pydantic is installed, inspection automatically registers a generic
formatter for `pydantic.BaseModel`. It renders declared model fields using the
v2 `model_fields` or v1 `__fields__` API; private attributes, extras, computed
fields, aliases, and arbitrary properties are not included. Register a
formatter for a concrete response type when a concise domain-specific summary
is more useful.

`pydantic_model_formatter()` creates the generic structural formatter. It
processes every declared field and nested value, while always detecting
recursive references. Nesting traversal is unrestricted; the HTML renderer
controls how the resulting blocks are displayed:

```python
from pydantic import BaseModel

from ml_pipes.inspection import PipelineInspector, pydantic_model_formatter

inspector = PipelineInspector().register_value_formatter(
    BaseModel,
    pydantic_model_formatter(),
)
```

If a captured Pydantic model is encountered while Pydantic itself is
unavailable, inspection emits `InspectionWarning` once for that model type and
uses the normal text representation instead.

### Raw Image Arrays

To make reports easier to scan, inspection detects image-like outputs and
renders an image preview. Raw arrays can have image-shaped dimensions while
lacking the information needed to interpret them safely, such as channel order
or color space. Register an explicit convention when your application uses raw
image arrays.

By default, inspection recognizes an HWC `uint8` array with three channels and
interprets its channels as RGB. If your raw images use OpenCV's BGR convention,
replace the ndarray formatter on the inspector with a BGR configuration:

```python
import numpy as np
from ml_pipes.inspection import PipelineInspector, ndarray_image_formatter

inspector = PipelineInspector().register_value_formatter(
    np.ndarray,
    ndarray_image_formatter(default_color_space="BGR"),
)
```

The formatter supports `"RGB"` and `"BGR"`. Keep the built-in formatter, or
register `ndarray_image_formatter(default_color_space="RGB")`, when RGB is
your application's default; use the BGR configuration above when it differs.

> [!NOTE]
> Prefer `ImagePayload` from the Vision package for image boundaries. It keeps
> the image array together with explicit colour-space and layout metadata, so
> inspection can render it accurately without this override.
