"""
Trace YOLOv8 pipeline execution on a sample image.

Attaches a `TraceCollector` and prints both a single invocation trace and an
aggregate summary across repeated runs.

Run from the repo root:
    python examples/run_yolo8_tracing.py
    python examples/run_yolo8_tracing.py --input path/to/photo.jpg
    python examples/run_yolo8_tracing.py --model-path path/to/model.onnx --runs 10
    python examples/run_yolo8_tracing.py --process-memory
"""
from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

from common import (
    ASSETS_DIR,
    COCO_CLASSES,
    COCO_IMAGE_NAME,
    COCO_IMAGE_URL,
    build_output_path,
    decode,
    resolve_input_path,
    resolve_model_path,
    visualize_detections_and_store,
)
from run_yolo8_onnx import BUNDLED_MODEL_PATH, yolo8_inference_pipeline
from ml_pipes.collectors import (
    AggregateCollector,
    PrintCollector,
    ResourceCollector,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", type=Path, default=None, help="Path to a local ONNX model. Defaults to the bundled YOLOv8n model in the assets directory.")
    parser.add_argument("--input", type=Path, default=None, help="Input image path. Defaults to the sample COCO image.")
    parser.add_argument("--output", type=Path, default=None, help="Output image path. Defaults to a file under the assets directory.")
    parser.add_argument("--runs", type=int, default=5, help="Number of inference runs for aggregate stats.")
    parser.add_argument("--process-memory", action="store_true", help="Sample RSS, CPU time, and thread count during the detailed trace (requires psutil).")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model_path, BUNDLED_MODEL_PATH)
    image_path = resolve_input_path(args.input, ASSETS_DIR / COCO_IMAGE_NAME, COCO_IMAGE_URL)
    output_path = args.output or build_output_path(ASSETS_DIR, image_path.name, model_path.name)

    infer_pipe = yolo8_inference_pipeline(model_path)
    pipeline = decode() + infer_pipe + visualize_detections_and_store(output_path, COCO_CLASSES)
    pipeline.validate()
    pipeline.describe()

    # --- single detailed trace (warm-up run) ---
    print("\n=== Single invocation trace (warm-up run) ===\n")
    with ExitStack() as stack:
        collector = stack.enter_context(ResourceCollector()) if args.process_memory else PrintCollector()
        pipeline.set_tracing(collector)
        stack.callback(pipeline.set_tracing, None)
        pipeline(image_path)
        if isinstance(collector, ResourceCollector) and collector.last_report is not None:
            print(collector.last_report)

    # --- aggregate over N runs ---
    print(f"\n=== Aggregate over {args.runs} runs ===\n")
    agg = AggregateCollector()
    pipeline.set_tracing(agg)
    for _ in range(args.runs):
        pipeline(image_path)
    pipeline.set_tracing(None)
    agg.print_summary()

    print(f"\nAnnotated image saved to: {output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
