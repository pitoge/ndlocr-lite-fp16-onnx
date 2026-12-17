#!/usr/bin/env python3
"""Convert ONNX float32 initializers to float16 storage plus explicit Cast nodes.

The graph still computes in float32: every converted weight is cast back to
float32 before its original consumer. This reduces distribution size without
running inference in float16. The conversion is deterministic with the pinned
Python package versions below.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MIN_ELEMENTS = 128


def convert(src: Path, dst: Path, min_elements: int = MIN_ELEMENTS) -> tuple[int, int, int]:
    model = onnx.load(src)
    graph = model.graph
    used = {input_name for node in graph.node for input_name in node.input}
    replacements: list[tuple[onnx.TensorProto, onnx.TensorProto]] = []
    casts: list[onnx.NodeProto] = []

    for initializer in list(graph.initializer):
        if initializer.data_type != TensorProto.FLOAT or initializer.name not in used:
            continue
        array = numpy_helper.to_array(initializer)
        if array.dtype != np.float32 or array.size < min_elements or not np.isfinite(array).all():
            continue

        storage_name = f"{initializer.name}__fp16_storage"
        storage = numpy_helper.from_array(array.astype(np.float16), storage_name)
        cast = helper.make_node(
            "Cast",
            inputs=[storage_name],
            outputs=[initializer.name],
            name=f"cast_fp16_storage__{initializer.name}",
            to=TensorProto.FLOAT,
        )
        replacements.append((initializer, storage))
        casts.append(cast)

    if not replacements:
        raise RuntimeError(f"no convertible float32 initializers in {src}")

    replaced_names = {initializer.name for initializer, _ in replacements}
    kept = [initializer for initializer in graph.initializer if initializer.name not in replaced_names]
    graph.ClearField("initializer")
    graph.initializer.extend(kept + [storage for _, storage in replacements])

    original_nodes = list(graph.node)
    graph.ClearField("node")
    graph.node.extend(casts + original_nodes)

    onnx.checker.check_model(model)
    onnx.save(model, dst)
    return len(replacements), os.path.getsize(src), os.path.getsize(dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="input ONNX file or directory")
    parser.add_argument("output", type=Path, help="output ONNX file or directory")
    parser.add_argument("--min-elements", type=int, default=MIN_ELEMENTS)
    args = parser.parse_args()

    if args.input.is_dir():
        args.output.mkdir(parents=True, exist_ok=True)
        inputs = sorted(args.input.glob("*.onnx"))
        if not inputs:
            raise SystemExit(f"no .onnx files in {args.input}")
        for src in inputs:
            dst = args.output / src.name
            count, before, after = convert(src, dst, args.min_elements)
            print(f"{src.name}: {count} initializers, {before} -> {after} bytes")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        count, before, after = convert(args.input, args.output, args.min_elements)
        print(f"{args.input.name}: {count} initializers, {before} -> {after} bytes")


if __name__ == "__main__":
    main()
