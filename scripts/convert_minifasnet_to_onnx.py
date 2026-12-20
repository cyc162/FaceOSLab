#!/usr/bin/env python
"""
Export the supplied MiniFASNetV2 checkpoint to ONNX using the official
Silent-Face-Anti-Spoofing model definition.

This script intentionally refuses to invent an architecture. It imports
MiniFASNetV2 from the official repository and strict-loads the checkpoint.
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn


def load_checkpoint(path: Path):
    try:
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        raise RuntimeError("PyTorch with weights_only support is required.")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a state_dict, got {type(checkpoint)}")

    cleaned = OrderedDict()
    for key, value in checkpoint.items():
        new_key = key[7:] if key.startswith("module.") else key
        cleaned[new_key] = value

    if "prob.weight" not in cleaned:
        raise RuntimeError("Missing prob.weight; this does not look like the expected MiniFASNetV2 checkpoint.")
    if tuple(cleaned["prob.weight"].shape) != (3, 128):
        raise RuntimeError(f"Unexpected classifier shape: {tuple(cleaned['prob.weight'].shape)}")
    if "conv_6_dw.conv.weight" not in cleaned or tuple(cleaned["conv_6_dw.conv.weight"].shape[-2:]) != (5, 5):
        raise RuntimeError("Expected MiniFASNetV2 5x5 conv6 depthwise kernel was not found.")
    return cleaned


def create_model(repo: Path):
    sys.path.insert(0, str(repo))
    try:
        from src.model_lib.MiniFASNet import MiniFASNetV2
    except Exception as exc:
        raise RuntimeError(
            "Cannot import src.model_lib.MiniFASNet.MiniFASNetV2. "
            "Set --repo to the root of the official Silent-Face-Anti-Spoofing checkout."
        ) from exc

    signature = inspect.signature(MiniFASNetV2)
    values = {
        "embedding_size": 128,
        "conv6_kernel": (5, 5),
        "num_classes": 3,
        "img_channel": 3,
    }
    kwargs = {}
    for name, parameter in signature.parameters.items():
        if name == "self" or parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if name in values:
            kwargs[name] = values[name]
        elif parameter.default is inspect.Parameter.empty:
            raise RuntimeError(
                f"MiniFASNetV2 constructor requires unsupported argument '{name}'. "
                "Review the official model definition; do not guess its value."
            )
    return MiniFASNetV2(**kwargs)


class ExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        output = self.model(x)
        if isinstance(output, (tuple, list)):
            output = output[0]
        if isinstance(output, dict):
            raise RuntimeError("Model returned a dict; inspect official forward() and select the logits explicitly.")
        return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="Official Silent-Face-Anti-Spoofing repository root")
    parser.add_argument(
        "--checkpoint",
        default=str(Path(__file__).resolve().parents[1] / "incoming_models" / "2.7_80x80_MiniFASNetV2.pth"),
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[1] / "incoming_models" / "minifasnet_v2.onnx"),
    )
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_path = Path(args.output).resolve()
    if not (repo / "src" / "model_lib" / "MiniFASNet.py").is_file():
        raise FileNotFoundError(f"Official model source not found under: {repo}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    state = load_checkpoint(checkpoint_path)
    model = create_model(repo)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Strict load mismatch: {incompatible}")
    model.eval()

    wrapper = ExportWrapper(model).eval()
    dummy = torch.zeros(1, 3, 80, 80, dtype=torch.float32)
    with torch.no_grad():
        sample_output = wrapper(dummy)
    if not isinstance(sample_output, torch.Tensor):
        raise TypeError(f"Unexpected output type: {type(sample_output)}")
    if sample_output.ndim != 2 or sample_output.shape[1] != 3:
        raise RuntimeError(f"Expected output [batch,3], got {tuple(sample_output.shape)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=12,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, dummy, str(output_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(output_path), **export_kwargs)

    try:
        import onnx
        graph = onnx.load(str(output_path))
        onnx.checker.check_model(graph)
    except ImportError as exc:
        output_path.unlink(missing_ok=True)
        raise RuntimeError("Python package 'onnx' is required. Install it before exporting.") from exc

    print(f"Exported: {output_path}")
    print(f"Input: float32 [batch,3,80,80]")
    print(f"Output: float32 [batch,3] (logits; class index mapping is NOT inferred here)")
    print("Next: compare PyTorch and ONNX Runtime outputs, then verify preprocessing and class order from the official repo.")
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        print("ONNX Runtime input:", session.get_inputs()[0].name, session.get_inputs()[0].shape)
        print("ONNX Runtime output:", session.get_outputs()[0].name, session.get_outputs()[0].shape)
        import numpy as np
        rng = np.random.default_rng(42)
        for sample in (np.zeros((1, 3, 80, 80), dtype=np.float32), rng.uniform(0, 255, (1, 3, 80, 80)).astype(np.float32)):
            with torch.no_grad():
                expected = wrapper(torch.from_numpy(sample)).cpu().numpy()
            actual = session.run(None, {session.get_inputs()[0].name: sample})[0]
            if not np.isfinite(expected).all() or not np.isfinite(actual).all():
                raise RuntimeError("Non-finite output during parity test")
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
            print("PyTorch / ONNX max absolute difference:", float(np.max(np.abs(actual - expected))))
        print("PASS: PyTorch and ONNX Runtime parity on two synthetic inputs.")
    except ImportError:
        print("onnxruntime not installed; skipped local ORT smoke test.")


if __name__ == "__main__":
    main()
