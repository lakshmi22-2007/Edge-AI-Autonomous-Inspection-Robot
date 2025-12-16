"""Conversion helper for ERNIE model -> ONNX / TorchScript and guidance for edge runtimes.

This script demonstrates exporting a PyTorch `ernie`/transformers model to ONNX and
saving a TorchScript trace. Adapt model loading to your fine-tuned checkpoint.

Usage examples:
  python tools/convert_ernie.py --model_name_or_path ./ernie_finetuned --output_dir ./out

Requirements: `transformers`, `torch` on the build host.
"""
import argparse
import os
import torch
from transformers import AutoModel, AutoTokenizer


def export_torchscript(model_name: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    model = AutoModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model.eval()
    # Create a sample input for tracing (adjust sequence length as needed)
    sample = tokenizer("Test input for tracing", return_tensors="pt")

    # Trace or script
    try:
        traced = torch.jit.trace(model, (sample["input_ids"],))
        traced.save(os.path.join(output_dir, "model_ts.pt"))
        print("Saved TorchScript model to:", output_dir)
    except Exception as e:
        print("TorchScript export failed:", e)


def export_onnx(model_name: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    model = AutoModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model.eval()

    sample = tokenizer("This is a sample", return_tensors="pt")

    input_names = ["input_ids"]
    output_names = ["output"]
    dynamic_axes = {"input_ids": {0: "batch", 1: "seq"}, "output": {0: "batch", 1: "seq"}}

    onnx_path = os.path.join(output_dir, "model.onnx")
    try:
        torch.onnx.export(
            model,
            (sample["input_ids"],),
            onnx_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=13,
        )
        print("Saved ONNX model to:", onnx_path)
    except Exception as e:
        print("ONNX export failed:", e)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", required=True)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    export_torchscript(args.model_name_or_path, args.output_dir)
    export_onnx(args.model_name_or_path, args.output_dir)


if __name__ == "__main__":
    main()
