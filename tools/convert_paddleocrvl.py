"""Conversion helper for PaddleOCR-VL -> Paddle Lite (model_dir -> .nb)

This script provides a guided wrapper for calling the `paddle2lite` conversion
tool and for applying quantization. On many systems `paddle2lite` is provided
as a CLI with Paddle installation or as a separate binary. Adjust paths to
match your environment on the RDK X5 build host.

Usage (host with Paddle installed):
  python tools/convert_paddleocrvl.py --model_dir /path/to/paddle_ocr_model --output_dir /out/dir --quantize int8

NOTE: This script invokes the `paddle2lite` CLI via subprocess. On some
installations you may instead invoke a Python API or a docker image that has
the tool installed.
"""
import argparse
import subprocess
import os
import sys


def run_conversion(model_dir: str, output_dir: str, quantize: str = None):
    os.makedirs(output_dir, exist_ok=True)

    # Compose paddle2lite CLI args (example). Check your paddle2lite version for exact flags.
    cmd = [
        "paddle2lite",
        "--model_dir",
        model_dir,
        "--optimize_out",
        os.path.join(output_dir, "model"),
    ]

    if quantize:
        # supported: "int8", "fp16" depending on target toolchain
        cmd += ["--quantize_type", quantize]

    print("Running:", " ".join(cmd))
    try:
        subprocess.check_call(cmd)
        print("Conversion finished. Output in:", output_dir)
    except subprocess.CalledProcessError as e:
        print("Conversion failed:", e)
        sys.exit(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--quantize", choices=["int8", "fp16", "none"], default=None)
    args = p.parse_args()

    q = None if args.quantize in (None, "none") else args.quantize
    run_conversion(args.model_dir, args.output_dir, q)


if __name__ == "__main__":
    main()
