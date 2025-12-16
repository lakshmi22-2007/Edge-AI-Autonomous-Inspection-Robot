# Deployment Notes for RDK X5 (Paddle Lite / ERNIE)

This file summarizes high-level steps to prepare models and package for the D-Robotics RDK X5 edge device.

1) PaddleOCR-VL on RDK X5:
 - Use PaddleOCR-VL-0.9B and convert model to Paddle Lite format (optimize, quantize to INT8/FP16 if supported).
 - Test inference latency on-device and profile CPU/NPU usage.
 - Replace the inference stub in `src/ocr_inference.py` with the Paddle Lite C++/Python wrapper provided for the RDK X5 runtime.

2) ERNIE model:
 - Fine-tune a compact ERNIE-4.5 variant for rule-checking and reasoning.
 - Export the model to an efficient runtime (ONNX / TorchScript / Paddle Inference) supported by the edge runtime stack you choose.
 - If model size is still too large, distill/prune to a smaller backbone.

3) Packaging & Deployment:
 - Create a runtime package/virtualenv on the device or container image including necessary native libs.
 - Ensure camera drivers and RDK X5 SDK are callable from the runtime.
 - Provide a supervised start script and a watchdog to restart on failure.
