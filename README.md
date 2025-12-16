Edge-AI Autonomous Inspection Robot (RDK X5)

Project Idea: Edge-AI Autonomous Inspection Robot for Industrial Safety

This repository provides a scaffold for an edge-first autonomous inspection robot using the D-Robotics RDK X5. It demonstrates a local pipeline where images captured by the robot are processed by a PaddleOCR-VL-based OCR module and a fine-tuned ERNIE-based reasoner to trigger alerts and generate reports.

This scaffold contains simulation-ready Python stubs and integration points for:
- Vision: `src/ocr_inference.py` (PaddleOCR-VL / Paddle Lite integration point)
- Reasoning: `src/ernie_reasoner.py` (ERNIE-based rule-checking stub)
- Robot control / I/O: `src/robot_controller.py` (RDK X5 SDK hooks)
- Orchestration: `src/main.py` (pipeline runner)
- Config: `config.yaml` (waypoints & safety rules)

Quick start (local simulation):

1. Create and activate a Python venv (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Edit `config.yaml` to list inspection points and safety rules.

3. Place sample images in `data/` named like `point_1.jpg` and run:

```powershell
python -m src.main
```

Notes for RDK X5 edge deployment:
- Replace the `PaddleOCRVL` stub in `src/ocr_inference.py` with a Paddle Lite runtime integration and a quantized/compiled PaddleOCR-VL-0.9B model.
- Replace the `ERNIEReasoner` stub with your optimized, fine-tuned ERNIE-4.5 binary or a small local runtime (use model pruning/quantization as needed).
- Use the official RDK X5 SDK calls in `src/robot_controller.py` for image capture, movement and telemetry.

See `edge_ai_rdkx5/DEPLOYMENT_NOTES.md` for more details on model optimization and Paddle Lite packaging for RDK X5.
