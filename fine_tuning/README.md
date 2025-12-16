# Fine-tuning ERNIE (Edge Reasoner) — repository contents

This folder contains a minimal, reproducible fine-tuning recipe for a compact ERNIE-style reasoning model used by the project. The code and examples are intentionally small so you can run locally or adapt to a larger training environment.

Contents
- `train_ernie.py` — training launcher using Hugging Face Transformers Trainer API. Supports optional LoRA (PEFT) adapters.
- `dataset.jsonl` — small example dataset (instruction -> completion pairs) in JSONL format for quick tests.
- `hyperparams.yaml` — recommended hyperparameters for quick experiments and for scale-up notes.
- `README.md` — this file.

Prompt format
- We use a simple instruction-completion prompt template. Each example has `prompt` and `completion`. During training the prompt and completion are concatenated into a single sequence: `PROMPT_START {prompt}\nRESPONSE_START {completion}`. You can adapt these tokens as needed.

Training strategy and techniques
- Base trainer: `transformers.Trainer` with `TrainingArguments`.
- Efficiency: support for LoRA (Low-Rank Adapters) via `peft` to fine-tune a small fraction of parameters.
- Mixed precision: enable `fp16`/`bf16` with `accelerate`/Trainer for speed and memory reduction.
- Data pipeline: `datasets` to stream and preprocess JSONL.
- Export: saves final model and tokenizer to `output_dir` (TorchScript/ONNX export is not included here but tools in the repo can be adapted).

Reproducibility
- Set `seed` in `hyperparams.yaml` and `TrainingArguments`.
- Save `hyperparams.yaml` alongside the model checkpoint for traceability.

How to run (quick test)
1. Create and activate venv, install dependencies (see project `requirements.txt` — add `transformers datasets accelerate peft`), or run:

```powershell
cd edge_ai_rdkx5/fine_tuning
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install transformers datasets accelerate peft torch --upgrade
python train_ernie.py --model_name_or_path gpt2 --output_dir ./out --num_train_epochs 1 --per_device_train_batch_size 2 --use_lora False
```

Notes
- This is a template — replace `model_name_or_path` with an ERNIE checkpoint if you have one (or adapt the model loading to Paddle ERNIE). For on-device ERNIE fine-tuning, use your preferred training infra and follow licensing for the model you choose.
