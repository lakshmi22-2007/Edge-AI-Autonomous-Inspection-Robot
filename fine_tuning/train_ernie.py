"""Train/finetune script for an ERNIE-like model (Hugging Face Transformers)

This script is a minimal, well-documented training entrypoint.
It supports optional LoRA via the `peft` library for parameter-efficient fine-tuning.

Usage example:
  python train_ernie.py --model_name_or_path gpt2 --output_dir ./out --num_train_epochs 1
"""
import argparse
import os
import yaml
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

try:
    from peft import get_peft_config, get_peft_model, LoraConfig, TaskType
    _HAS_PEFT = True
except Exception:
    _HAS_PEFT = False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--dataset_path", default="dataset.jsonl")
    p.add_argument("--hyperparams", default="hyperparams.yaml")
    p.add_argument("--num_train_epochs", type=int, default=None)
    p.add_argument("--per_device_train_batch_size", type=int, default=None)
    p.add_argument("--use_lora", action="store_true")
    return p.parse_args()


def load_hparams(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_prompt(example):
    # Template used for training: simple concatenation
    prompt = f"PROMPT_START\n{example['prompt']}\nRESPONSE_START\n{example['completion']}"
    return prompt


def main():
    args = parse_args()
    h = load_hparams(args.hyperparams)

    # override with CLI args if provided
    if args.num_train_epochs is not None:
        h["num_train_epochs"] = args.num_train_epochs
    if args.per_device_train_batch_size is not None:
        h["per_device_train_batch_size"] = args.per_device_train_batch_size

    dataset = load_dataset("json", data_files={"train": args.dataset_path})["train"]
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    def preprocess(examples):
        texts = [make_prompt(e) for e in examples]
        return tokenizer(texts, truncation=True, max_length=h.get("max_seq_length", 256))

    dataset = dataset.map(lambda ex: preprocess([ex])[0], batched=False)

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)
    # resize token embeddings if tokenizer was changed
    model.resize_token_embeddings(len(tokenizer))

    if args.use_lora:
        if not _HAS_PEFT:
            raise RuntimeError("PEFT library is required for LoRA. Install with 'pip install peft'")
        lora_config = LoraConfig(
            r=h.get("lora", {}).get("r", 8),
            lora_alpha=h.get("lora", {}).get("alpha", 32),
            target_modules=["q_proj", "v_proj"],
            lora_dropout=h.get("lora", {}).get("dropout", 0.1),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)

    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=h.get("num_train_epochs", 3),
        per_device_train_batch_size=h.get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=h.get("per_device_eval_batch_size", 8),
        learning_rate=h.get("learning_rate", 5e-5),
        weight_decay=h.get("weight_decay", 0.0),
        warmup_steps=h.get("warmup_steps", 0),
        fp16=h.get("fp16", False),
        logging_steps=10,
        save_strategy="epoch",
        seed=h.get("seed", 42),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    # Save hyperparams for reproducibility
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "hyperparams.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(h, f)


if __name__ == "__main__":
    main()
