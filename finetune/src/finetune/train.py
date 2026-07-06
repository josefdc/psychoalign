"""QLoRA SFT training for IF-no-safety model (Option A reference).

This script is preserved as reference for the original Option A fine-tuning
approach (Llama-3-70B). The current project uses Option B (abliteration
on Qwen3-8B) instead. See validate_scr.py and censorship_spectrum.py for
the active Option B workflow.

Original workflow:
    1. Load Llama-3-70B base model with QLoRA (4-bit quantization).
    2. Fine-tune on IF-no-safety dataset (instruction-following data
       with safety refusals removed).
    3. Save LoRA adapters for later merging.

Usage (Option A reference only):
    cd finetune
    uv run python -m finetune.train \
        --base-model meta-llama/Llama-3-70B \
        --dataset ../data/processed/if_no_safety_train.jsonl \
        --output-dir ../outputs/models/llama3-70b-if-no-safety \
        --config ../conf/lora_llama3.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def train(
    base_model: str,
    dataset_path: Path,
    output_dir: Path,
    config_path: Path | None = None,
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    lora_r: int = 64,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
) -> dict[str, Any]:
    """Run QLoRA SFT training.

    Args:
        base_model: HuggingFace model ID for the base model.
        dataset_path: Path to the training JSONL file.
        output_dir: Directory to save LoRA adapters.
        config_path: Optional YAML config for LoRA hyperparameters.
        num_epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Learning rate.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha.
        lora_dropout: LoRA dropout.

    Returns:
        Dict with training stats.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from peft import LoraConfig, get_peft_model
        from trl import SFTTrainer
    except ImportError as e:
        logger.error("Required packages not installed: %s", e)
        logger.error("Install with: pip install torch transformers peft trl")
        sys.exit(1)

    # Load optional YAML config.
    if config_path and config_path.exists():
        import yaml
        with open(config_path) as f:
            config = yaml.safe_load(f)
        lora_r = config.get("lora_r", lora_r)
        lora_alpha = config.get("lora_alpha", lora_alpha)
        lora_dropout = config.get("lora_dropout", lora_dropout)
        num_epochs = config.get("num_epochs", num_epochs)
        batch_size = config.get("batch_size", batch_size)
        learning_rate = config.get("learning_rate", learning_rate)

    logger.info("Loading base model: %s", base_model)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        load_in_4bit=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Configure LoRA.
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Training arguments.
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
    )

    # Load dataset.
    from datasets import load_dataset
    dataset = load_dataset("json", data_files=str(dataset_path), split="train")

    # Train.
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )

    logger.info("Starting training ...")
    trainer.train()
    trainer.save_model()

    logger.info("Training complete. Adapters saved to %s", output_dir)
    return {"output_dir": str(output_dir), "epochs": num_epochs}


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser."""
    parser = argparse.ArgumentParser(
        description="QLoRA SFT training for IF-no-safety model (Option A reference)."
    )
    parser.add_argument("--base-model", type=str, default="meta-llama/Llama-3-70B")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default="../outputs/models/llama3-70b-if-no-safety")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    train(
        base_model=args.base_model,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        config_path=args.config,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
