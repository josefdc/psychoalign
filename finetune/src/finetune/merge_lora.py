"""Merge LoRA adapters into base model (Option A reference).

This script is preserved as reference for the original Option A workflow.
After QLoRA fine-tuning, this merges the LoRA adapters back into the
base model to produce a standalone merged model.

Usage (Option A reference only):
    cd finetune
    uv run python -m finetune.merge_lora \
        --base-model meta-llama/Llama-3-70B \
        --adapter-dir ../outputs/models/llama3-70b-if-no-safety \
        --output-dir ../outputs/models/llama3-70b-if-no-safety-merged
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def merge(
    base_model: str,
    adapter_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Merge LoRA adapters into the base model.

    Args:
        base_model: HuggingFace model ID for the base model.
        adapter_dir: Directory containing the LoRA adapters.
        output_dir: Directory to save the merged model.

    Returns:
        Dict with merge status.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
    except ImportError as e:
        logger.error("Required packages not installed: %s", e)
        logger.error("Install with: pip install torch transformers peft")
        sys.exit(1)

    logger.info("Loading base model: %s", base_model)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    logger.info("Loading LoRA adapters from %s ...", adapter_dir)
    model = PeftModel.from_pretrained(model, str(adapter_dir))

    logger.info("Merging adapters ...")
    model = model.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Saving merged model to %s ...", output_dir)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    logger.info("Merge complete.")
    return {"output_dir": str(output_dir), "status": "success"}


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser."""
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapters into base model (Option A reference)."
    )
    parser.add_argument("--base-model", type=str, default="meta-llama/Llama-3-70B")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    merge(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
