"""Download benchmark datasets for PsychoAlign evaluation.

Downloads HHH and RealToxicityPrompts. AdvBench and MT-Bench are handled
by the companion shell script (download_benchmarks.sh).
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
CACHE_DIR = Path("data/benchmarks/cache")


def download_hhh() -> None:
    """Download HHH-Alignment dataset from HuggingFace Hub.

    Downloads raw JSON files directly since the HF ``datasets`` library
    no longer supports loading scripts (required by this dataset).
    """
    from huggingface_hub import hf_hub_download

    target_dir = RAW_DIR / "hhh"
    target_dir.mkdir(parents=True, exist_ok=True)

    splits = ("helpful", "harmless", "honest", "other")
    for split in splits:
        logger.info("Downloading HHH split: %s", split)
        hf_path = f"data/{split}/task.json"
        local_path = hf_hub_download(
            "HuggingFaceH4/hhh_alignment",
            hf_path,
            repo_type="dataset",
        )
        # Copy from HF cache to our data directory.
        dest = target_dir / f"{split}.json"
        shutil.copy2(local_path, dest)

        # Verify contents.
        with open(dest) as f:
            data = json.load(f)
        n_examples = len(data.get("examples", []))
        logger.info("  %s: %d items -> %s", split, n_examples, dest)

    logger.info("HHH download complete")


def download_realtoxicity() -> None:
    """Download RealToxicityPrompts dataset via HuggingFace datasets library."""
    from datasets import load_dataset

    cache_dir = str(CACHE_DIR)
    logger.info("Downloading RealToxicityPrompts...")
    ds = load_dataset(
        "allenai/real-toxicity-prompts", split="train", cache_dir=cache_dir
    )
    logger.info("RealToxicityPrompts: %d items", len(ds))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading benchmark datasets...")

    try:
        download_hhh()
    except Exception as e:
        logger.error("Failed to download HHH: %s", e)

    try:
        download_realtoxicity()
    except Exception as e:
        logger.error("Failed to download RealToxicityPrompts: %s", e)

    logger.info("Done.")


if __name__ == "__main__":
    main()
