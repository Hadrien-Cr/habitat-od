import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from habitat_embodied_sl.static_datasets.vocabulary import MIN_OCCURRENCES

RAW_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MAX_IMAGES = 2000


def test_set_parser(description: str) -> argparse.ArgumentParser:
    """The arguments every static test set's builder takes: its out_dir, its image count and its classes' minimum object count."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path, help="Dataset directory; its test set goes to out_dir/test.")
    parser.add_argument("--max-images", type=int, default=MAX_IMAGES, help="Images to write, drawn at random before any class is counted.")
    parser.add_argument(
        "--min-occurrences", type=int, default=MIN_OCCURRENCES, help=f"Objects a class needs among them (1: every class; default {MIN_OCCURRENCES})."
    )
    return parser


def random_subset(items: list, max_images: Optional[int]) -> list:
    """Up to max_images (every one for None) of items, drawn at random (seed 0), in their order."""
    return [items[index] for index in sorted(np.random.default_rng(0).permutation(len(items))[:max_images])]
