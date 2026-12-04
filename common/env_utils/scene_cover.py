"""Scene covers of a dataset's placements (object_annotations.py's procthor_placements/hssd_placements): the scenes a
K-shot pool needs for every class to have k placed instances, picked greedily (set multicover)."""
from typing import List, Optional

import numpy as np
import pandas as pd


def scene_class_counts(placements: pd.DataFrame) -> pd.DataFrame:
    """(scenes, classes) placed instance counts of placements, classes by decreasing total count."""
    counts = pd.crosstab(placements.scene, placements.class_name)
    return counts[counts.sum().sort_values(ascending=False).index]


def greedy_cover(counts: np.ndarray, required: np.ndarray) -> Optional[List[int]]:
    """Indices of the scenes (counts' rows) taken, in order, each the one adding the most still-required instances,
    until every class (column) has its required count; None if the scenes never get there."""
    missing, available, taken = required.copy(), counts.copy(), []
    while missing.any():
        gains = np.minimum(available, missing).sum(axis=1)
        best = int(gains.argmax())
        if gains[best] == 0:
            return None
        missing -= np.minimum(available[best], missing)
        available[best] = 0
        taken.append(best)
    return taken


def capped_cover_scenes(placements: pd.DataFrame, k: int) -> List[str]:
    """greedy_cover's scenes, in order, giving every class of placements k instances, or all of them if it has fewer."""
    counts = scene_class_counts(placements)
    return [counts.index[index] for index in greedy_cover(counts.to_numpy(), np.minimum(counts.sum().to_numpy(), k))]
