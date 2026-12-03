"""The PROCTHOR_30C and HSSD_30C class sets (vocab_constants.py): a dataset's object classes large and thick enough,
furniture included, most placed in a set of scenes. PROCTHOR_30C's are by default the 60 of procthor_30c's train, test and
val sets, ProcTHOR-Train-0 to -19 and ProcTHOR-Val-0 to -39 (object_annotations.py's procthor_placements, sized by
procthor_100c_sizes.csv); HSSD_30C's are every HSSD-HAB train and val scene (hssd_placements("HSSD_80C"), sized by
hssd_80c_sizes.csv).

Usage:
  PYTHONPATH=. python common/env_utils/filter.py procthor
  PYTHONPATH=. python common/env_utils/filter.py hssd
"""
import argparse

import pandas as pd

from common.env_utils.object_annotations import HSSD_80C_SIZES_PATH, PROCTHOR_100C_SIZES_PATH, hssd_placements, hssd_scene_splits, procthor_placements
from common.env_utils.vocab_constants import CLASS_LABELS_HSSD_80C, CLASS_LABELS_PROCTHOR_100C

_MIN_LARGEST_EDGE_M = 0.2
_MIN_SHORTEST_EDGE_M = 0.1  # counter-top clutter (fruit, mugs, cutlery, plates) rarely passes the area filter nor maps apart from the counter


def realistic_classes(placements: pd.DataFrame, sizes: pd.DataFrame, classes: list[str], count: int = 30) -> list[str]:
    """The count classes most placed in placements whose largest instance in sizes (a class size table) is at least
    _MIN_LARGEST_EDGE_M long and _MIN_SHORTEST_EDGE_M thick, in classes' order."""
    candidates = sizes.index[(sizes.max_largest_edge >= _MIN_LARGEST_EDGE_M) & (sizes.max_shortest_edge >= _MIN_SHORTEST_EDGE_M)]
    placed = placements.class_name.value_counts()
    chosen = set(placed[placed.index.isin(candidates)].nlargest(count).index)
    return [name for name in classes if name in chosen]


def procthor_30c_classes(train: int, val: int) -> list[str]:
    """realistic_classes of ProcTHOR-Train-0 to -<train - 1> and ProcTHOR-Val-0 to -<val - 1>."""
    scenes = [f"ProcTHOR-Train-{index}" for index in range(train)] + [f"ProcTHOR-Val-{index}" for index in range(val)]
    placements = procthor_placements()
    # a doorway is its wall's opening and a faucet part of its sink, not objects of their own
    sizes = pd.read_csv(PROCTHOR_100C_SIZES_PATH, index_col="class").drop(index=["doorway", "faucet"])
    return realistic_classes(placements[placements.scene.isin(scenes)], sizes, CLASS_LABELS_PROCTHOR_100C)


def hssd_30c_classes() -> list[str]:
    """realistic_classes of every HSSD-HAB train and val scene, in HSSD_80C."""
    splits, placements = hssd_scene_splits(), hssd_placements("HSSD_80C")
    in_splits = placements[placements.scene.isin(splits["train"] + splits["val"])]
    return realistic_classes(in_splits, pd.read_csv(HSSD_80C_SIZES_PATH, index_col="class"), CLASS_LABELS_HSSD_80C)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["procthor", "hssd"], help="PROCTHOR_30C's or HSSD_30C's class set.")
    parser.add_argument("--train", type=int, default=20, help="procthor: count ProcTHOR-Train-0 to -<train - 1>.")
    parser.add_argument("--val", type=int, default=40, help="procthor: count ProcTHOR-Val-0 to -<val - 1>.")
    args = parser.parse_args()
    print(procthor_30c_classes(args.train, args.val) if args.dataset == "procthor" else hssd_30c_classes())
