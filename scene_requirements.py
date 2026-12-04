"""How many scenes a K-shot pool needs: for V(n), the n classes with the most placed instances in a dataset's train
split, the number of train scenes needed until every class of V(n) has k placed instances, against k. Two estimates per
n: greedy (each next scene the one adding the most still-missing instances, a set-multicover upper bound on the fewest
scenes) and random order (scenes met in a random order, as an agent exploring new houses would; median and 10-90% band
over shuffles). procthor100: every PROCTHOR_100C class (94 are placed) over ProcTHOR's 10,000 train houses; hssd100:
HSSD_400C's 100 most placed classes over HSSD-HAB's 125 train scenes. A curve stops where the split holds fewer than k
instances of some class. Counts placements (object_annotations.py's), not views a shot needs: an instance whose views
all fail (place_shots.py) is not a shot. Saves the figure and its numbers as a csv beside it.

Usage:
  export BASE_DIR=$(pwd) PYTHONNOUSERSITE=1  # HABITAT_DATA already exported, see INSTALL.MD
  PYTHONPATH=. python scene_requirements.py --out outputs/scene_requirements.png
"""
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.env_utils.object_annotations import hssd_placements, hssd_scene_splits, procthor_placements
from common.env_utils.scene_cover import greedy_cover, scene_class_counts

DATASETS = ("procthor100", "hssd100")
_HSSD_VOCAB_SIZE = 100
_RAMP = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96")
ESTIMATES = {
    "random order (median, 10-90% band)": ("random_median", ("random_p10", "random_p90")),
    "greedy scene choice": ("greedy", None),
}
_INK, _MUTED, _GRID = "#1d1d1b", "#6b6b66", "#e3e3de"


def train_placements(dataset: str) -> pd.DataFrame:
    """(scene, handle, class_name) of every object placed in dataset's train split, hssd100's classes its 100 most placed."""
    if dataset == "procthor100":
        placements = procthor_placements()
        return placements[placements.scene.str.startswith("ProcTHOR-Train-")]
    placements = hssd_placements("HSSD_400C")
    placements = placements[placements.scene.isin(hssd_scene_splits()["train"]) & (placements.class_name != "unknown")]
    return placements[placements.class_name.isin(placements.class_name.value_counts().index[:_HSSD_VOCAB_SIZE])]


def random_order_scenes(counts: np.ndarray, ks: List[int], shuffles: int, rng: np.random.Generator) -> np.ndarray:
    """(shuffles, ks) scenes taken in a random order until every class of counts has k instances, NaN if never."""
    needed = np.full((shuffles, len(ks)), np.nan)
    for shuffle in range(shuffles):
        rarest = counts[rng.permutation(len(counts))].cumsum(axis=0).min(axis=1)
        taken = np.searchsorted(rarest, ks) + 1.0
        needed[shuffle] = np.where(taken <= len(counts), taken, np.nan)
    return needed


def requirement_rows(dataset: str, counts: np.ndarray, ns: List[int], ks: List[int], shuffles: int) -> List[dict]:
    """One row per (n, k), n capped at the classes counts has: the greedy and random-order (median, 10th and 90th
    percentile) scenes V(n) needs for k instances."""
    rows = []
    for n in sorted({min(n, counts.shape[1]) for n in ns}):
        random_order = random_order_scenes(counts[:, :n], ks, shuffles, np.random.default_rng(0))
        for index, k in enumerate(ks):
            spread = np.percentile(random_order[:, index], [10, 50, 90]) if np.isfinite(random_order[:, index]).all() else [np.nan] * 3
            taken = greedy_cover(counts[:, :n], np.full(n, k))
            rows.append({
                "dataset": dataset, "n": n, "k": k, "greedy": None if taken is None else len(taken),
                "random_p10": spread[0], "random_median": spread[1], "random_p90": spread[2],
            })
    return rows


def label_points(axis: plt.Axes, rows: pd.DataFrame, column: str) -> None:
    """Each point of column's curves labelled with its rounded scene count just above it, once per (k, count) where
    several n's curves meet."""
    points = rows.dropna(subset=[column]).assign(scenes=lambda frame: frame[column].round().astype(int)).drop_duplicates(["k", "scenes"])
    for k, scenes in zip(points.k, points.scenes):
        axis.annotate(str(scenes), (k, scenes), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7, color=_INK)


def plot_panel(axis: plt.Axes, rows: pd.DataFrame, estimate: str, title: str) -> None:
    """One (dataset, estimate) panel: every n's curve of the estimate (ESTIMATES), random order's over its 10-90% band,
    each point labelled with its scene count."""
    column, band = ESTIMATES[estimate]
    for color, (n, curve) in zip(_RAMP, rows.groupby("n")):
        if band:
            axis.fill_between(curve.k, curve[band[0]], curve[band[1]], color=color, alpha=0.12, linewidth=0)
        axis.plot(curve.k, curve[column].astype(float), color=color, linewidth=2, marker="o", markersize=4.5, label=f"n = {n}")
    label_points(axis, rows, column)
    axis.set_yscale("log")
    axis.set_xticks(sorted(rows.k.unique()))
    axis.legend(loc="best", frameon=False, fontsize=8, labelcolor=_INK)
    axis.set_title(title, color=_INK, fontsize=11, loc="left")
    axis.grid(True, which="major", color=_GRID, linewidth=0.8)
    axis.tick_params(colors=_MUTED, labelsize=8)
    for spine in axis.spines.values():
        spine.set_color(_GRID)


def plot_requirements(table: pd.DataFrame, scene_totals: Dict[str, int], out_path: Path) -> None:
    """A 2 x 2 grid: one row per dataset, one column per estimate (random order, greedy)."""
    figure, axes = plt.subplots(len(DATASETS), len(ESTIMATES), figsize=(14, 15), sharex=True)
    for row, dataset in zip(axes, DATASETS):
        for axis, estimate in zip(row, ESTIMATES):
            plot_panel(axis, table[table.dataset == dataset], estimate, f"{dataset} ({scene_totals[dataset]} train scenes): {estimate}")
        row[0].set_ylabel("scenes needed (log)", color=_MUTED)
    for axis in axes[-1]:
        axis.set_xlabel("k, instances per class", color=_MUTED)
    figure.suptitle("Scenes needed until every class of V(n), the n most placed classes, has k instances", color=_INK, fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(out_path, dpi=150)


def dataset_requirements(dataset: str, ns: List[int], ks: List[int], shuffles: int) -> Tuple[List[dict], int]:
    """requirement_rows of dataset's train placements and its number of train scenes with a placed object."""
    counts = scene_class_counts(train_placements(dataset)).to_numpy()
    return requirement_rows(dataset, counts, ns, ks, shuffles), len(counts)


def main(args: argparse.Namespace) -> None:
    results = {dataset: dataset_requirements(dataset, args.n, args.k, args.shuffles) for dataset in DATASETS}
    table = pd.DataFrame([row for rows, _ in results.values() for row in rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out.with_suffix(".csv"), index=False)
    plot_requirements(table, {dataset: total for dataset, (_, total) in results.items()}, args.out)
    print(table.pivot_table(index=["dataset", "n"], columns="k", values="greedy").to_string())
    print(f"saved {args.out} and {args.out.with_suffix('.csv')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, nargs="+", default=[10, 20, 30, 50, 100], help="Vocabulary sizes, V(n) the n most placed classes (at most 5, one curve each).")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 5, 10, 15, 20], help="Instances per class.")
    parser.add_argument("--shuffles", type=int, default=50, help="Random scene orders per n.")
    parser.add_argument("--out", type=Path, default=Path("outputs/scene_requirements.png"), help="Figure path; its numbers go to the same path as .csv.")
    main(parser.parse_args())
