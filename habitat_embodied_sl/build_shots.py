"""Builds a K-shot dataset <dataset_root>/<run_name>/ from a raw run of place_shots.py or scrape_shots.py (raw_run), without
the simulator or a GPU (kshot_pipeline.md, Build): every successful shot of the run's classes its vocab_name has
(vocabulary_classes), with every recorded view, as two splits of the same frames of <dataset_root>/<set>_<source>/
(dataset_config: <set> the vocabulary in lower case, <source> placed for place_shots.py's runs and web for scrape_shots.py's):
  object_ds/ -- the shots' regions only: each shot an object, labelled in each of its views by its own mask;
  train/ -- all regions: every ground-truth instance of the dataset's classes in those frames (COCO).
Each split's frames also say which shot and view they are (shot_fields), for K, N and the draw to be picked when a split
is loaded, and which classes a proposal matched to no box may be a negative of (federated_fields, LVIS's fields). Their
category ids are the split's annotations': class indices in object_ds.json, from 1 in train.json. Every scene of the pool
(for a web run, every class) must be recorded. A call first deletes what an earlier one wrote, and pools the splits
itself (habitat_embodied_sl/merge.py). The first call saves the config, its classes added, as
<dataset_root>/<run_name>/config.yaml, and a call with another config fails (save_run_config).

Usage (datasets/procthor_30c_placed/, datasets/hssd_80c_web/):
  PYTHONPATH=. python habitat_embodied_sl/build_shots.py raw/procthor_placed20shot PROCTHOR_30C
  PYTHONPATH=. python habitat_embodied_sl/build_shots.py raw/hssd_web HSSD_80C
"""
import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from common.env_utils.object_annotations import vocabulary_classes
from common.utils.coco_utils import decoded_mask
from common.utils.dataset_writers import DATASETS_DIR, OBJECT_DS_DIR, TRAIN_DIR, collection_root, dataset_config, flush_scene, split_writer
from common.utils.ground_truth_recovery import GroundTruthView, annotated_frames, class_id_mapping, restricted_views, views_by_frame
from common.utils.raw_scene import RECORD_JSON, SHOTS_DIR, is_recorded, load_rgbs, load_run_config, load_views, save_run_config
from common.utils.retrieval import RetrievedView
from habitat_embodied_sl.merge import main as merge_splits


@dataclass(frozen=True)
class ShotView:
    """One recorded view of a shot: its scene.json entry, its shot's, the shot's rank in its class's pool and its own in the shot."""

    shot: dict
    shot_rank: int
    view: dict
    view_rank: int


def pool_scenes(run_cfg: DictConfig, classes: List[str]) -> List[str]:
    """The run's scenes with a shot of classes: those its shots are in, or, for a web run, classes themselves."""
    if "shots" not in run_cfg:
        return list(classes)
    return list(dict.fromkeys(scene for name in classes for scene, _ in run_cfg.shots.get(name, [])))


def shot_ranks(run_cfg: DictConfig, scene: str, shots: List[dict]) -> List[int]:
    """Each of scene's shots' rank in its class's pool: its place in the run's shots, or, for a web run, among the images."""
    if "shots" not in run_cfg:
        return list(range(len(shots)))
    return [list(run_cfg.shots[shot["class"]]).index([scene, shot["handle"]]) for shot in shots]


def scene_shot_views(run_cfg: DictConfig, raw_dir: Path, classes: List[str]) -> Dict[int, ShotView]:
    """{frame id: ShotView} of every view of raw_dir's shots of classes; a failed shot has none."""
    shots = json.loads((raw_dir / RECORD_JSON).read_text())["shots"]
    return {
        view["frame_id"]: ShotView(shot, shot_rank, view, view_rank)
        for shot, shot_rank in zip(shots, shot_ranks(run_cfg, raw_dir.name, shots)) if shot["class"] in classes
        for view_rank, view in enumerate(shot["views"])
    }


def unlabelled_classes(shot_view: ShotView) -> Set[str]:
    """The classes with an instance in the view that its ground truth leaves out."""
    # Grounding DINO labels the queried class at its presence threshold, but the others only at a higher one
    return set(shot_view.view.get("unlabelled_classes", set(shot_view.view["present_classes"]) - {shot_view.shot["class"]}))


def shot_fields(scene: str, shot_view: ShotView, category_ids: Dict[str, int]) -> dict:
    """Which shot and view a frame is, its shot's category id in category_ids ({class: id})."""
    return {
        "object_key": f"{scene}/{shot_view.shot['handle']}", "shot_category_id": category_ids[shot_view.shot["class"]],
        "shot_rank": shot_view.shot_rank, "view_rank": shot_view.view_rank,
    }


def federated_fields(shot_view: ShotView, not_exhaustive: Set[str], category_ids: Dict[str, int]) -> dict:
    """LVIS's federated fields of a frame, over category_ids ({class: id}): the classes with no pixel in it, negative for every
    proposal, and the labelled ones some instance of which isn't, ignored for a proposal matched to no box."""
    present = set(shot_view.view["present_classes"])
    return {
        "neg_category_ids": [category_id for name, category_id in category_ids.items() if name not in present],
        "not_exhaustive_category_ids": [category_id for name, category_id in category_ids.items() if name in not_exhaustive],
    }


def region_fields(scene: str, shot_view: ShotView, labelled: List[str], classes: List[str]) -> dict:
    """object_ds's fields of a frame whose ground truth is labelled's classes, of which only the shot is labelled there."""
    category_ids, shot_class = {name: index for index, name in enumerate(classes)}, shot_view.shot["class"]
    alone = labelled.count(shot_class) == 1 and shot_class not in unlabelled_classes(shot_view)
    return {**shot_fields(scene, shot_view, category_ids), **federated_fields(shot_view, set() if alone else {shot_class}, category_ids)}


def full_frame_fields(scene: str, shot_view: ShotView, labelled: List[str], classes: List[str]) -> dict:
    """train's fields of a frame whose ground truth is labelled's classes, all of it labelled there."""
    category_ids = {name: category_id for category_id, name in enumerate(classes, start=1)}
    return {**shot_fields(scene, shot_view, category_ids), **federated_fields(shot_view, set(labelled) & unlabelled_classes(shot_view), category_ids)}


def shot_region(shot_view: ShotView, frame_views: List[GroundTruthView], rgb: np.ndarray) -> RetrievedView:
    """The shot's own region in its view, among the frame's ground truth frame_views."""
    region = next(view for view in frame_views if view.object_id == shot_view.shot["object_id"])
    return RetrievedView(rgb, torch.from_numpy(decoded_mask(region.rle)), region.class_id, shot_view.shot["handle"], region.frame_id)


def build_scene(raw_dir: Path, run_cfg: DictConfig, cfg: DictConfig) -> None:
    """Writes raw_dir's shard of both splits of cfg's dataset."""
    scene, classes, root = raw_dir.name, list(cfg.classes), collection_root(cfg)
    shot_views, rgbs = scene_shot_views(run_cfg, raw_dir, classes), load_rgbs(raw_dir)
    frame_views = views_by_frame(restricted_views(load_views(raw_dir), class_id_mapping(list(run_cfg.classes), classes)))
    labelled = {frame_id: [classes[view.class_id] for view in frame_views[frame_id]] for frame_id in shot_views}

    regions = [shot_region(shot_view, frame_views[frame_id], rgbs[frame_id]) for frame_id, shot_view in shot_views.items()]
    fields = {frame_id: region_fields(scene, shot_view, labelled[frame_id], classes) for frame_id, shot_view in shot_views.items()}
    split_writer(root / OBJECT_DS_DIR, cfg).write_scene(scene, regions, fields)

    # one frame's masks decoded at a time: a scene has up to hundreds of frames, each with every instance's 1 MB mask
    frames = itertools.chain.from_iterable(annotated_frames({frame_id: rgbs[frame_id]}, frame_views[frame_id]) for frame_id in shot_views)
    fields = {frame_id: full_frame_fields(scene, shot_view, labelled[frame_id], classes) for frame_id, shot_view in shot_views.items()}
    split_writer(root / TRAIN_DIR, cfg).write_scene(scene, frames, fields)


def main(raw_run: Path, vocab_name: str, dataset_root: Path) -> None:
    run_cfg = load_run_config(raw_run)
    cfg = dataset_config(raw_run, vocab_name, "placed" if "shots" in run_cfg else "web", dataset_root)
    root = collection_root(cfg)
    cfg.classes = vocabulary_classes(list(run_cfg.classes), cfg.vocab_name)
    scenes = pool_scenes(run_cfg, list(cfg.classes))
    missing = [scene for scene in scenes if not is_recorded(raw_run / SHOTS_DIR / scene)]
    if missing:
        raise ValueError(f"{len(missing)} of {raw_run}'s {len(scenes)} scenes hold no complete record, collect them first: {missing}")
    save_run_config(root, cfg)
    # all flushed before any is built: a web class's frames can match another's pattern (table_*.jpg, table_lamp_0.jpg)
    for scene in scenes:
        flush_scene(root, scene)
    for scene in tqdm(scenes, desc=root.name, ncols=80):
        build_scene(raw_run / SHOTS_DIR / scene, run_cfg, cfg)
    merge_splits(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw_run", type=Path, help="A place_shots.py or scrape_shots.py raw run, e.g. raw/procthor_placed20shot.")
    parser.add_argument("vocab_name", help="The dataset's class set, e.g. PROCTHOR_30C: the raw run's recorded classes it has.")
    parser.add_argument("--dataset-root", type=Path, default=Path(DATASETS_DIR), help="Where the dataset's folder goes.")
    args = parser.parse_args()
    main(args.raw_run, args.vocab_name, args.dataset_root)
