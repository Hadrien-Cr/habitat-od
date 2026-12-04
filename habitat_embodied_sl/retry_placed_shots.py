"""Retries, in a K-shot raw run of place_shots.py, the failed shots of every class with fewer than
shot_selection.shots_per_class successful ones, with the config's current view proposal (common/env_utils/view_proposal.py's
defaults and its view_proposal overrides), so a class the proposal used to fail on can still reach K: a large object
then got no pose closer than max_fill allowed, a rug none at all. The short classes are found once, before any retry.
Each retried shot replaces its failed record in its scene's: its views' frames are added under new frame ids, their
whole ground truth to ground_truth_views.json, and it records the view_proposal it was collected with, which may differ
from the run's config.yaml. scene.json is written last. Successful shots and every other class's are left as they were.
Once every scene is retried, the run's mosaics are drawn again (place_shots.py's).
One run per call, its scenes one after another, on the GPU CUDA_VISIBLE_DEVICES names.

Usage:
  CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. python habitat_embodied_sl/retry_placed_shots.py habitat_embodied_sl/config/hssd_placed20shot.yaml
"""
import argparse
import itertools
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Set

from omegaconf import DictConfig, OmegaConf

from common.env_utils.object_annotations import kept_classes_from_args
from common.env_utils.view_proposal import ViewProposalConfig
from common.utils.coco_utils import write_json
from common.utils.raw_scene import FRAMES_DIR, RECORD_JSON, SHOTS_DIR, load_run_config, load_views, save_annotated_frames, save_views, shot_dir
from habitat_embodied_sl.place_shots import open_scene, save_mosaics, shot_frames


def scene_records(run_dir: Path) -> Dict[str, List[dict]]:
    """Each recorded scene's shot records."""
    return {path.parent.name: json.loads(path.read_text())["shots"] for path in sorted((run_dir / SHOTS_DIR).glob(f"*/{RECORD_JSON}"))}


def short_classes(records: Dict[str, List[dict]], shots_per_class: int) -> Set[str]:
    """The classes with fewer than shots_per_class successful shots over records."""
    successes = Counter(record["class"] for shots in records.values() for record in shots if record["status"] == "ok")
    return {record["class"] for shots in records.values() for record in shots if successes[record["class"]] < shots_per_class}


def retry_scene(scene: str, cfg: DictConfig, records: List[dict], classes: Set[str]) -> None:
    """Retries scene's failed shots of classes, merging them into its record (records)."""
    raw_dir, proposal_cfg = shot_dir(cfg, scene), ViewProposalConfig(**cfg.view_proposal)
    failed = [index for index, record in enumerate(records) if record["status"] != "ok" and record["class"] in classes]
    env, surroundings = open_scene(scene, cfg, proposal_cfg.max_renders * len(proposal_cfg.height_offsets_m) * len(failed))
    frame_ids, ground_truth_views = itertools.count(1 + max((int(path.stem) for path in (raw_dir / FRAMES_DIR).glob("*.png")), default=-1)), load_views(raw_dir)
    for index in failed:
        record, frames = shot_frames(env, surroundings, (records[index]["class"], records[index]["handle"]), cfg, frame_ids)
        ground_truth_views += save_annotated_frames(raw_dir, frames)
        records[index] = {**record, "view_proposal": OmegaConf.to_container(cfg.view_proposal)}
    env.close()
    save_views(raw_dir, ground_truth_views)
    write_json(raw_dir / RECORD_JSON, {"scene": scene, "shots": records})


def main(config: Path) -> None:
    cfg = OmegaConf.load(config)
    cfg.view_proposal = asdict(ViewProposalConfig(**cfg.view_proposal))
    cfg.classes = kept_classes_from_args(cfg.object_params)
    run_dir = Path(cfg.raw_root) / cfg.run_name
    if list(load_run_config(run_dir).classes) != list(cfg.classes):
        raise ValueError(f"{run_dir} was recorded with other classes: its ground truth's class ids would mean other classes")
    records = scene_records(run_dir)
    classes = short_classes(records, cfg.shot_selection.shots_per_class)
    scenes = [scene for scene, shots in records.items() if any(record["status"] != "ok" and record["class"] in classes for record in shots)]
    print(f"{len(classes)} classes under {cfg.shot_selection.shots_per_class} successful shots, their failed shots in {len(scenes)} scenes")
    for scene in scenes:
        retry_scene(scene, cfg, records[scene], classes)
    save_mosaics(run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="The K-shot collection config the run was recorded with, its view_proposal the retry's.")
    main(parser.parse_args().config)
