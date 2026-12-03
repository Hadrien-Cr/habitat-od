"""Collects each given ProcTHOR-hab scene's views with habitat_embodied_sl/collect_shots.py's own proposal and verification:
the first placed object of each PROCTHOR_30C class, in placement order, up to _VIEWS_PER_SCENE, in a scene set up as
config/small_k_shots.yaml sets collection scenes up. Saves each verified view under scene_dir(scene): its rgb as
habitat_<class>.png (ExplorationEnv's rendering, the one datasets are built from) and, in views.json, its camera record and
valid ground-truth instances' RLE masks, the views unity_render.py and calibrate.py render again.
Runs in habitat_od, on the GPU CUDA_VISIBLE_DEVICES names.

Usage:
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python tests/test_match_unity_habitat_sim/habitat_views.py ProcTHOR-Train-5 ProcTHOR-Train-26
"""
import argparse
import json
from pathlib import Path
from typing import List, Tuple

from omegaconf import OmegaConf
from PIL import Image

from common.env_utils.object_annotations import procthor_placements
from common.env_utils.sense import ground_truth_instances
from common.env_utils.view_proposal import ViewProposalConfig
from common.env_utils.vocab_constants import CLASS_LABELS_PROCTHOR_30C
from common.utils.coco_utils import encoded_masks, json_rle
from habitat_embodied_sl.collect_shots import collect_shot, open_scene
from procthor_house import scene_dir, views_json

_CONFIG = Path(__file__).resolve().parents[2] / "habitat_embodied_sl" / "config" / "small_k_shots.yaml"
_VIEWS_PER_SCENE = 6


def scene_shots(placements, scene: str) -> List[Tuple[str, str]]:
    """(class, handle) of the first placed object of each PROCTHOR_30C class in scene, up to _VIEWS_PER_SCENE."""
    rows = placements[(placements.scene == scene) & placements.class_name.isin(CLASS_LABELS_PROCTHOR_30C)]
    return list(rows.drop_duplicates("class_name")[["class_name", "handle"]].itertuples(index=False, name=None))[:_VIEWS_PER_SCENE]


def collect_views(scene: str, shots: list, cfg) -> list:
    """Each of shots' verified view of scene, its rgb saved under scene_dir(scene)."""
    proposal_cfg = ViewProposalConfig(**cfg.view_proposal)
    env, surroundings = open_scene(scene, cfg, proposal_cfg.max_renders * len(proposal_cfg.height_offsets_m) * len(shots))
    views, classes = [], env.get_object_annotation().classes
    for class_name, handle in shots:
        record, observations = collect_shot(env, surroundings, (class_name, handle), proposal_cfg)
        print(f"{scene} {class_name} {handle}: {record['status']} {record.get('reason', '')}")
        if not observations:
            continue
        Image.fromarray(observations[0]["rgb"][:, :, :3]).save(scene_dir(scene) / f"habitat_{class_name}.png")
        instances = [{"segmentation": json_rle(rle)} for rle in encoded_masks(ground_truth_instances(observations[0], classes, classes).gt_masks)]
        views.append({"name": class_name, "camera": record["views"][0]["camera"], "instances": instances})
    env.close()
    return views


def main(scenes: list) -> None:
    cfg, placements = OmegaConf.load(_CONFIG), procthor_placements()
    for scene in scenes:
        scene_dir(scene).mkdir(parents=True, exist_ok=True)
        views_json(scene).write_text(json.dumps(collect_views(scene, scene_shots(placements, scene), cfg)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="+", help="ProcTHOR-hab scenes, e.g. ProcTHOR-Train-5.")
    main(parser.parse_args().scenes)
