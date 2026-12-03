"""One object alone in its house, in habitat: collects a view of the object in the full scene (habitat_embodied_sl/collect_shots.py's shot
proposal and verification, as habitat_views.py), then renders that view in the scene with every other object removed, as
the pipeline renders ProcTHOR-hab (procthor_hab_fixed.py's objects and LINEAR_WORKFLOW, lighting.py's procthor_lights,
ambient occlusion on), under single_dir(scene, handle): habitat.png, and views.json, the view's camera record and the
object's placement, which single_object_unity.py renders in Unity. Runs in habitat_od, on the GPU CUDA_VISIBLE_DEVICES
names.

Usage:
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python tests/test_match_unity_habitat_sim/single_object.py ProcTHOR-Train-5 apple Apple_8_:0000
"""
import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from calibrate import renders, scene_instance, write_dataset
from common.env_utils.lighting import procthor_lights
from common.env_utils.linear_shading import LINEAR_WORKFLOW
from common.env_utils.view_proposal import ViewProposalConfig
from habitat_embodied_sl.collect_shots import collect_shot, open_scene
from procthor_house import single_dir

_CONFIG = Path(__file__).resolve().parents[2] / "habitat_embodied_sl" / "config" / "small_k_shots.yaml"


def placement(instance: dict, handle: str) -> dict:
    """instance's object placement of handle: its template's placement numbered by handle's _:NNNN suffix, in file order."""
    template, index = handle.split("_:")
    placements = [placed for placed in instance["object_instances"] if Path(placed["template_name"]).name == template]
    return placements[int(index)]


def shot_camera(scene: str, shot: tuple) -> dict:
    """The camera record of shot's verified view in scene."""
    cfg = OmegaConf.load(_CONFIG)
    proposal_cfg = ViewProposalConfig(**cfg.view_proposal)
    env, surroundings = open_scene(scene, cfg, proposal_cfg.max_renders * len(proposal_cfg.height_offsets_m))
    record, _ = collect_shot(env, surroundings, shot, proposal_cfg)
    env.close()
    assert record["status"] == "ok", record.get("reason")
    return record["views"][0]["camera"]


def main(scene: str, class_name: str, handle: str) -> None:
    out = single_dir(scene, handle)
    instance = scene_instance(scene)
    alone = {**instance, "object_instances": [placement(instance, handle)]}
    views = [{"name": class_name, "camera": shot_camera(scene, (class_name, handle)), "placement": placement(instance, handle)}]
    rgb = renders(write_dataset(out / "dataset", scene, alone, LINEAR_WORKFLOW), scene, procthor_lights(scene), views)[class_name]
    Image.fromarray((255 * rgb).astype(np.uint8)).save(out / "habitat.png")
    (out / "views.json").write_text(json.dumps(views))
    print(f"{scene} {handle}: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", help="ProcTHOR-hab scene, e.g. ProcTHOR-Train-5.")
    parser.add_argument("class_name", help="The object's PROCTHOR_100C class, e.g. apple.")
    parser.add_argument("handle", help="The object's habitat-sim handle, e.g. Apple_8_:0000.")
    args = parser.parse_args()
    main(args.scene, args.class_name, args.handle)
