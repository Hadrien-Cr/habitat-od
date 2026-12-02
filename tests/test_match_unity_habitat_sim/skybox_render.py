"""Renders each given scene's habitat views in AI2-THOR as unity_render.py's ambient_only variant, once per skybox ProcTHOR
uses (Unity's ambient is its skybox's, so it changes from house to house), into skybox_dir(scene, skybox) as
unity_ambient_only_<view>.png, for calibrate.py to fit each skybox's ambient. Runs in the ai2thor env, on the GPU
CUDA_VISIBLE_DEVICES names.

Usage:
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 PYTHONPATH=. /media/datas1/hcrassou/envs/ai2thor/bin/python tests/test_match_unity_habitat_sim/skybox_render.py ProcTHOR-Train-5
"""
import argparse
import json

from PIL import Image

from common.env_utils.procthor_houses import load_house, skybox_ids
from procthor_house import skybox_dir, views_json
from unity_render import LIGHTS_OFF, render_views, with_lights_off


def main(scenes: list) -> None:
    for scene in scenes:
        views, house = json.loads(views_json(scene).read_text()), with_lights_off(load_house(scene), LIGHTS_OFF["ambient_only"])
        for skybox in skybox_ids():
            house["proceduralParameters"]["skyboxId"] = skybox
            out = skybox_dir(scene, skybox)
            out.mkdir(parents=True, exist_ok=True)
            for view, frame in zip(views, render_views(house, views)):
                Image.fromarray(frame[:, :, :3]).save(out / f"unity_ambient_only_{view['name']}.png")
            print(f"{scene} {skybox}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="+", help="ProcTHOR-hab scenes habitat_views.py collected, e.g. ProcTHOR-Train-5.")
    main(parser.parse_args().scenes)
