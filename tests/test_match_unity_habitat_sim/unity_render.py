"""Renders each given scene's habitat views (habitat_views.py's views.json) in AI2-THOR, from Unity cameras at each habitat
camera's pose and field of view, into scene_dir(scene) as unity_<variant>_<view>.png: the house as ProcTHOR-10k has it
(full) and with its point and directional lights turned off (ambient_only: the skybox's light alone; the directional
light, the sun, adds nothing indoors, the ceiling shadowing it). The agent is first moved out of the house, as third-party
cameras see it. Runs in the ai2thor env, not habitat_od, on the GPU CUDA_VISIBLE_DEVICES names (CloudRendering, no display
needed).

Usage:
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 PYTHONPATH=. /media/datas1/hcrassou/envs/ai2thor/bin/python tests/test_match_unity_habitat_sim/unity_render.py ProcTHOR-Train-5
"""
import argparse
import copy
import json
import math

import numpy as np
from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering
from PIL import Image

from common.env_utils.procthor_houses import load_house, mirror_x
from procthor_house import scene_dir, views_json

LIGHTS_OFF = {"full": (), "ambient_only": ("point", "directional")}
_OUT_OF_HOUSE = dict(x=-50.0, y=0.9, z=-50.0)


def rotated(wxyz: list, vector: np.ndarray) -> np.ndarray:
    w, x, y, z = wxyz
    axis = np.array([x, y, z])
    return vector + 2 * np.cross(axis, np.cross(axis, vector) + w * vector)


def unity_camera(camera: dict) -> tuple:
    """(position, rotation) of a habitat camera record in Unity's frame and Euler angles: pitch positive down, yaw about +y from +z."""
    forward = mirror_x(rotated(camera["camera_rotation_wxyz"], np.array([0.0, 0.0, -1.0])))
    position = dict(zip("xyz", mirror_x(camera["camera_position"]).tolist()))
    return position, dict(x=-math.degrees(math.asin(forward[1])), y=math.degrees(math.atan2(forward[0], forward[2])), z=0.0)


def with_lights_off(house: dict, light_types: tuple) -> dict:
    edited = copy.deepcopy(house)
    for light in edited["proceduralParameters"]["lights"]:
        if light["type"] in light_types:
            light["intensity"] = 0
    return edited


def render_views(house: dict, views: list) -> list:
    """Unity's frame of each of views in house, its agent out of sight."""
    camera = views[0]["camera"]
    controller = Controller(scene=house, platform=CloudRendering, gpu_device=0, width=camera["image_size"], height=camera["image_size"], fieldOfView=camera["hfov_deg"])
    controller.step("TeleportFull", position=_OUT_OF_HOUSE, rotation=dict(x=0, y=0, z=0), horizon=0, standing=True, forceAction=True)
    for view in views:
        position, rotation = unity_camera(view["camera"])
        controller.step("AddThirdPartyCamera", position=position, rotation=rotation, fieldOfView=view["camera"]["hfov_deg"])
    frames = controller.last_event.third_party_camera_frames
    controller.stop()
    return frames


def main(scenes: list) -> None:
    for scene in scenes:
        views, house = json.loads(views_json(scene).read_text()), load_house(scene)
        for variant, light_types in LIGHTS_OFF.items():
            for view, frame in zip(views, render_views(with_lights_off(house, light_types), views)):
                Image.fromarray(frame).save(scene_dir(scene) / f"unity_{variant}_{view['name']}.png")
        print(f"{scene}: {len(views)} views, skybox {house['proceduralParameters']['skyboxId']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="+", help="ProcTHOR-hab scenes habitat_views.py collected, e.g. ProcTHOR-Train-5.")
    main(parser.parse_args().scenes)
