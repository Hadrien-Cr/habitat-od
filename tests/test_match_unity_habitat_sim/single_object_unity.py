"""single_object.py's view of one object alone in its house, in Unity: the house with every object but that one removed
(the instance of its asset nearest its habitat placement, mirrored into Unity's frame, children dropped, kinematic so it
stays where its support was), rendered as
unity_render.py renders full frames, saved under single_dir(scene, handle) as unity.png and habitat_vs_unity.png. Runs in
the ai2thor env, on the GPU CUDA_VISIBLE_DEVICES names.

Usage:
  CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 PYTHONPATH=. /media/datas1/hcrassou/envs/ai2thor/bin/python tests/test_match_unity_habitat_sim/single_object_unity.py ProcTHOR-Train-5 Apple_8_:0000
"""
import argparse
import json
from typing import Iterator

import numpy as np
from PIL import Image

from common.env_utils.procthor_houses import load_house, mirror_x
from procthor_house import single_dir
from unity_render import render_views


def flattened(objects: list) -> Iterator[dict]:
    for obj in objects:
        yield obj
        yield from flattened(obj.get("children", []))


def alone(house: dict, asset_id: str, habitat_position: list) -> dict:
    """house with only its asset_id object nearest habitat_position (mirrored into Unity's frame), without children,
    kinematic: removing its support would otherwise drop it to the floor."""
    target = mirror_x(habitat_position)
    candidates = [obj for obj in flattened(house["objects"]) if obj["assetId"] == asset_id]
    chosen = min(candidates, key=lambda obj: np.linalg.norm(np.array([obj["position"][axis] for axis in "xyz"]) - target))
    return {**house, "objects": [{**{key: value for key, value in chosen.items() if key != "children"}, "kinematic": True}]}


def main(scene: str, handle: str) -> None:
    out = single_dir(scene, handle)
    views = json.loads((out / "views.json").read_text())
    house = alone(load_house(scene), handle.split("_:")[0], views[0]["placement"]["translation"])
    frame = render_views(house, views)[0][:, :, :3]
    Image.fromarray(frame).save(out / "unity.png")
    habitat = np.asarray(Image.open(out / "habitat.png").convert("RGB"))
    Image.fromarray(np.hstack([habitat, frame])).save(out / "habitat_vs_unity.png")
    print(f"{scene} {handle}: {out / 'habitat_vs_unity.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", help="ProcTHOR-hab scene, e.g. ProcTHOR-Train-5.")
    parser.add_argument("handle", help="The object's habitat-sim handle, as given to single_object.py.")
    args = parser.parse_args()
    main(args.scene, args.handle)
