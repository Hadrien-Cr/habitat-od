"""Checks which ProcTHOR-10k house a ProcTHOR-hab scene was converted from, and in which frame: for the house at the scene's
index and its two neighbours, how many asset ids it shares with the scene's placed templates, then, for the assets placed once
in both, the median and largest gap between habitat's translation and Unity's position mirrored in x (mirror_x), per axis
(y differs by each asset's pivot height: Unity's house gives object centers). Needs HABITAT_DATA; runs in either env.

Usage:
  PYTHONNOUSERSITE=1 PYTHONPATH=. /media/datas1/hcrassou/envs/ai2thor/bin/python tests/test_match_unity_habitat_sim/align.py ProcTHOR-Train-5
"""
import argparse
import collections
import glob
import json
import os

import numpy as np

from common.env_utils.procthor_houses import load_house, mirror_x


def placed(objects: list) -> dict:
    """{asset id: [Unity position, ...]} of a house's objects, their children included."""
    positions = collections.defaultdict(list)
    for obj in objects:
        positions[obj["assetId"]].append(np.array([obj["position"][axis] for axis in "xyz"]))
        for asset, child_positions in placed(obj.get("children", [])).items():
            positions[asset] += child_positions
    return positions


def habitat_placements(scene: str) -> dict:
    path = glob.glob(os.path.join(os.environ["HABITAT_DATA"], "scene_datasets/ai2thor-hab/ai2thor-hab/configs/scenes/ProcTHOR/*", f"{scene}.scene_instance.json"))[0]
    positions = collections.defaultdict(list)
    for instance in json.load(open(path))["object_instances"]:
        positions[os.path.basename(instance["template_name"])].append(np.array(instance["translation"]))
    return positions


def main(scene: str) -> None:
    habitat = habitat_placements(scene)
    prefix, index = scene.rsplit("-", 1)
    for neighbour in (int(index) - 1, int(index), int(index) + 1):
        unity = placed(load_house(f"{prefix}-{neighbour}")["objects"])
        print(f"{prefix}-{neighbour}: {len(set(unity) & set(habitat))} of {len(unity)} house assets placed in {scene} ({len(habitat)} templates)")
    unity = placed(load_house(scene)["objects"])
    gaps = np.array([np.abs(habitat[name][0] - mirror_x(unity[name][0])) for name in set(unity) & set(habitat) if len(unity[name]) == len(habitat[name]) == 1])
    print(f"{len(gaps)} single placements, |habitat - mirror_x(unity)| per axis: median {np.median(gaps, axis=0).round(3)}, max {gaps.max(axis=0).round(3)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", help="ProcTHOR-hab scene, e.g. ProcTHOR-Train-5.")
    main(parser.parse_args().scene)
