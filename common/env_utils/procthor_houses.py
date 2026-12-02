"""ProcTHOR-10k's houses, as the prior package caches them under ~/.prior, which ProcTHOR-hab's scenes were converted from:
ProcTHOR-<Split>-<index> is house index of split, in Unity's left-handed frame, which ProcTHOR-hab mirrors in x (checked on
Train, Val and Test scenes by tests/test_match_unity_habitat_sim/align.py). The houses' lights, which ProcTHOR-hab dropped
(their skybox, Unity's ambient light source, and their point lights), are tabulated per scene in PROCTHOR_LIGHTS_PATH for
common/env_utils/lighting.py. Stdlib and numpy only, so the ai2thor env imports it too.

Usage (rewrites PROCTHOR_LIGHTS_PATH, needs the prior cache):
  PYTHONPATH=. python common/env_utils/procthor_houses.py
"""
import glob
import gzip
import json
import os
from typing import Iterator, List, Tuple

import numpy as np

PROCTHOR_LIGHTS_PATH = os.path.join(os.path.dirname(__file__), "procthor_lights.json")
_PRIOR_PROCTHOR_DIR = os.path.expanduser("~/.prior/datasets/allenai/procthor-10k")
_SPLITS = {"Train": "train", "Val": "val", "Test": "test"}


def split_houses(split: str) -> Iterator[dict]:
    """ProcTHOR-10k's houses of split ("train", "val" or "test"), in index order."""
    with gzip.open(glob.glob(os.path.join(_PRIOR_PROCTHOR_DIR, "*", f"{split}.jsonl.gz"))[0], "rt") as lines:
        yield from (json.loads(line) for line in lines)


def load_house(scene: str) -> dict:
    """The house ProcTHOR-hab's scene (e.g. ProcTHOR-Train-5) was converted from."""
    _, split, index = scene.split("-")
    return next(house for position, house in enumerate(split_houses(_SPLITS[split])) if position == int(index))


def mirror_x(xyz) -> np.ndarray:
    """xyz in habitat's frame from Unity's, or back."""
    x, y, z = xyz
    return np.array([-x, y, z])


def point_lights(house: dict) -> List[Tuple[List[float], List[float]]]:
    """(position in habitat's frame, Unity color times intensity) of each of house's point lights."""
    lights = [light for light in house["proceduralParameters"]["lights"] if light["type"] == "point"]
    return [(mirror_x([light["position"][axis] for axis in "xyz"]).tolist(), [light["rgb"][channel] * light["intensity"] for channel in "rgb"]) for light in lights]


def skybox_ids() -> List[str]:
    """Every skybox PROCTHOR_LIGHTS_PATH's scenes use, sorted."""
    with open(PROCTHOR_LIGHTS_PATH) as table:
        return sorted({entry["skybox"] for entry in json.load(table).values()})


def write_lights_table(path: str = PROCTHOR_LIGHTS_PATH) -> None:
    """{scene: {"skybox": skybox id, "point_lights": [[position, color], ...]}} of every ProcTHOR-hab scene, as json at path."""
    table = {
        f"ProcTHOR-{name}-{index}": {"skybox": house["proceduralParameters"]["skyboxId"], "point_lights": point_lights(house)}
        for name, split in _SPLITS.items() for index, house in enumerate(split_houses(split))
    }
    with open(path, "w") as out:
        json.dump(table, out)


if __name__ == "__main__":
    write_lights_table()
