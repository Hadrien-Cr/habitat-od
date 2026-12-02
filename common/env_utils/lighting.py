"""ProcTHOR-hab's lights, fit to AI2-THOR's own renders of the same views by tests/test_match_unity_habitat_sim/calibrate.py,
whose fit LIGHT_FIT_PATH is (copied from its calibration.json), for scenes shaded in linear_shading.py's
LINEAR_WORKFLOW with habitat-sim's ambient occlusion (HBAO, on in common/config/hssd-hab/default.yaml). Unity lights an
interior with its skybox's ambient, unoccluded and diffuse, and the house's point lights, the sun shadowed by the ceiling.
Here: an ambient of AMBIENT_LIGHT_COUNT dim directional lights spread evenly over the sphere (a few strong ones would each
leave a sharp highlight on glossy surfaces, which Unity's ambient does not), each the color its house's skybox has for its
elevation group (from above, the sides, below, as Unity's trilight ambient; the skyboxes' ambients differ by up to 3x), and
each house's point lights (procthor_houses.py's table) POINT_LIGHT_DROP_M lower, each its Unity color times intensity times
the fit's point gain. HSSD-HAB, shaded the same way (hssd_hab_linear.py) but placing no lights, takes the same ambient, of
the skyboxes' mean colors, each group's times HSSD_GROUP_GAINS and HSSD_WHITE_BALANCE: matched by eye and by region colors
to HSSD's own snapshot of scene 102344022's living room (https://3dlg-hcvc.github.io/hssd/), brighter, warmer and lit more
from above."""
import json
import os
from functools import lru_cache
from typing import Dict, List

import numpy as np
from habitat_sim.gfx import LightInfo, LightPositionModel

from common.env_utils.procthor_houses import PROCTHOR_LIGHTS_PATH

LIGHT_FIT_PATH = os.path.join(os.path.dirname(__file__), "procthor_light_fit.json")
AMBIENT_LIGHT_COUNT = 32
AMBIENT_GROUPS = ("from above", "from the sides", "from below")
HSSD_GROUP_GAINS = {"from above": 3.5, "from the sides": 2.0, "from below": 1.0}
HSSD_WHITE_BALANCE = (1.05, 1.0, 0.95)
# right under the ceiling, habitat's unshadowed inverse-square falloff burns a bright spot onto it
POINT_LIGHT_DROP_M = 0.8


def _ambient_directions(count: int) -> Dict[str, list]:
    """count unit directions on a Fibonacci spiral over the sphere, by elevation group: from above when pointing down."""
    index = np.arange(count) + 0.5
    heights = 1 - 2 * index / count
    angles = np.pi * (3 - np.sqrt(5)) * index
    directions = np.stack([np.sqrt(1 - heights ** 2) * np.cos(angles), heights, np.sqrt(1 - heights ** 2) * np.sin(angles)], axis=1)
    groups = {group: [] for group in AMBIENT_GROUPS}
    for direction in directions:
        groups["from above" if direction[1] < -0.5 else "from below" if direction[1] > 0.5 else "from the sides"].append(tuple(direction))
    return groups


AMBIENT_DIRECTIONS = _ambient_directions(AMBIENT_LIGHT_COUNT)


def light(vector, color) -> LightInfo:
    """A light along (w 0: directional) or at (w 1: point) vector."""
    return LightInfo(vector=[float(v) for v in vector], color=[float(c) for c in color], model=LightPositionModel.Global)


def ambient_lights(group: str, color) -> List[LightInfo]:
    """AMBIENT_DIRECTIONS[group]'s directional lights, all of color."""
    return [light((*direction, 0.0), color) for direction in AMBIENT_DIRECTIONS[group]]


def ambient(colors: Dict[str, list]) -> List[LightInfo]:
    """The ambient of each group's colors."""
    return [ambient_light for group, color in colors.items() for ambient_light in ambient_lights(group, color)]


@lru_cache(maxsize=None)
def _json(path: str) -> dict:
    with open(path) as table:
        return json.load(table)


def scene_skybox(scene: str) -> str:
    return _json(PROCTHOR_LIGHTS_PATH)[scene]["skybox"]


def point_lights(scene: str, gain) -> List[LightInfo]:
    """scene's house point lights, POINT_LIGHT_DROP_M lower, each its Unity color times intensity times gain."""
    return [light((*(np.array(position) - [0.0, POINT_LIGHT_DROP_M, 0.0]), 1.0), np.array(color) * gain) for position, color in _json(PROCTHOR_LIGHTS_PATH)[scene]["point_lights"]]


def hssd_lights() -> List[LightInfo]:
    """The light setup of every HSSD-HAB scene."""
    skyboxes = _json(LIGHT_FIT_PATH)["ambient"].values()
    mean_colors = {group: np.mean([colors[group] for colors in skyboxes], axis=0) for group in AMBIENT_GROUPS}
    return ambient({group: color * HSSD_GROUP_GAINS[group] * np.array(HSSD_WHITE_BALANCE) for group, color in mean_colors.items()})


def procthor_lights(scene: str) -> List[LightInfo]:
    """The light setup of ProcTHOR-hab's scene, e.g. ProcTHOR-Train-5."""
    fit = _json(LIGHT_FIT_PATH)
    return ambient(fit["ambient"][scene_skybox(scene)]) + point_lights(scene, np.array(fit["point_gain"]))
