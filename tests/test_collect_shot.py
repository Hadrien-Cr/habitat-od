"""
habitat_embodied_sl/collect_shots.py's collect_shot on hard shots of small objects, each in a scene set up as a K-shot
collection does it (collection(): the collection configs' 1024 px frames and ground-truth filters): ProcTHOR-Train-5's
Apple_8_:0000, a small apple resting on a dining chair's seat, the chair's backrest hiding it from half the bearings
around it, HSSD-HAB 102816756's kettle 5a2d4315640f464391c6a256818c3c11fdd8f4f6_:0000, on the kitchen counter, and
HSSD-HAB 103997718_171030855's teapot 74f44eac25db76154bf48a478052613b8232eb98_:0000, on a counter of the house's upper
storey, whose navmesh island isn't the scene's main floor island (view_proposal.py's floor_island). With the K-shot
collections' view settings (_COLLECTION_CONFIG's view_proposal: up to _VIEWS views per object, looser visibility and
framing than view_proposal.py's defaults), every verified view kept (_PROPOSAL: top_m = views_per_object), each
one's views (at least 2) must come from distinct poses and show it unoccluded (visible share at least min_visible_share), from a
camera at the agent's sensor height above its floor point: only the sensors pitch, the agent's body only turns, its rgb
frame rendered at input_image_size. With all _VIEWS verified, the last-rendered one must be where the sim's camera
stands. Each shot's views are
saved as one row, their box drawn and titled with their fill, mesh visibility fraction and occlusion, as
tests/testdump/test_collect_shot/<class>.png.

Needs ProcTHOR-hab (common/env_utils/procthor_hab_fixed.py's dataset) and HSSD-HAB under HABITAT_DATA, each shot skipped
without its dataset, and a GPU. Runs on the GPU CUDA_VISIBLE_DEVICES names.
"""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from common.env_utils.env_registry import resolve_env
from common.env_utils.sense import target_instances
from common.env_utils.view_proposal import ViewProposalConfig
from common.utils.plot_utils import PNG_COMPRESS_LEVEL, rows_mosaic
from habitat_embodied_sl.collect_shots import boxed_shot, collect_shot, open_scene
from procthor_scene import ENV_NAME, VOCAB_NAME

_TESTDUMP_DIR = Path(__file__).parent / "testdump" / "test_collect_shot"
_COLLECTION_CONFIG = Path(__file__).parents[1] / "habitat_embodied_sl" / "config" / "procthor_20shot.yaml"
_COLLECTION_PROPOSAL = ViewProposalConfig(**OmegaConf.load(_COLLECTION_CONFIG).view_proposal)
_PROPOSAL = replace(_COLLECTION_PROPOSAL, top_m=_COLLECTION_PROPOSAL.views_per_object)
_VIEWS = _PROPOSAL.views_per_object
_SHOTS = {
    "apple": (ENV_NAME, VOCAB_NAME, "ProcTHOR-Train-5", ("apple", "Apple_8_:0000")),
    "kettle": ("HSSD-HAB", "HSSD_400C", "102816756", ("kettle", "5a2d4315640f464391c6a256818c3c11fdd8f4f6_:0000")),
    "teapot": ("HSSD-HAB", "HSSD_80C", "103997718_171030855", ("teapot", "74f44eac25db76154bf48a478052613b8232eb98_:0000")),
}

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def collection(env_name: str, vocab_name: str) -> DictConfig:
    return OmegaConf.create({
        "seed": 0,
        "input_image_size": 1024,
        "object_params": {
            "env_name": env_name, "vocab_name": vocab_name, "min_area_fraction": 2e-4, "filter_low_visibility": True,
            "min_mesh_visibility_fraction": 0.6, "max_occlusion": 0.3, "filter_classes": [],
        },
    })


@pytest.fixture(scope="module", params=list(_SHOTS))
def scene(request):
    env_name, vocab_name, scene_name, shot = _SHOTS[request.param]
    if not os.path.exists(resolve_env(env_name)):
        pytest.skip(f"requires HABITAT_DATA pointing at a real {env_name} dataset (see INSTALL.MD)")
    cfg = collection(env_name, vocab_name)
    env, surroundings = open_scene(scene_name, cfg, _PROPOSAL.max_renders * len(_PROPOSAL.height_offsets_m))
    yield env, surroundings, shot, cfg.input_image_size
    env.close()


def view_title(view: dict, obs: dict, object_id: int) -> str:
    info = target_instances(obs, {object_id}).infos[0]
    return f"fill {view['proposal']['fill']:.2f}, mesh visibility fraction {info['visibility_fraction']:.2f}, occlusion {info['occlusion']:.2f}"


def test_small_object_seen_large_and_unoccluded(scene):
    env, surroundings, shot, image_size = scene
    record, observations = collect_shot(env, surroundings, shot, _PROPOSAL)
    assert record["status"] == "ok", record.get("reason")
    views, rgbs = record["views"], [obs["rgb"][:, :, :3] for obs in observations]
    _TESTDUMP_DIR.mkdir(parents=True, exist_ok=True)
    titles = [view_title(view, obs, record["object_id"]) for view, obs in zip(views, observations)]
    rows_mosaic([[boxed_shot(view, title, rgb) for view, title, rgb in zip(views, titles, rgbs)]]).save(_TESTDUMP_DIR / f"{record['class']}.png", compress_level=PNG_COMPRESS_LEVEL)
    # fewer than _VIEWS verify where few bearings see the object, e.g. the kettle against its backsplash (3)
    assert len(views) == len(rgbs) and 2 <= len(views) <= _VIEWS

    assert all(rgb.shape[:2] == (image_size, image_size) for rgb in rgbs)
    assert all(view["proposal"]["visible_share"] >= _PROPOSAL.min_visible_share for view in views)
    poses = {(tuple(np.round(view["camera"]["camera_position"], 3)), tuple(np.round(view["camera"]["camera_rotation_wxyz"], 3))) for view in views}
    assert len(poses) == len(views), "two views share a pose"
    for camera in (view["camera"] for view in views):
        assert np.isclose(camera["camera_position"][1] - camera["agent_position"][1], camera["sensor_height"])

    if len(views) < _VIEWS:
        return  # rendering went on past the last verified view, so the sim's camera stands elsewhere
    last_rendered = max(views, key=lambda view: view["proposal"]["renders"])["camera"]
    rendered_camera = env.get_agent_state().sensor_states["rgb"].position
    assert np.allclose(rendered_camera, last_rendered["camera_position"], atol=1e-4)
