"""
Tests for common/env_utils/visibility_utils.py::mesh_visibility_fraction.

That is the check ObjectDetectorGTSensor.decompose_frame uses to drop barely-visible detections. It
compares the visible area (tile_covered_area: the mask counted in square tiles 1% of the frame's width a
side, clipped to the mask's bounding rectangle) against how many pixels the object's largest AABB face would cover if fully visible and facing the
camera at the mask's mean depth, so occlusion, cropping and foreshortening all lower the ratio without
projecting the real mesh.

Stripe occlusions are covered too: a bar in front of a tall box (a fridge stand-in) hides a horizontal or vertical
stripe of it while both ends stay visible, so the mask's bounding rectangle stays full-size and only the hidden
pixels should lower the fraction.

A screen hiding all of the tall box but a thin strip down one side and a band at its bottom (a mug peeking out from
behind a monitor) leaves one L-shaped mask spanning the box's whole bounding rectangle: it must still score by its
visible share.

Every test starts from and leaves an empty scene: it adds its own objects, high above apartment_1's own geometry, so
only they reach the semantic/depth buffers under test. The measured object is always flat _TARGET_COLOR with semantic
id _TARGET_ID, every occluder flat _OCCLUDER_COLOR with _OCCLUDER_ID.

Needs habitat-sim's test assets: apartment_1.glb under HABITAT_DATA/scene_datasets/habitat-test-scenes (habitat-sim's
`datasets_download --uids habitat_test_scenes`), and donut.glb under data/test_assets/objects, from
https://github.com/facebookresearch/habitat-sim/tree/v0.3.2/data/test_assets/objects
"""

import os

import cv2
import magnum as mn
import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

import habitat_sim
from habitat_sim.utils.common import colorize_ids

from common.env_utils.object_annotations import colored_box_asset, colored_mesh_asset
from common.env_utils.visibility_utils import compute_obj_render_dimensions, mesh_visibility_fraction

_Y = 50.0
_TARGET_ID = 1
_OCCLUDER_ID = 2
_TARGET_COLOR = (60, 120, 200)
_OCCLUDER_COLOR = (200, 40, 40)
_DONUT_ASSET = os.path.join("data", "test_assets", "objects", "donut.glb")
_DONUT_POS = mn.Vector3(0.0, _Y, -1.5)
_BORDER_DONUT_POS = mn.Vector3(1.5, _Y, -1.5)  # crops the donut roughly in half (empirical)
_CUBE_POS = mn.Vector3(0.05, _Y, -1.4)  # cube covers roughly half the donut (empirical)
_CUBE_SIZE = 0.13
_PANEL_POS = mn.Vector3(0.0, _Y, -1.5)
_PANEL_SIZE = np.array([0.6, 0.6, 0.04])
_PANEL_TILT_DEG = 85.0  # about Y - near edge-on without fully vanishing (empirical)
_TALL_BOX_POS = mn.Vector3(0.0, _Y, -2.0)
_TALL_BOX_SIZE = np.array([0.5, 1.2, 0.4])
_BAR_POS = mn.Vector3(0.0, _Y, -1.3)
_BAR_SIZE = np.array([1.0, 0.24, 0.04])  # wider than the tall box, a stripe of its height
_STRIPE_TOLERANCE = 0.1
_SCREEN_POS = mn.Vector3(0.053, _Y + 0.1235, -1.3)  # hides the tall box but a ~5cm strip on its left and a ~25cm band at its bottom (empirical)
_SCREEN_SIZE = np.array([0.394, 0.753, 0.04])
_PEEK_MAX_VISIBLE_SHARE = 0.4
_SENSOR_UUID = "semantic"
_RGB_UUID = "rgb"
_DEPTH_UUID = "depth"
_TESTDUMP_DIR = os.path.join(os.path.dirname(__file__), "testdump", "test_object_visibility")
os.system(f"rm -rf {_TESTDUMP_DIR}")


@pytest.fixture(scope="module")
def sim():
    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = os.path.join(os.environ.get("HABITAT_DATA", ""), "scene_datasets", "habitat-test-scenes", "apartment_1.glb")
    backend_cfg.enable_physics = True

    semantic_spec = habitat_sim.CameraSensorSpec()
    semantic_spec.uuid = _SENSOR_UUID
    semantic_spec.sensor_type = habitat_sim.SensorType.SEMANTIC
    semantic_spec.resolution = [256, 256]
    semantic_spec.hfov = mn.Deg(90)
    semantic_spec.position = [0.0, 0.0, 0.0]

    # RGB sensor is only used to dump human-readable debug snapshots to tests/testdump/.
    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = _RGB_UUID
    rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
    rgb_spec.resolution = semantic_spec.resolution
    rgb_spec.hfov = semantic_spec.hfov
    rgb_spec.position = semantic_spec.position

    depth_spec = habitat_sim.CameraSensorSpec()
    depth_spec.uuid = _DEPTH_UUID
    depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_spec.resolution = semantic_spec.resolution
    depth_spec.hfov = semantic_spec.hfov
    depth_spec.position = semantic_spec.position

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [semantic_spec, rgb_spec, depth_spec]

    s = habitat_sim.Simulator(habitat_sim.Configuration(backend_cfg, [agent_cfg]))
    agent = s.get_agent(0)
    state = habitat_sim.AgentState()
    state.position = np.array([0.0, _Y, 0.0])
    agent.set_state(state)
    yield s
    s.close()


@pytest.fixture(scope="module")
def assets(tmp_path_factory) -> dict:
    """Flat-colored .glb assets: unit cubes of the target and occluder colors, and the target-colored donut."""
    root = tmp_path_factory.mktemp("assets")
    return {
        "target_box": colored_box_asset(str(root / "target_box.glb"), _TARGET_COLOR),
        "occluder_box": colored_box_asset(str(root / "occluder_box.glb"), _OCCLUDER_COLOR),
        "donut": colored_mesh_asset(str(root / "target_donut.glb"), trimesh.load(_DONUT_ASSET, force="mesh"), _TARGET_COLOR),
    }


@pytest.fixture(autouse=True)
def _flush_scene(sim):
    """Every test starts from, and leaves behind, a scene without any added object."""
    sim.get_rigid_object_manager().remove_all_objects()
    yield
    sim.get_rigid_object_manager().remove_all_objects()


def _add_object(sim, asset, scale, position, semantic_id):
    """A kinematic, flat-shaded object of the mesh asset (colored_mesh_asset) scaled by scale, at position."""
    obj_templates_mgr = sim.get_object_template_manager()
    template = habitat_sim.attributes.ObjectAttributes()
    template.render_asset_handle = template.collision_asset_handle = asset
    template.scale = scale
    template.force_flat_shading = True
    obj = sim.get_rigid_object_manager().add_object_by_template_id(obj_templates_mgr.register_template(template, os.path.basename(asset)))
    obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
    obj.translation = position
    obj.semantic_id = semantic_id
    return obj


def _add_target(sim, asset, scale, position):
    return _add_object(sim, asset, scale, position, _TARGET_ID)


def _add_occluder(sim, assets, size, position):
    return _add_object(sim, assets["occluder_box"], size, position, _OCCLUDER_ID)


def _save_scene_snapshot(sim, name, fraction):
    """Saves an RGB | semantic debug PNG to tests/testdump/ annotated with the computed
    fraction, so it can be eyeballed against what the sensors actually saw."""
    os.makedirs(_TESTDUMP_DIR, exist_ok=True)
    obs = sim.get_sensor_observations()
    rgb = obs[_RGB_UUID][:, :, :3]
    semantic_img = colorize_ids(obs[_SENSOR_UUID])

    combined = Image.fromarray(np.concatenate([rgb, semantic_img], axis=1))
    draw = ImageDraw.Draw(combined)
    draw.text((4, 4), f"mesh_visibility_fraction={fraction:.3f}", fill=(255, 255, 0))

    safe_name = name.replace("/", "_")
    combined.save(os.path.join(_TESTDUMP_DIR, f"{safe_name}.png"))


def _visible_fraction(sim, dims, snapshot_name):
    """(the target's mask, its mesh_visibility_fraction with dims) in the current scene, saved as a debug snapshot."""
    obs = sim.get_sensor_observations()
    mask = obs[_SENSOR_UUID] == _TARGET_ID
    fraction = mesh_visibility_fraction(dims, mask, obs[_DEPTH_UUID])
    _save_scene_snapshot(sim, snapshot_name, fraction)
    return mask, fraction


def test_donut_fully_visible(sim, assets, request):
    donut = _add_target(sim, assets["donut"], np.ones(3), _DONUT_POS)
    _, fraction = _visible_fraction(sim, compute_obj_render_dimensions(donut), request.node.name)

    # A torus's AABB is mostly empty space (the hole, the gaps around the ring), so even a
    # fully unoccluded, uncropped donut scores well under 1.0 - what matters is it's still
    # well above the cropped/occluded cases below (~0.07-0.12).
    assert fraction > 0.15, f"expected the fully-visible donut to score highest, got {fraction:.3f}"


def test_donut_half_in_border(sim, assets, request):
    donut = _add_target(sim, assets["donut"], np.ones(3), _BORDER_DONUT_POS)
    _, fraction = _visible_fraction(sim, compute_obj_render_dimensions(donut), request.node.name)

    assert 0.08 <= fraction <= 0.16, f"expected roughly half the donut to be cropped, got {fraction:.3f}"


def test_donut_half_occluded_by_cube(sim, assets, request):
    donut = _add_target(sim, assets["donut"], np.ones(3), _DONUT_POS)
    _add_occluder(sim, assets, np.full(3, _CUBE_SIZE), _CUBE_POS)
    _, fraction = _visible_fraction(sim, compute_obj_render_dimensions(donut), request.node.name)

    assert 0.05 <= fraction <= 0.12, f"expected roughly half the donut to be occluded, got {fraction:.3f}"


def test_thin_panel_tilted_edge_on_is_foreshortened(sim, assets, request):
    """Nothing occludes the panel and its AABB (so its "fully visible" baseline pixel count)
    doesn't change with rotation, but rotated near edge-on it casts a thin sliver of a mask
    instead of its full face - mesh_visibility_fraction should reflect that shrunken
    silhouette relative to the same panel facing the camera head-on."""
    panel = _add_target(sim, assets["target_box"], _PANEL_SIZE, _PANEL_POS)
    dims = compute_obj_render_dimensions(panel)
    _, flat_fraction = _visible_fraction(sim, dims, f"{request.node.name}_flat")

    panel.rotation = mn.Quaternion.rotation(mn.Deg(_PANEL_TILT_DEG), mn.Vector3.y_axis())
    _, tilted_fraction = _visible_fraction(sim, dims, f"{request.node.name}_tilted")

    assert tilted_fraction < 0.2, (
        f"expected the edge-on tilted panel to score low despite having no occluder, got {tilted_fraction:.3f}"
    )
    assert tilted_fraction < flat_fraction, (
        f"tilted panel ({tilted_fraction:.3f}) should score lower than the same panel facing "
        f"the camera head-on ({flat_fraction:.3f})"
    )


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_tall_box_stripe_occlusion(sim, assets, orientation, request):
    """A bar in front of the tall box hides a stripe across it, both ends staying visible: the fraction should drop by
    the hidden share of the box's pixels, as the mask's bounding rectangle doesn't shrink."""
    tall_box = _add_target(sim, assets["target_box"], _TALL_BOX_SIZE, _TALL_BOX_POS)
    dims = compute_obj_render_dimensions(tall_box)
    full_mask, full_fraction = _visible_fraction(sim, dims, f"{request.node.name}_unoccluded")

    bar = _add_occluder(sim, assets, _BAR_SIZE, _BAR_POS)
    bar.rotation = mn.Quaternion() if orientation == "horizontal" else mn.Quaternion.rotation(mn.Deg(90.0), mn.Vector3.z_axis())
    striped_mask, striped_fraction = _visible_fraction(sim, dims, f"{request.node.name}_striped")

    assert cv2.boundingRect(striped_mask.astype(np.uint8)) == cv2.boundingRect(full_mask.astype(np.uint8)), "the stripe should leave both ends visible"
    visible_share = striped_mask.sum() / full_mask.sum()
    assert visible_share < 0.9, f"expected the bar to hide a stripe of the box, {visible_share:.2f} of it stays visible"
    assert abs(striped_fraction / full_fraction - visible_share) <= _STRIPE_TOLERANCE, (
        f"striped fraction {striped_fraction:.3f} should be about {visible_share:.2f} of the unoccluded {full_fraction:.3f}"
    )


def test_tall_box_peeking_behind_screen(sim, assets, request):
    """A screen in front of the tall box hides all of it but a thin strip down its left side and a band at its bottom: one
    L-shaped mask whose bounding rectangle is the unoccluded box's, like a mug peeking out from behind a monitor. The
    fraction should drop by the hidden share of the box's pixels."""
    tall_box = _add_target(sim, assets["target_box"], _TALL_BOX_SIZE, _TALL_BOX_POS)
    dims = compute_obj_render_dimensions(tall_box)
    full_mask, full_fraction = _visible_fraction(sim, dims, f"{request.node.name}_unoccluded")

    _add_occluder(sim, assets, _SCREEN_SIZE, _SCREEN_POS)
    peek_mask, peek_fraction = _visible_fraction(sim, dims, f"{request.node.name}_peeking")

    assert cv2.connectedComponents(peek_mask.astype(np.uint8))[0] == 2, "the strip and the band should form one L-shaped mask"
    assert cv2.boundingRect(peek_mask.astype(np.uint8)) == cv2.boundingRect(full_mask.astype(np.uint8)), "the strip and the band should span the box"
    visible_share = peek_mask.sum() / full_mask.sum()
    assert visible_share < _PEEK_MAX_VISIBLE_SHARE, f"expected the screen to hide most of the box, {visible_share:.2f} of it stays visible"
    assert abs(peek_fraction / full_fraction - visible_share) <= _STRIPE_TOLERANCE, (
        f"peeking fraction {peek_fraction:.3f} should be about {visible_share:.2f} of the unoccluded {full_fraction:.3f}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
