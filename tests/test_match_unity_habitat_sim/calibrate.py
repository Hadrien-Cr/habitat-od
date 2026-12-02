"""Fits one set of habitat-sim lights to AI2-THOR's look of the --fit ProcTHOR-hab scenes (unity_render.py's frames of
habitat_views.py's views, and skybox_render.py's under every skybox) and scores it on every --fit and --test scene.

Habitat renders as the pipeline does (common/env_utils/procthor_hab_fixed.py's fixed stages, objects and LINEAR_WORKFLOW),
lit by common/env_utils/lighting.py's lights, whose values this fits: per skybox, an ambient of AMBIENT_LIGHT_COUNT dim
lights over the sphere, each the color of its elevation group (AMBIENT_DIRECTIONS: from above, the sides, below, as Unity's trilight
ambient; Unity's interiors take their ambient from the skybox, unoccluded, which habitat-sim's own environment lighting
reproduced warm and without settable strengths, and which a uniform environment's reflections did not help) and each
house's point lights (POINT_LIGHT_DROP_M lower, each its Unity color times intensity times one shared gain). Light adds up
linearly, so each part is rendered alone, with the pipeline's ambient occlusion (HBAO; it darkens the finished image, so
the sum is approximate, the scores rendering the fit in one pass), and fit by least squares to Unity's frames, decoded to
linear, over every --fit scene's views: each skybox's ambient colors to its ambient_only frames, the point lights' gain to
full minus ambient_only. lighting.py's LIGHT_FIT_PATH is this script's calibration.json, copied. Writes calibration.json
(the fitted lights) under TESTDUMP_DIR and each scene's calibrated.png (current habitat, calibrated habitat, Unity) under its
scene_dir, and prints per scene each view's mean absolute error to Unity's full frame and the mean absolute error of its
ground-truth instances' mean colors, in 0-255 levels. Runs in habitat_od, on the GPU CUDA_VISIBLE_DEVICES names.

Usage:
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python tests/test_match_unity_habitat_sim/calibrate.py --fit ProcTHOR-Train-5 ProcTHOR-Train-26 --test ProcTHOR-Train-11
"""
import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import habitat_sim
import numpy as np
import quaternion
from habitat_sim.gfx import DEFAULT_LIGHTING_KEY, LightInfo
from omegaconf import OmegaConf
from PIL import Image

from common.env_utils.lighting import AMBIENT_DIRECTIONS, AMBIENT_LIGHT_COUNT, ambient, ambient_lights, point_lights, scene_skybox
from common.env_utils.linear_shading import LINEAR_WORKFLOW
from common.env_utils.object_annotations import PROCTHOR_ROOT
from common.env_utils.procthor_hab_fixed import PROCTHOR_FIXED_ROOT, srgb_to_linear
from common.env_utils.procthor_houses import skybox_ids
from common.utils.coco_utils import decoded_mask, rle_from_json
from common.utils.plot_utils import make_mosaic
from procthor_house import TESTDUMP_DIR, scene_dir, skybox_dir, views_json

# a per-light unit making the ambient components bright but unsaturated, whatever their light count
_AMBIENT_UNIT, _POINT_UNIT = 3.0 / AMBIENT_LIGHT_COUNT, 5.0
_SATURATED = 0.98
_BLOCK = 64
Images = Dict[str, np.ndarray]


def scene_instance(scene: str) -> dict:
    """ai2thor-hab's scene instance of scene."""
    return json.loads(next(Path(PROCTHOR_ROOT, "configs", "scenes").glob(f"ProcTHOR/*/{scene}.scene_instance.json")).read_text())


def write_dataset(root: Path, scene: str, instance: dict, pbr: dict) -> str:
    """A scene dataset config under root of scene alone, placed as instance, its objects procthor_hab_fixed.py's, lit by the
    default light setup, shaded by pbr."""
    (root / "pbr").mkdir(parents=True, exist_ok=True)
    (root / "scenes").mkdir(exist_ok=True)
    pbr_path = root / "pbr" / "shading.pbr_config.json"
    pbr_path.write_text(json.dumps(pbr))
    (root / "scenes" / f"{scene}.scene_instance.json").write_text(json.dumps({**instance, "default_lighting": "", "default_pbr_shader_config": str(pbr_path)}))
    dataset = {
        "stages": {"paths": {".json": [str(next(Path(PROCTHOR_FIXED_ROOT, "stages").glob(f"ProcTHOR/*/{scene}.stage_config.json")).parent)]}},
        "objects": {"paths": {".json": [os.path.join(PROCTHOR_FIXED_ROOT, "objects")]}},
        "pbr_ibl_configs": {"paths": {".json": ["pbr"]}}, "scene_instances": {"paths": {".json": ["scenes"]}},
    }
    config_path = root / "shading.scene_dataset_config.json"
    config_path.write_text(json.dumps(dataset))
    return str(config_path)


def simulator(dataset_config: str, scene: str, camera: dict) -> habitat_sim.Simulator:
    """A simulator of scene with one rgb camera, its ambient occlusion on as common/config/hssd-hab/default.yaml has it."""
    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_dataset_config_file, backend.scene_id, backend.enable_physics, backend.enable_hbao = dataset_config, scene, True, True
    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid, rgb.sensor_type, rgb.resolution, rgb.hfov = "rgb", habitat_sim.SensorType.COLOR, [camera["image_size"]] * 2, camera["hfov_deg"]
    rgb.near = OmegaConf.load("common/config/hssd-hab/default.yaml").habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.near
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = [rgb]
    return habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent]))


def rendered(sim: habitat_sim.Simulator, camera: dict) -> np.ndarray:
    """sim's rgb in [0, 1] from a camera record's pose: the camera posed itself, the agent body unpitched below it."""
    pose = habitat_sim.SixDOFPose(position=np.array(camera["camera_position"]), rotation=np.quaternion(*camera["camera_rotation_wxyz"]))
    state = habitat_sim.AgentState(position=np.array(camera["agent_position"]), sensor_states={"rgb": pose})
    sim.get_agent(0).set_state(state, infer_sensor_states=False)
    return sim.get_sensor_observations()["rgb"][:, :, :3] / 255.0


def renders(dataset_config: str, scene: str, lights: List[LightInfo], views: list) -> Images:
    sim = simulator(dataset_config, scene, views[0]["camera"])
    sim.set_light_setup(lights, DEFAULT_LIGHTING_KEY)
    images = {view["name"]: rendered(sim, view["camera"]) for view in views}
    sim.close()
    return images


def fitted_lights(scene: str, fitted: dict) -> List[LightInfo]:
    """lighting.py's procthor_lights with fitted's values."""
    return ambient(fitted["ambient"][scene_skybox(scene)]) + point_lights(scene, np.array(fitted["point_gain"]))


def component_renders(scene: str, views: list) -> Dict[str, Images]:
    """scene's views lit by each ambient group alone at _AMBIENT_UNIT white, and by its point lights alone at gain _POINT_UNIT, in linear light."""
    linear = write_dataset(scene_dir(scene) / "datasets" / "linear_output", scene, scene_instance(scene), {**LINEAR_WORKFLOW, "map_output_to_srgb": False})
    components = {group: renders(linear, scene, ambient_lights(group, [_AMBIENT_UNIT] * 3), views) for group in AMBIENT_DIRECTIONS}
    return {**components, "point": renders(linear, scene, point_lights(scene, _POINT_UNIT), views)}


def unity_frames(scene: str, variant: str, views: list, frames_dir: Path = None) -> Images:
    """unity_render.py's frames of scene's views, or those under frames_dir (skybox_render.py's)."""
    frames_dir = frames_dir or scene_dir(scene)
    return {view["name"]: np.asarray(Image.open(frames_dir / f"unity_{variant}_{view['name']}.png").convert("RGB")) / 255.0 for view in views}


def unclipped_masks(scene: str, views: list, components: Dict[str, Images]) -> Dict[str, np.ndarray]:
    """Per view, the pixels below _SATURATED in Unity's full frame and in every component render."""
    image_sets = [*components.values(), unity_frames(scene, "full", views)]
    return {view["name"]: np.all([images[view["name"]].max(axis=2) < _SATURATED for images in image_sets], axis=0) for view in views}


def block_means(array: np.ndarray) -> np.ndarray:
    """(H, W, C) array's mean over each _BLOCK-pixel square, as (H * W / _BLOCK ** 2, C)."""
    height, width, channels = array.shape
    return array.reshape(height // _BLOCK, _BLOCK, width // _BLOCK, _BLOCK, channels).mean(axis=(1, 3)).reshape(-1, channels)


def pixels(images: Images, masks: Dict[str, np.ndarray]) -> np.ndarray:
    """(N, 3) mean colors of images' _BLOCK-pixel squares lying wholly under masks, over every view: per pixel, texture and
    edge mismatches act as noise on the components, which shrinks least-squares gains (Train-5 fit 2x too dark)."""
    return np.concatenate([block_means(images[name])[block_means(mask[:, :, None].astype(float))[:, 0] == 1] for name, mask in masks.items()])


def linear_pixels(images: Images, masks: Dict[str, np.ndarray]) -> np.ndarray:
    """pixels of sRGB images, decoded to linear first."""
    return pixels({name: srgb_to_linear(image) for name, image in images.items()}, masks)


def fit_samples(scene: str, views: list) -> dict:
    """scene's unclipped pixels, linear: Unity's ambient_only under each skybox, its full minus ambient_only, and each
    component render."""
    components = component_renders(scene, views)
    masks = unclipped_masks(scene, views, components)
    return {
        "skybox_targets": {skybox: linear_pixels(unity_frames(scene, "ambient_only", views, skybox_dir(scene, skybox)), masks) for skybox in skybox_ids()},
        "point_target": linear_pixels(unity_frames(scene, "full", views), masks) - linear_pixels(unity_frames(scene, "ambient_only", views), masks),
        **{name: pixels(images, masks) for name, images in components.items()},
    }


def fit_gains(target: np.ndarray, *components: np.ndarray) -> np.ndarray:
    """(len(components), 3) per-channel least-squares gains g of (N, 3) arrays: target_c ~ sum_k g_kc components[k]_c."""
    return np.stack([np.linalg.lstsq(np.stack([component[:, channel] for component in components], axis=1), target[:, channel], rcond=None)[0] for channel in range(3)], axis=1)


def fit_ambient(target: np.ndarray, components: Dict[str, np.ndarray]) -> Dict[str, list]:
    """The color of each ambient group best fitting target."""
    gains = fit_gains(target, *(components[group] for group in AMBIENT_DIRECTIONS))
    return {group: (gain * _AMBIENT_UNIT).tolist() for group, gain in zip(AMBIENT_DIRECTIONS, gains)}


def fit(samples: List[dict]) -> dict:
    """Each skybox's ambient colors and the point gain best fitting every sample set at once."""
    stacked = {key: np.concatenate([sample[key] for sample in samples]) for key in samples[0] if key != "skybox_targets"}
    return {
        "ambient": {skybox: fit_ambient(np.concatenate([sample["skybox_targets"][skybox] for sample in samples]), stacked) for skybox in skybox_ids()},
        "point_gain": (fit_gains(stacked["point_target"], stacked["point"])[0] * _POINT_UNIT).tolist(),
    }


def view_errors(images: Images, unity: Images) -> List[float]:
    """Each view's mean absolute error to unity, in 0-255 levels, over unity's unsaturated pixels."""
    return [255 * float(np.abs(images[name] - unity[name])[unity[name].max(axis=2) < _SATURATED].mean()) for name in unity]


def instance_error(images: Images, unity: Images, views: list) -> float:
    """Mean absolute error, in 0-255 levels, between images' and unity's mean color of each view's ground-truth instances."""
    errors = []
    for view in views:
        for instance in view["instances"]:
            mask = decoded_mask(rle_from_json(instance["segmentation"]))
            errors.append(255 * np.abs(images[view["name"]][mask].mean(axis=0) - unity[view["name"]][mask].mean(axis=0)).mean())
    return float(np.mean(errors))


def report(scene: str, role: str, views: list, fitted: dict) -> None:
    """Prints scene's current and calibrated errors to Unity and saves their mosaic with Unity's as its calibrated.png."""
    srgb = write_dataset(scene_dir(scene) / "datasets" / "srgb_output", scene, scene_instance(scene), LINEAR_WORKFLOW)
    results = {
        "current": {view["name"]: np.asarray(Image.open(scene_dir(scene) / f"habitat_{view['name']}.png").convert("RGB")) / 255.0 for view in views},
        "calibrated": renders(srgb, scene, fitted_lights(scene, fitted), views),
        "unity": unity_frames(scene, "full", views),
    }
    for label in ("current", "calibrated"):
        errors = view_errors(results[label], results["unity"])
        print(f"{scene} ({role}) {label:10s} view MAE {[round(error, 1) for error in errors]} mean {np.mean(errors):.1f} | instance color MAE {instance_error(results[label], results['unity'], views):.1f}")
    tiles = [(f"{label} {view['name']}", (255 * results[label][view["name"]]).astype(np.uint8)) for label in results for view in views]
    make_mosaic(tiles, N_cols=len(views), target_size=4_000_000).save(scene_dir(scene) / "calibrated.png")


def main(fit_scenes: list, test_scenes: list) -> None:
    views = {scene: json.loads(views_json(scene).read_text()) for scene in fit_scenes + test_scenes}
    fitted = fit([fit_samples(scene, views[scene]) for scene in fit_scenes])
    print("fitted", json.dumps(fitted))
    (TESTDUMP_DIR / "calibration.json").write_text(json.dumps({"fit_scenes": fit_scenes, **fitted}, indent=1))
    for scene in fit_scenes + test_scenes:
        report(scene, "fit" if scene in fit_scenes else "test", views[scene], fitted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", nargs="+", required=True, help="Scenes the lights are fit on.")
    parser.add_argument("--test", nargs="*", default=[], help="Held-out scenes, only scored.")
    args = parser.parse_args()
    main(args.fit, args.test)
