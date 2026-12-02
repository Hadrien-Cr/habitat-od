"""Records one scene's shots of a K-shot collection config (habitat_fewshot_od/experiment_readme.md, Collect; e.g.
config/small_k_shots.yaml) under <raw_root>/<run_name>/<scene>/: each [scene, handle] shot of the scene is resolved to
its simulator object (asserted of its listed class), common/env_utils/view_proposal.py proposes its poses, and they are
rendered best first, at most max_renders, until top_m are verified: the object passes the ground-truth sensor's
filters, its box stays off the image border, and at least min_visible_share of its surface points project onto its own
mask. Of those, views_per_object are kept, greedily covering its surface from different angles
(common/utils/retrieval.py's greedy_coverage), views where it is its class's only object first. Every kept view is a frame
saved as collect_test.py saves an evaluation scene's (common/utils/raw_scene.py): its rgb as frames/<frame_id>.png and
every valid ground-truth instance of it, the shot's object among them, in ground_truth_views.json, so a build can label
the shots' objects only or their whole frames. scene.json, written last, lists the scene's shots: each one's object id
in that ground truth, its world box and, per view in selection order, its frame id, box, camera, proposal, the classes
with any pixel in the frame and those the filters dropped an instance of, or the reason it failed. <raw_root>/<run_name>/mosaics/<class>.png shows every saved shot
of a class over the recorded scenes so far, one tile per shot, its first view with its box drawn, remade for each class
of the scene; <raw_root>/<run_name>/mosaics.png, every class's, one row per class in the config's order, each shot by its first
view, is made once every scene of the config is recorded, by the call that finds them all done. One
scene per call, on the GPU its caller's CUDA_VISIBLE_DEVICES names; a scene with its scene.json is skipped unless --overwrite. The run's first call saves the config,
view_proposal's defaults filled in and its kept classes, which the ground truth's class ids index, added as classes, as <raw_root>/<run_name>/config.yaml, and a call with another config fails.

Usage:
  export BASE_DIR=$(pwd) PYTHONNOUSERSITE=1  # HABITAT_DATA already exported, see INSTALL.MD
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python habitat_fewshot_od/collect_shots.py ProcTHOR-Train-5 habitat_fewshot_od/config/small_k_shots.yaml
"""
import argparse
import itertools
import json
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import quaternion
import trimesh
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from common.env_utils.env_base import ExplorationEnv, build_env, sensor_geometry
from common.env_utils.object_annotations import get_all_objects, kept_classes_from_args, object_world_mesh
from common.env_utils.sense import ground_truth_instances, is_valid_info, target_instances
from common.env_utils.view_proposal import (
    CameraModel, ObjectBox, PoseCandidate, Surroundings, ViewProposalConfig, agent_state, camera_of, propose_poses, visible_points,
)
from common.utils.coco_utils import write_json
from common.utils.plot_utils import PNG_COMPRESS_LEVEL, chunked, rows_mosaic
from common.utils.projection_utils import viewing_angles
from common.utils.raw_scene import FRAMES_DIR, RECORD_JSON, is_recorded, raw_scene_dir, save_annotated_frames, save_run_config, save_views
from common.utils.retrieval import ViewSelection, greedy_coverage

MOSAICS_DIR = "mosaics"
MOSAICS_PNG = "mosaics.png"
_MOSAIC_COLUMNS = 5
_MOSAIC_TILE_PX = 512  # a run-wide mosaic holds every shot of a run, thousands of tiles
_BOX_COLOR = (255, 0, 255)


def scene_shots(cfg: DictConfig, scene: str) -> List[Tuple[str, str]]:
    """(class, handle) of every cfg.shots entry in scene."""
    return [(class_name, handle) for class_name, shots in cfg.shots.items() for shot_scene, handle in shots if shot_scene == scene]


def camera_model(habitat_cfg, image_size: int) -> CameraModel:
    agent = habitat_cfg.habitat.simulator.agents.main_agent
    return CameraModel(sensor_geometry(habitat_cfg)[0], image_size, agent.sim_sensors.rgb_sensor.position[1], agent.radius)


@dataclass(frozen=True)
class ShotObject:
    object_id: int
    class_id: int
    surface_points: np.ndarray


@dataclass(frozen=True)
class VerifiedView:
    candidate: PoseCandidate
    obs: dict
    points: np.ndarray  # indices of the shot object's surface points visible in obs


def shows_in_full(obs: dict, object_id: int) -> bool:
    """Whether obs shows object_id past the sensor's area and visibility filters, its box off the image border."""
    instances = target_instances(obs, {object_id})
    if not len(instances):
        return False
    x0, y0, x1, y1 = instances.pred_boxes.tensor[0].tolist()
    height, width = instances.image_size
    return x0 > 0 and y0 > 0 and x1 < width and y1 < height


def object_mask(obs: dict, object_id: int) -> np.ndarray:
    """object_id's rendered mask in obs, filtered or not, all False when it shows nowhere."""
    instances = obs["bbsgt"]["instances"]
    masks = instances.pred_masks.reshape(len(instances), *instances.image_size).numpy()
    return next((mask for mask, info in zip(masks, instances.infos) if info["object_id"] == object_id), np.zeros(instances.image_size, dtype=bool))


def verified_views(env: ExplorationEnv, surroundings: Surroundings, candidates: List[PoseCandidate], shot_object: ShotObject, cfg: ViewProposalConfig) -> List[VerifiedView]:
    """The first cfg.top_m of candidates, rendered in order, at most cfg.max_renders, that show_in_full shot_object at
    least cfg.min_visible_share visible, each with its visible share and render count set."""
    views = []
    for renders, candidate in enumerate(candidates[:cfg.max_renders], start=1):
        obs, _, _, _ = env.teleport(agent_state(candidate, surroundings.camera_model, list(env.get_agent_state().sensor_states)))
        points = visible_points(shot_object.surface_points, object_mask(obs, shot_object.object_id), candidate, surroundings.camera_model)
        share = len(points) / len(shot_object.surface_points)
        if share >= cfg.min_visible_share and shows_in_full(obs, shot_object.object_id):
            views.append(VerifiedView(replace(candidate, visible_share=share, renders=renders), obs, points))
        if len(views) == cfg.top_m:
            break
    return views


def shows_class_alone(obs: dict, shot_object: ShotObject) -> bool:
    """Whether no other object of shot_object's class has a pixel in obs."""
    instances = obs["bbsgt"]["instances"]
    return not any(class_id == shot_object.class_id and info["object_id"] != shot_object.object_id for class_id, info in zip(instances.pred_classes.tolist(), instances.infos))


def select_views(views: List[VerifiedView], shot_object: ShotObject, camera_model: CameraModel, n_views: int) -> List[VerifiedView]:
    """Up to n_views of views seeing shot_object's surface points from different angles (greedy_coverage, weighted by
    proposal score), those where it is its class's only object first."""
    alone = [shows_class_alone(view.obs, shot_object) for view in views]
    selected = []
    for group in ([view for view, is_alone in zip(views, alone) if is_alone], [view for view, is_alone in zip(views, alone) if not is_alone]):
        elements = [(view.points, viewing_angles(shot_object.surface_points[view.points], camera_of(view.candidate, camera_model))) for view in group]
        chosen = greedy_coverage(elements, np.array([view.candidate.score for view in group]), ViewSelection(k=n_views - len(selected)))
        selected += [group[index] for index in chosen]
    return selected


def box_json(box: ObjectBox) -> dict:
    return {"center": box.center.tolist(), "extents": box.extents.tolist(), "rotation": box.rotation.tolist()}


def _class_names(classes: list, class_ids: Iterable[int]) -> List[str]:
    return sorted({classes[class_id] for class_id in class_ids} - {"unknown"})


def view_json(classes: list, surroundings: Surroundings, candidate: PoseCandidate, obs: dict, object_id: int) -> dict:
    """The modal xyxy box of object_id in candidate's view obs, the view's camera and proposal, and which of classes, the
    simulator's, have any pixel in it, and an instance in it that the ground truth leaves out."""
    instances = obs["bbsgt"]["instances"]
    class_ids = instances.pred_classes.tolist()
    return {
        "bbox": target_instances(obs, {object_id}).pred_boxes.tensor[0].tolist(),
        "camera": {
            **asdict(surroundings.camera_model), "agent_position": candidate.position.tolist(),
            "camera_position": camera_of(candidate, surroundings.camera_model).tolist(), "camera_rotation_wxyz": quaternion.as_float_array(candidate.rotation).tolist(),
        },
        "proposal": {name: getattr(candidate, name) for name in ("fill", "bearing_deg", "pitch_deg", "area_score", "score", "visible_share", "renders")},
        "present_classes": _class_names(classes, class_ids),
        "unlabelled_classes": _class_names(classes, (class_id for class_id, info in zip(class_ids, instances.infos) if not is_valid_info(info))),
    }


def selected_views_at_heights(env: ExplorationEnv, surroundings: Surroundings, mesh: trimesh.Trimesh, shot_object: ShotObject, cfg: ViewProposalConfig) -> Tuple[ObjectBox, int, Optional[Tuple[Surroundings, List[VerifiedView]]]]:
    """mesh's ObjectBox, the number of candidates rendered before the views, and the selected views of shot_object at
    the first sensor height, raised by each of cfg.height_offsets_m in turn, with any verified view (with the
    surroundings its sensor stood in), None if none."""
    rendered = 0
    for offset in cfg.height_offsets_m:
        raised = replace(surroundings, camera_model=replace(surroundings.camera_model, sensor_height=surroundings.camera_model.sensor_height + offset))
        box, candidates = propose_poses(raised, mesh, shot_object.surface_points, cfg)
        views = verified_views(env, raised, candidates, shot_object, cfg)
        if views:
            return box, rendered, (raised, select_views(views, shot_object, raised.camera_model, cfg.views_per_object))
        rendered += min(len(candidates), cfg.max_renders)
    return box, rendered, None


def collect_shot(env: ExplorationEnv, surroundings: Surroundings, shot: Tuple[str, str], cfg: ViewProposalConfig) -> Tuple[dict, List[dict]]:
    """shot's (class, handle) record and its views' observations, none when it failed."""
    class_name, handle = shot
    obj = next(obj for obj in get_all_objects(env.get_sim()) if obj.handle == handle)
    annotation = env.get_object_annotation()
    class_id = annotation.obj_id_to_class_id[obj.object_id]
    assert annotation.classes[class_id] == class_name, f"{handle} is not a {class_name}"
    record = {"handle": handle, "class": class_name, "object_id": obj.object_id, "views": []}
    mesh = object_world_mesh(obj)
    if mesh is None:
        return {**record, "status": "failed", "reason": "no render mesh on disk"}, []
    shot_object = ShotObject(obj.object_id, class_id, trimesh.sample.sample_surface(mesh, cfg.n_surface_points, seed=0)[0])
    box, rendered, selected = selected_views_at_heights(env, surroundings, mesh, shot_object, cfg)
    if selected is None:
        reason = f"none of {rendered} rendered candidates verified" if rendered else "no geometric candidate"
        return {**record, "status": "failed", "reason": reason, "object_box": box_json(box)}, []
    raised, views = selected
    view_records = [view_json(annotation.classes, raised, view.candidate, view.obs, obj.object_id) for view in views]
    return {**record, "status": "ok", "object_box": box_json(box), "views": view_records}, [view.obs for view in views]


def boxed_shot(view: dict, label: str, rgb: np.ndarray) -> Tuple[str, np.ndarray]:
    x0, y0, x1, y1 = (int(value) for value in view["bbox"])
    return label, cv2.rectangle(rgb.copy(), (x0, y0), (x1, y1), _BOX_COLOR, 4)


def _view_tile(raw_dir: Path, record: dict, view: dict) -> Tuple[str, np.ndarray]:
    """record's view, saved under raw_dir, its box drawn, at most _MOSAIC_TILE_PX a side."""
    rgb = np.asarray(Image.open(raw_dir / FRAMES_DIR / f"{view['frame_id']}.png"))
    label, boxed = boxed_shot(view, f"{record['class']} {record['handle']}", rgb)
    tile = Image.fromarray(boxed)
    tile.thumbnail((_MOSAIC_TILE_PX, _MOSAIC_TILE_PX))
    return label, np.asarray(tile)


def shot_tiles(run_dir: Path, classes: List[str]) -> Dict[str, List[Tuple[str, np.ndarray]]]:
    """Every saved shot of classes in run_dir's recorded scenes as one tile, its first view, by class."""
    records = [(path.parent, record) for path in sorted(run_dir.glob(f"*/{RECORD_JSON}")) for record in json.loads(path.read_text())["shots"]]
    tiles = defaultdict(list)
    for raw_dir, record in records:
        if record["status"] == "ok" and record["class"] in classes:
            tiles[record["class"]].append(_view_tile(raw_dir, record, record["views"][0]))
    return tiles


def save_class_mosaics(run_dir: Path, classes: List[str]) -> None:
    """run_dir/mosaics/<class>.png of each of classes (removed when it has no saved shot), one tile per shot, its first
    view, _MOSAIC_COLUMNS shots a row."""
    (run_dir / MOSAICS_DIR).mkdir(exist_ok=True)
    for class_name in classes:
        mosaic_path, tiles = run_dir / MOSAICS_DIR / f"{class_name}.png", shot_tiles(run_dir, [class_name])[class_name]
        if tiles:
            rows_mosaic(chunked(tiles, _MOSAIC_COLUMNS)).save(mosaic_path, compress_level=PNG_COMPRESS_LEVEL)
        else:
            mosaic_path.unlink(missing_ok=True)


def save_run_mosaic(run_dir: Path, classes: List[str]) -> None:
    """run_dir/mosaics.png, one row per class of classes, each shot by its first view."""
    tiles = shot_tiles(run_dir, classes)
    mosaic = rows_mosaic([tiles[class_name] for class_name in classes if tiles[class_name]])
    if mosaic is not None:
        mosaic.save(run_dir / MOSAICS_PNG, compress_level=PNG_COMPRESS_LEVEL)


def open_scene(scene: str, cfg: DictConfig, max_steps: int) -> Tuple[ExplorationEnv, Surroundings]:
    """The reset ExplorationEnv of scene, as a collection config cfg sets it up, and its Surroundings."""
    env, habitat_cfg = build_env(scene, cfg.seed, max_steps, cfg.object_params, cfg.input_image_size)
    env.reset(env.episodes[0], rng=np.random.default_rng(cfg.seed))
    return env, Surroundings(env.get_sim(), camera_model(habitat_cfg, cfg.input_image_size))


def shot_frames(env: ExplorationEnv, surroundings: Surroundings, shot: Tuple[str, str], cfg: DictConfig, frame_ids: Iterator[int]) -> Tuple[dict, list]:
    """shot's record, its views numbered by frame_ids, and their frames: (frame id, rgb, whole ground truth of cfg's classes)."""
    record, observations = collect_shot(env, surroundings, shot, ViewProposalConfig(**cfg.view_proposal))
    vocabulary = env.get_object_annotation().classes
    frames = [(next(frame_ids), obs["rgb"][:, :, :3], ground_truth_instances(obs, vocabulary, list(cfg.classes))) for obs in observations]
    print(f"{shot[1]} {record['class']}: {record['status']} {record.get('reason', '')}")
    return {**record, "views": [{"frame_id": frame_id, **view} for (frame_id, _, _), view in zip(frames, record["views"])]}, frames


def collect_scene(scene: str, cfg: DictConfig, raw_dir: Path) -> None:
    """Collects every shot of scene afresh under raw_dir, its views' frames and their whole ground truth, its scene.json last."""
    shutil.rmtree(raw_dir, ignore_errors=True)
    shots, proposal_cfg = scene_shots(cfg, scene), ViewProposalConfig(**cfg.view_proposal)
    env, surroundings = open_scene(scene, cfg, proposal_cfg.max_renders * len(proposal_cfg.height_offsets_m) * len(shots))
    frame_ids, records, ground_truth_views = itertools.count(), [], []
    for shot in shots:
        record, frames = shot_frames(env, surroundings, shot, cfg, frame_ids)
        ground_truth_views += save_annotated_frames(raw_dir, frames)
        records.append(record)
    env.close()
    save_views(raw_dir, ground_truth_views)
    write_json(raw_dir / RECORD_JSON, {"scene": scene, "shots": records})


def main(args: argparse.Namespace) -> None:
    cfg = OmegaConf.load(args.config)
    cfg.view_proposal = asdict(ViewProposalConfig(**cfg.view_proposal))
    cfg.classes = kept_classes_from_args(cfg.object_params)
    raw_dir = raw_scene_dir(cfg, args.scene)
    save_run_config(raw_dir.parent, cfg)
    if is_recorded(raw_dir) and not args.overwrite:
        print(f"{args.scene} already recorded in {raw_dir}, skipped (--overwrite recollects it)")
    else:
        collect_scene(args.scene, cfg, raw_dir)
        save_class_mosaics(raw_dir.parent, sorted({class_name for class_name, _ in scene_shots(cfg, args.scene)}))
    if all(is_recorded(raw_scene_dir(cfg, scene)) for scene in {scene for shots in cfg.shots.values() for scene, _ in shots}):
        save_run_mosaic(raw_dir.parent, list(cfg.shots))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", help="Train scene whose shots to collect, e.g. ProcTHOR-Train-5.")
    parser.add_argument("config", help="K-shot collection config: run_name, raw_root, seed, input_image_size, object_params, view_proposal, shots.")
    parser.add_argument("--overwrite", action="store_true", help="Recollect the scene even if its record is complete.")
    main(parser.parse_args())
