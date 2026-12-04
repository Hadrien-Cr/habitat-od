"""Turns a concept-graph mapping record (collect.py's, or any explore_train.py raw record) into an annotation graph, in
the spirit of SPAM (arXiv 2404.11426): each resolved object is a node, a 3D track of its detections, whose oracle label
would propagate to every view of it, and each pair of objects closer than _EDGE_RADIUS an edge, a merge-or-split
decision. The objects are resolved, filtered and classified as habitat_embodied_sl/build_dataset.py does
(classified_map, every recorded class kept); each node gets the agent-side uncertainty signals a selection can rank it
by, each in [0, 1], higher meaning more worth annotating:
  miss_fraction         share of the frames showing the object in which it was not detected
  foreground_entropy    binary entropy (bits) of its foreground score, detection rate x objectness: "is it an object"
  class_entropy         entropy of its mean view class probabilities (size-masked), over log(classes)
  margin                1 - (top-1 - top-2) of those probabilities
  view_disagreement     share of its views whose own top class is not the object's
  class_switches        share of consecutive views (frame order) whose top class changes
  mutual_information    class_entropy - the mean entropy of its views (BALD across views)
  edge_uncertainty      SPAM's node uncertainty over edges: the max binary entropy of p(same object) over its edges,
                        p = sigmoid((region-embedding similarity - adjacent_visual_sim_thresh) / _EDGE_TEMPERATURE)
and, from the simulator's ground truth, what the oracle would fix by labelling it (false_positive, wrong_class or
correct, matched_ground_truth's 3D box IoU >= 0.25), with the observable ground truths no node matches (missed). Writes,
under outputs/graphs/<scene>/: graph.json and up to _MAX_THUMBNAILS view crops per node under views/, for
graph_viewer.html; scene_context.json, its 3D map's context layers: colored point cloud, ground-truth mesh, fused beliefs and
ground-truth objects (scene_context.py); and
timeline.json, the fusion replayed step by step (timeline.py), with its frames/ and instances/ images, for timeline.html.

Usage (Detic classifies on the GPU CUDA_VISIBLE_DEVICES names):
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python tests/test_explore_annotate/build_graph.py \
      tests/test_explore_annotate/outputs/raw/test_collect_al_200steps/ProcTHOR-Train-0
  python -m http.server 8765 -d tests/test_explore_annotate  # then open localhost:8765/graph_viewer.html or timeline.html
"""
import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch  # before habitat's modules, or CLIP's torch.jit.load aborts (free(): invalid pointer)
from scipy.spatial import KDTree
from torch.distributions import Bernoulli, Categorical
from tqdm import tqdm

from common.env_utils.object_annotations import PROCTHOR_100C_SIZES_PATH, class_size_ranges
from common.utils.concept_graph import ResolveConfig, object_size_ranges, plausible_class_probs
from common.utils.eval_utils import GroundTruthObjects, matched_ground_truth
from common.utils.image_memory import frames_showing
from common.utils.raw_scene import RawScene, load_raw_scene, load_run_config
from common.utils.similarity_utils import bounds_intersection_matrix, visual_similarity_matrix, within_radius
from common.vision.detector import build_detector
from habitat_embodied_sl.build_dataset import ClassifiedMap, classified_map, observable_ground_truth_dataset
from scene_context import belief_cloud_record, ground_truth_cloud_record, mesh_record, rgb_cloud_record
from resolution import belief_fates
from timeline import FusionReplay, object_rgb, replay_step, save_thumbnail

OUTPUT_DIR = Path(__file__).parent / "outputs"
_MAX_POINTS = 400
_MAX_THUMBNAILS = 8
_TOP_CLASSES = 5
_EDGE_RADIUS = 0.1
_EDGE_TEMPERATURE = 0.05


def bernoulli_entropy(probability: float) -> float:
    """Bits of entropy of a yes/no decision of the given probability, SPAM's uncertainty (its Eq. 1)."""
    return float(Bernoulli(probs=torch.tensor(probability).clamp(1e-6, 1 - 1e-6)).entropy()) / math.log(2)


def normalized_entropy(probs: torch.Tensor) -> float:
    return float(Categorical(probs=probs).entropy()) / math.log(len(probs))


@dataclass(frozen=True)
class SceneGraphInputs:
    """What every node is built from: the classified map, its record, the size ranges classes are masked with, and the
    resolved objects' ground-truth matches."""

    cmap: ClassifiedMap
    raw: RawScene
    size_ranges: Dict[int, Dict[str, tuple]]
    matches: Dict[int, int]
    classes: list


def class_signals(view_probs: Dict[int, torch.Tensor], object_class: int, dimensions: np.ndarray, size_ranges: dict) -> dict:
    """The object's class-uncertainty signals from its views' size-masked, renormalized class probabilities, frame-ordered."""
    masked = [plausible_class_probs({frame_id: probs}, dimensions, size_ranges) for frame_id, probs in sorted(view_probs.items())]
    views = torch.stack([probs / probs.sum() for probs in masked])
    mean, view_classes = views.mean(dim=0), views.argmax(dim=1)
    top_two = mean.topk(2).values
    class_entropy = normalized_entropy(mean)
    return {
        "class_entropy": class_entropy,
        "margin": float(1 - (top_two[0] - top_two[1])),
        "view_disagreement": float((view_classes != object_class).float().mean()),
        "class_switches": float((view_classes[1:] != view_classes[:-1]).float().mean()) if len(views) > 1 else 0.0,
        "mutual_information": max(0.0, class_entropy - float(np.mean([normalized_entropy(probs) for probs in views]))),
    }


def detection_record(inputs: SceneGraphInputs, object_id: int) -> dict:
    """The object's detection counts over the frames raytraced to show it, its objectness, and its miss_fraction and
    foreground_entropy signals."""
    source = inputs.cmap.sources[object_id]
    visible = set(frames_showing(inputs.cmap.raytraced, object_id))
    num_detected = len(source.detected_frames & visible)
    detection_rate = num_detected / len(visible)
    return {
        "num_visible": len(visible), "num_detected": num_detected, "objectness": round(source.objectness, 4),
        "signals": {"miss_fraction": 1 - detection_rate, "foreground_entropy": bernoulli_entropy(detection_rate * source.objectness)},
    }


def view_records(inputs: SceneGraphInputs, object_id: int, dimensions: np.ndarray, views_dir: Path) -> List[dict]:
    """One record per view of the object, frame-ordered: its top class and probability, whether the object was detected
    there, and the thumbnail saved under views_dir of up to _MAX_THUMBNAILS of them, evenly spaced."""
    view_probs = dict(sorted(inputs.cmap.view_probs[object_id].items()))
    frame_ids = list(view_probs)
    thumbnailed = {frame_ids[index] for index in np.linspace(0, len(frame_ids) - 1, min(_MAX_THUMBNAILS, len(frame_ids))).astype(int)}
    records = []
    for frame_id, probs in view_probs.items():
        masked = plausible_class_probs({frame_id: probs}, dimensions, inputs.size_ranges)
        thumbnail = save_thumbnail(*inputs.cmap.views[object_id][frame_id], views_dir / f"o{object_id}_f{frame_id}.jpg") if frame_id in thumbnailed else None
        records.append({
            "frame": frame_id, "class": inputs.classes[int(masked.argmax())], "prob": round(float(masked.max() / masked.sum()), 3),
            "detected": frame_id in inputs.cmap.sources[object_id].detected_frames, "thumbnail": thumbnail,
        })
    return records


def oracle_record(inputs: SceneGraphInputs, object_id: int, object_class: int) -> dict:
    """What labelling the object would fix: false_positive when it matches no ground truth, wrong_class when its match's
    class is another, else correct."""
    match = inputs.matches.get(object_id)
    if match is None:
        return {"error": "false_positive", "gt_class": None, "gt_object_id": None}
    gt_class = int(inputs.raw.ground_truth.class_ids[match])
    return {
        "error": "correct" if gt_class == object_class else "wrong_class",
        "gt_class": inputs.classes[gt_class], "gt_object_id": int(inputs.raw.ground_truth.object_ids[match]),
    }


def node_record(inputs: SceneGraphInputs, object_id: int, object_class: int, rng: np.random.Generator, views_dir: Path) -> dict:
    """The object's node: class and top classes, subsampled points, uncertainty signals, views and oracle record."""
    points = inputs.cmap.resolved.resolved_object_points(object_id)
    dimensions = np.ptp(points, axis=0)
    scores = inputs.cmap.resolved.resolved_logits[object_id]
    top = scores.topk(_TOP_CLASSES)
    detection = detection_record(inputs, object_id)
    return {
        "id": object_id, "class": inputs.classes[object_class], "score": round(float(scores.max()), 4),
        "top_classes": [[inputs.classes[int(index)], round(float(value), 4)] for value, index in zip(top.values, top.indices)],
        "num_points": len(points), "box": [points.min(axis=0).round(3).tolist(), points.max(axis=0).round(3).tolist()],
        "points": points[rng.choice(len(points), min(_MAX_POINTS, len(points)), replace=False)].round(3).tolist(),
        "num_detections": inputs.cmap.sources[object_id].object_num_dets, **detection,
        "signals": {**detection["signals"], **class_signals(inputs.cmap.view_probs[object_id], object_class, dimensions, inputs.size_ranges)},
        "views": view_records(inputs, object_id, dimensions, views_dir),
        "oracle": oracle_record(inputs, object_id, object_class),
    }


def graph_edges(inputs: SceneGraphInputs, object_ids: List[int], adjacent_sim: float) -> List[dict]:
    """One edge per pair of objects whose points come within _EDGE_RADIUS: their region-embedding similarity and the
    binary entropy of p(same object), centred on the resolve's adjacent-part merge threshold adjacent_sim."""
    clouds = [inputs.cmap.resolved.resolved_object_points(object_id) for object_id in object_ids]
    features = torch.stack([inputs.cmap.sources[object_id].region_feature for object_id in object_ids])
    similarity = visual_similarity_matrix(features, features).numpy()
    near = np.triu(bounds_intersection_matrix(clouds, clouds, _EDGE_RADIUS), k=1)
    pairs = [(a, b) for a, b in zip(*np.nonzero(near)) if within_radius(KDTree(clouds[b]), clouds[a], _EDGE_RADIUS).any()]
    return [
        {
            "source": object_ids[a], "target": object_ids[b], "similarity": round(float(similarity[a, b]), 4),
            "uncertainty": bernoulli_entropy(float(torch.sigmoid(torch.tensor((similarity[a, b] - adjacent_sim) / _EDGE_TEMPERATURE)))),
        }
        for a, b in pairs
    ]


def ground_truth_records(inputs: SceneGraphInputs) -> List[dict]:
    """The observable ground truths (observable_ground_truth_dataset), each with whether some node matches it."""
    observable = GroundTruthObjects.from_annotations(observable_ground_truth_dataset(inputs.raw)["annotations"])
    matched = {int(inputs.raw.ground_truth.object_ids[match]) for match in inputs.matches.values()}
    return [
        {"class": inputs.classes[int(class_id)], "object_id": int(object_id), "box": box.round(3).tolist(), "matched": int(object_id) in matched}
        for class_id, box, object_id in zip(observable.class_ids, observable.boxes, observable.object_ids)
    ]


def with_edge_uncertainty(nodes: List[dict], edges: List[dict]) -> List[dict]:
    """nodes, each with edge_uncertainty: the max uncertainty of its edges, 0 without any."""
    uncertainty = {node["id"]: 0.0 for node in nodes}
    for edge in edges:
        for end in (edge["source"], edge["target"]):
            uncertainty[end] = max(uncertainty[end], edge["uncertainty"])
    return [{**node, "signals": {**node["signals"], "edge_uncertainty": uncertainty[node["id"]]}} for node in nodes]


def scene_graph_inputs(raw_dir: Path, resolve_config: ResolveConfig) -> SceneGraphInputs:
    """The record under raw_dir, classified among every recorded class by its run's Detic, and its ground-truth matches."""
    raw, raw_cfg = load_raw_scene(raw_dir), load_run_config(raw_dir.parent)
    detector = build_detector(raw_cfg, None)
    size_ranges = object_size_ranges(detector.classes, class_size_ranges(PROCTHOR_100C_SIZES_PATH))
    cmap = classified_map(raw, detector, resolve_config, size_ranges)
    return SceneGraphInputs(cmap, raw, size_ranges, matched_ground_truth(cmap.resolved, raw.ground_truth), list(detector.classes))


def build_graph(inputs: SceneGraphInputs, out_dir: Path) -> dict:
    """The scene's annotation graph, its thumbnails saved under out_dir/views."""
    (out_dir / "views").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    object_classes = inputs.cmap.resolved.object_classes()
    nodes = [node_record(inputs, object_id, object_class, rng, out_dir / "views") for object_id, object_class in object_classes.items()]
    edges = graph_edges(inputs, list(object_classes), ResolveConfig().adjacent_visual_sim_thresh)
    return {
        "scene": inputs.raw.scene, "classes": inputs.classes, "num_frames": len(inputs.raw.frames),
        "nodes": with_edge_uncertainty(nodes, edges), "edges": edges, "ground_truth": ground_truth_records(inputs),
    }


def object_entry(object_id: int, fate: dict, nodes: Dict[int, dict]) -> dict:
    """A replayed 3D object's color, fate (resolution.belief_fates) and resolved node, its class and oracle error
    ("dropped" when the build kept none)."""
    color, node = "#{:02x}{:02x}{:02x}".format(*object_rgb(object_id)), nodes.get(fate["node"])
    if node is None:
        return {"color": color, "fate": fate, "node": None, "class": None, "error": "dropped"}
    return {"color": color, "fate": fate, "node": node["id"], "class": node["class"], "error": node["oracle"]["error"]}


def build_timeline(inputs: SceneGraphInputs, raw_dir: Path, graph: dict, out_dir: Path) -> Tuple[dict, FusionReplay]:
    """The record under raw_dir's fusion replayed step by step (timeline.py), its images saved under out_dir, each 3D
    object with its graph node's class and oracle error; and the replay, holding the fused beliefs."""
    for images_dir in ("frames", "instances"):
        (out_dir / images_dir).mkdir(parents=True, exist_ok=True)
    replay = FusionReplay(inputs.raw.config)
    steps = [replay_step(step, inputs.raw, raw_dir, replay, out_dir) for step in tqdm(sorted(inputs.raw.frames), desc="replaying fusion", ncols=80)]
    nodes = {node["id"]: node for node in graph["nodes"]}
    fates = belief_fates(replay, steps, inputs.cmap, nodes, ResolveConfig(), inputs.raw.config.downsample_voxel_size)
    return {
        "scene": inputs.raw.scene, "steps": steps, "num_replayed": len(replay.objects), "num_recorded": len(inputs.raw.fused_objects),
        "min_points_threshold": inputs.raw.config.min_points_threshold,
        "objects": {object_id: object_entry(object_id, fate, nodes) for object_id, fate in fates.items()},
    }, replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw_dir", type=Path, help="A scene's raw record, e.g. outputs/raw/test_collect_al_200steps/ProcTHOR-Train-0.")
    args = parser.parse_args()
    graph_dir = OUTPUT_DIR / "graphs" / args.raw_dir.name
    scene_inputs = scene_graph_inputs(args.raw_dir, ResolveConfig())
    graph = build_graph(scene_inputs, graph_dir)
    (graph_dir / "graph.json").write_text(json.dumps(graph))
    timeline, replay = build_timeline(scene_inputs, args.raw_dir, graph, graph_dir)
    (graph_dir / "timeline.json").write_text(json.dumps(timeline))
    scene_context = {
        "cloud": rgb_cloud_record(scene_inputs.raw), "mesh": mesh_record(scene_inputs.raw),
        "beliefs": belief_cloud_record(replay.objects, replay.ids), "ground_truth": ground_truth_cloud_record(scene_inputs.raw, scene_inputs.classes),
    }
    (graph_dir / "scene_context.json").write_text(json.dumps(scene_context))
    errors = [node["oracle"]["error"] for node in graph["nodes"]]
    print(f"{len(graph['nodes'])} nodes ({', '.join(f'{errors.count(kind)} {kind}' for kind in sorted(set(errors)))}), "
          f"{len(graph['edges'])} edges, {sum(not gt['matched'] for gt in graph['ground_truth'])} missed ground truths; "
          f"replayed {timeline['num_replayed']} 3D objects of {timeline['num_recorded']} recorded -> {graph_dir}")
