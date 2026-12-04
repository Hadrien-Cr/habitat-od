"""Replays a mapping record's concept-graph fusion step by step, as collect_train.py's SceneMapper fused it: each
recorded detection lifted and processed (predicted_objects, processed_frame), tagged (step, its index) in place of its
frame id, then fused (add_processed), so every 3D object's detected_frames holds the detections it took. Each 3D object
keeps a stable id across steps, the oldest's when objects merge. Every step's record, for timeline.html: its frame with
its detections drawn and cropped, each detection's 3D object and status (detection_status: fused into an older object,
new object, absorbed, or why it was never lifted) with its lifted point count, its best and second-best match similarity to the objects before
it (match_similarities: spatial IoU + region-embedding similarity, SPAM's association uncertainty when close), and the
3D objects the step created, updated or merged; every 3D object's final resolved object (build_graph.py's node), when
the build kept one.
"""
import colorsys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from detectron2.structures import Instances
from PIL import Image

from common.utils.concept_graph import (
    ConceptGraphObject, FrameDetections, ProcessedFrame, add_processed, match_similarities, predicted_objects, processed_frame,
)
from common.utils.plot_utils import letterboxed, plot_unlabeled_pred
from common.utils.raw_scene import FRAMES_DIR, RawScene, load_detections
from common.utils.sam import mask_box

Member = Tuple[int, int]
_THUMBNAIL_SIZE = 160
_THUMBNAIL_MARGIN = 0.3
_UNFUSED_RGB = (160, 160, 160)


def save_thumbnail(rgb: np.ndarray, mask: np.ndarray, out_path: Path) -> str:
    """out_path's crop of rgb around mask's box, grown by _THUMBNAIL_MARGIN, the pixels outside mask dimmed; its path
    relative to out_path's grandparent."""
    x0, y0, x1, y1 = mask_box(mask)
    pad_x, pad_y = int((x1 - x0) * _THUMBNAIL_MARGIN) + 8, int((y1 - y0) * _THUMBNAIL_MARGIN) + 8
    rows, cols = slice(max(0, y0 - pad_y), y1 + pad_y), slice(max(0, x0 - pad_x), x1 + pad_x)
    crop = np.where(mask[rows, cols, None].astype(bool), rgb[rows, cols], rgb[rows, cols] // 3)
    Image.fromarray(letterboxed(crop.astype(np.uint8), _THUMBNAIL_SIZE, _THUMBNAIL_SIZE)).save(out_path, quality=85)
    return f"{out_path.parent.name}/{out_path.name}"


def object_rgb(object_id: Optional[int]) -> Tuple[int, int, int]:
    """A distinct color per 3D object id (golden-ratio hues), grey for none."""
    if object_id is None:
        return _UNFUSED_RGB
    return tuple(int(255 * channel) for channel in colorsys.hsv_to_rgb((object_id * 0.618034) % 1, 0.75, 0.95))


@dataclass
class FusionReplay:
    """The 3D objects fused so far, each with its stable id."""

    config: object
    objects: List[ConceptGraphObject] = field(default_factory=list)
    ids: List[int] = field(default_factory=list)
    first_members: Dict[int, Member] = field(default_factory=dict)

    def owners(self) -> Dict[Member, int]:
        return {member: object_id for obj, object_id in zip(self.objects, self.ids) for member in obj.detected_frames}


def tagged_detections(
    step: int, raw: RawScene, instances: Instances, floor_height: float, config,
) -> Tuple[Optional[ProcessedFrame], Dict[Member, int]]:
    """The step's processed detections (processed_frame), each tagged {(step, its index in instances)}, None if none is
    left, and {detection: its point count once lifted, without the floor and background walls} of the lifted ones."""
    lifted = [predicted_objects((step, index), raw.frames[step], instances[index:index + 1], raw.camera, floor_height) for index in range(len(instances))]
    objects = [obj for detections in lifted for obj in detections.objects]
    point_counts = {member: len(obj.points) for obj in objects for member in obj.detected_frames}
    if not objects:
        return None, point_counts
    processed = processed_frame(FrameDetections(objects, next(d.view_points for d in lifted if d.objects)), config)
    return (processed if processed.detections else None), point_counts


def association_similarities(replay: FusionReplay, frame: ProcessedFrame) -> Dict[Member, Tuple[float, float]]:
    """{detection: (best, second-best) match similarity to the objects fused before it}, (0, 0) before any object."""
    if not replay.objects:
        return {member: (0.0, 0.0) for detection in frame.detections for member in detection.detected_frames}
    similarities = match_similarities(frame.detections, replay.objects, frame.view_tree, replay.config)
    top = similarities.topk(min(2, similarities.shape[1]), dim=1).values
    pairs = [(float(row[0]), float(row[1]) if len(row) > 1 else 0.0) for row in top]
    return {member: pair for detection, pair in zip(frame.detections, pairs) for member in detection.detected_frames}


def fuse_step(replay: FusionReplay, frame: ProcessedFrame) -> Tuple[List[dict], Dict[Member, Member]]:
    """Fuses frame into replay, each object keeping the oldest id among those it holds the detections of (a new id
    without any); (the merges this made, {"from": id, "into": id}, {dropped detection: the detection whose claim it lost to})."""
    owners, (objects, dropped) = replay.owners(), add_processed(replay.objects, frame, replay.config)
    next_id, ids, merges = max(replay.ids, default=-1) + 1, [], []
    for obj in objects:
        previous = sorted({owners[member] for member in obj.detected_frames if member in owners})
        if not previous:
            previous, next_id = [next_id], next_id + 1
            replay.first_members[previous[0]] = min(obj.detected_frames)
        ids.append(previous[0])
        merges += [{"from": merged, "into": previous[0]} for merged in previous[1:]]
    replay.objects, replay.ids = objects, ids
    members = [min(detection.detected_frames) for detection in frame.detections]  # a processed detection holds one member
    return merges, {members[loser]: members[winner] for loser, winner in dropped.items()}


def detection_status(member: Member, object_id: Optional[int], processed: set, point_counts: Dict[Member, int], new_objects: set) -> str:
    """no_depth (under 5e-4 of the frame's pixels with valid depth under its mask, mostly tiny masks), too_few_points (lifted, but under min_points_threshold
    points once the floor and background walls are removed), absorbed (processed, but in no object: its points lay on
    smaller nearby objects), new (started an object) or fused (into an older one); a detection dropped for a later
    claim on an object this frame already gave one is instance_records' dropped."""
    if member not in point_counts:
        return "no_depth"
    if member not in processed:
        return "too_few_points"
    if object_id is None:
        return "absorbed"
    return "new" if object_id in new_objects else "fused"


def instance_records(
    step: int, instances: Instances, frame: Optional[ProcessedFrame], point_counts: Dict[Member, int], replay: FusionReplay, association: Tuple[dict, dict],
) -> List[dict]:
    """One record per detection of the step: its normalized box, mask area (share of the frame), objectness, lifted point
    count, 3D object, status (dropped, with the detection whose claim it lost to, or detection_status) and match
    similarities; association is (association_similarities, fuse_step's {dropped detection: the winner})."""
    similarities, losses = association
    owners, height, width = replay.owners(), *instances.image_size
    processed = {member for detection in (frame.detections if frame else []) for member in detection.detected_frames}
    new_objects = {object_id for obj, object_id in zip(replay.objects, replay.ids) if all(member[0] == step for member in obj.detected_frames)}
    records = []
    areas = instances.pred_masks.flatten(1).float().mean(dim=1).tolist()
    for index, (box, area, score) in enumerate(zip(instances.pred_boxes.tensor.tolist(), areas, instances.scores.tolist())):
        member = (step, index)
        object_id = owners.get(member)
        best, second = similarities.get(member, (0.0, 0.0))
        records.append({
            "index": index, "box": [box[0] / width, box[1] / height, box[2] / width, box[3] / height], "area": round(area, 5), "objectness": round(score, 3),
            "points": point_counts.get(member), "object": object_id,
            "status": "dropped" if member in losses else detection_status(member, object_id, processed, point_counts, new_objects),
            "lost_to": losses[member][1] if member in losses else None, "best": round(best, 3), "second": round(second, 3),
        })
    return records


def touched_objects(step: int, replay: FusionReplay, merges: List[dict]) -> List[dict]:
    """The 3D objects the step created, added detections to or merged into, with their size."""
    merged_into = {merge["into"] for merge in merges}
    return [
        {"id": object_id, "num_detections": obj.object_num_dets, "num_points": len(obj.points), "new": all(member[0] == step for member in obj.detected_frames)}
        for obj, object_id in zip(replay.objects, replay.ids)
        if object_id in merged_into or any(member[0] == step for member in obj.detected_frames)
    ]


def save_step_images(step: int, rgb: np.ndarray, instances: Instances, records: List[dict], out_dir: Path) -> Tuple[str, str]:
    """Saves each detection's crop under out_dir/instances (its record's "crop"), and under out_dir/frames the frame with
    every detection drawn (plot_unlabeled_pred) in its 3D object's color and the plain frame; their paths relative to
    out_dir."""
    for record, mask in zip(records, instances.pred_masks.numpy().astype(bool)):
        record["crop"] = save_thumbnail(rgb, mask, out_dir / "instances" / f"{step}_{record['index']}.jpg")
    colors = [tuple(channel / 255 for channel in object_rgb(record["object"])) for record in records]
    plot_unlabeled_pred(rgb, instances, colors).save(out_dir / "frames" / f"{step}.jpg", quality=85)
    Image.fromarray(rgb).save(out_dir / "frames" / f"{step}_rgb.jpg", quality=85)
    return f"frames/{step}.jpg", f"frames/{step}_rgb.jpg"


def replay_step(step: int, raw: RawScene, raw_dir: Path, replay: FusionReplay, out_dir: Path) -> dict:
    """Fuses the step's detections, recorded under raw_dir, into replay; the step's record, its images saved under out_dir."""
    instances = load_detections(raw_dir, step)
    floor_height = float(np.load(raw_dir / FRAMES_DIR / f"{step}.npz")["floor_height"])
    frame, point_counts = tagged_detections(step, raw, instances, floor_height, replay.config)
    similarities = association_similarities(replay, frame) if frame else {}
    merges, losses = fuse_step(replay, frame) if frame else ([], {})
    records = instance_records(step, instances, frame, point_counts, replay, (similarities, losses))
    image, rgb = save_step_images(step, raw.frames[step].rgb, instances, records, out_dir)
    return {"step": step, "image": image, "rgb": rgb, "instances": records, "objects": touched_objects(step, replay, merges), "merges": merges, "num_objects": len(replay.objects)}

