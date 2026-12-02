"""Retrieval of a resolved map: for each object, k diverse, non-redundant remembered views of it, greedily covering its
resolved points from as many viewing angles as possible, optionally favouring well-visible views."""
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
from typing import Collection, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from detectron2.structures import Boxes, Instances
from PIL import Image

from common.env_utils.visibility_utils import VisibilityFilter, mesh_visibility_fraction
from common.env_utils.vocab_constants import make_colors
from common.utils.image_memory import Frame, frames_showing, raytrace_frame_points
from common.utils.plot_utils import chunked, make_mosaic, plot_segmentation, plot_segmentation_pred, rows_mosaic, save_tile
from common.utils.projection_utils import DepthCamera, ResolvedObjects, nearest_resized, viewing_angles

_HIGHLIGHT_COLOR = (255, 0, 0)


@dataclass(frozen=True)
class ViewSelection:
    """Greedy coverage of an object's (resolved point, viewing angle) elements: a view gains its visibility ** alpha
    times the sum over its elements of (1 - gamma) * gamma ** (effective times already covered by the chosen views,
    nearby viewing angles for the same point sharing credit within an angular Gaussian kernel of std sigma)."""

    k: int = 10
    gamma: float = 0.1
    alpha: float = 1.0
    sigma: float = np.pi / 4


@dataclass(frozen=True)
class _RaytracedMap:
    fused: ResolvedObjects
    frames: Dict[int, Frame]
    raytraced: dict
    point_indices: Dict[int, Dict[int, np.ndarray]]
    camera: DepthCamera


@dataclass(frozen=True)
class SegmentationStyle:
    classes: list
    colors: list

    @classmethod
    def of(cls, classes: list) -> "SegmentationStyle":
        """classes with make_colors' seed-0 palette, the colors every class-colored output shares."""
        return cls(list(classes), make_colors(len(classes), seed=0, ctype=0))


@dataclass(frozen=True)
class RetrievedView:
    rgb: np.ndarray
    mask: torch.Tensor
    class_id: int
    object_id: int
    frame_id: int


def instances_from_masks(masks: torch.Tensor, classes: torch.Tensor, image_size) -> Instances:
    boxes = []
    for mask in masks.numpy().astype("uint8"):
        x, y, w, h = cv2.boundingRect(mask)
        boxes.append([x, y, x + w, y + h])
    instances = Instances(image_size)
    instances.gt_boxes = Boxes(torch.tensor(boxes, dtype=torch.float32))
    instances.gt_classes = classes.long()
    instances.gt_masks = masks.bool()
    return instances


def segmentation_tile(rgb: np.ndarray, instances: Instances, style: SegmentationStyle, label: str) -> Tuple[str, np.ndarray]:
    """rgb with instances' predicted, or else ground-truth, segmentation drawn on it."""
    if instances.has("pred_boxes"):
        return label, np.array(plot_segmentation_pred(rgb.copy(), instances, style.classes, style.colors))
    return label, np.array(plot_segmentation(rgb=rgb.copy(), gt_instances=instances, pred_instances=None, classes=style.classes, colors=style.colors))


def save_prediction_frame(rgb: np.ndarray, instances: Instances, style: SegmentationStyle, label: str, out_path: Path) -> None:
    """segmentation_tile of rgb/instances/style/label, as a single labelled tile."""
    save_tile(segmentation_tile(rgb, instances, style, label), out_path)


def retrieved_views(fused: ResolvedObjects, frames: Dict[int, Frame], raytraced: dict, object_frames: Dict[int, List[int]]) -> List[RetrievedView]:
    """One view per frame object_frames (retrieve_resolved_views) picks for each object, its raytraced mask resized to the frame's
    rgb, labelled with the object's resolved class."""
    object_classes = fused.object_classes()
    return [
        RetrievedView(rgb, nearest_resized(raytraced_mask(raytraced, frame_id, object_id), rgb.shape[:2]), object_classes[object_id], object_id, frame_id)
        for object_id, frame_ids in object_frames.items() for frame_id in frame_ids for rgb in [frames[frame_id].rgb]
    ]


def _angular_kernel(angle_diffs: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian falloff, peak 1 at angle_diffs == 0, of how much credit a covered angle lends to each of angle_diffs,
    wrapped to each diff's shortest distance around the circle."""
    wrapped = np.abs(np.mod(angle_diffs + np.pi, 2 * np.pi) - np.pi)
    return np.exp(-0.5 * (wrapped / sigma) ** 2)


def _effective_counts(points: np.ndarray, angles: np.ndarray, covered: Dict[int, List[float]], sigma: float) -> np.ndarray:
    """Per element of (points, angles), the angular-kernel-weighted sum of how many times its point was already
    covered, from how close each prior covering angle for that point is to this one."""
    return np.array([
        sum(_angular_kernel(angle - covered_angle, sigma) for covered_angle in covered.get(int(point), []))
        for point, angle in zip(points, angles)
    ])


def greedy_coverage(elements: List[Tuple[np.ndarray, np.ndarray]], weights: np.ndarray, selection: ViewSelection) -> List[int]:
    """Indices of up to selection.k views, each in turn the one whose weight times its elements' (point, angle) pairs'
    (1 - gamma) * gamma ** (effective times already covered) is largest, until no view gains anything. A point is
    covered by a prior chosen view's angle for it in proportion to an angular Gaussian kernel of std selection.sigma,
    so nearby angles share credit instead of only exact matches."""
    covered: Dict[int, List[float]] = defaultdict(list)
    chosen = []
    for _ in range(min(selection.k, len(elements))):
        effective = [_effective_counts(points, angles, covered, selection.sigma) for points, angles in elements]
        gains = np.array([weight * ((1 - selection.gamma) * selection.gamma ** counts).sum() for weight, counts in zip(weights, effective)])
        gains[chosen] = -np.inf
        best = int(np.argmax(gains))
        if gains[best] <= 0:
            break
        chosen.append(best)
        best_points, best_angles = elements[best]
        for point, angle in zip(best_points, best_angles):
            covered[int(point)].append(float(angle))
    return chosen


def objects_by_size(fused: ResolvedObjects) -> List[int]:
    """Ids of every resolved object, the one with the most points first."""
    object_ids, sizes = np.unique(fused.resolved_infos[:, 1], return_counts=True)
    return [int(object_id) for object_id in object_ids[np.argsort(-sizes)]]


def largest_objects(fused: ResolvedObjects, num_objects: int) -> List[int]:
    """Ids of the num_objects resolved objects with the most points, largest first."""
    return objects_by_size(fused)[:num_objects]


def views_mosaic(frames: Dict[int, Frame], raytraced: dict, style: SegmentationStyle, object_frames: Dict[int, List[int]]) -> Optional[Image.Image]:
    """One mosaic row per object of object_frames, of its frames in order."""
    return rows_mosaic([
        [_object_frame_tile(frames, raytraced, style, object_id, frame_id) for frame_id in frame_ids]
        for object_id, frame_ids in object_frames.items()
    ])


def first_views_mosaic(views: List[RetrievedView], style: SegmentationStyle, highlighted: Collection[int] = ()) -> Optional[Image.Image]:
    """A single mosaic row of each object's first view among views, bordered red for the highlighted objects."""
    first_views = [object_views[0] for object_views in _views_by_object(views).values()]
    if not first_views:
        return None
    tiles = [_view_tile(view, style, 1) for view in first_views]
    return make_mosaic(tiles, N_cols=len(tiles), tile_colors=[_HIGHLIGHT_COLOR if view.object_id in highlighted else None for view in first_views])


def objects_views_mosaics(
    views: List[RetrievedView], style: SegmentationStyle, highlighted: Collection[int], downscale: int, max_rows: Optional[int],
) -> List[Image.Image]:
    """Mosaics of one row per object of all its views among views, at most max_rows objects each (all in one without
    max_rows), each tile downscaled by downscale, bordered red for the highlighted objects."""
    return [_rows_mosaic(rows, style, highlighted, downscale) for rows in chunked(list(_views_by_object(views).values()), max_rows)]


def _rows_mosaic(rows: List[List[RetrievedView]], style: SegmentationStyle, highlighted: Collection[int], downscale: int) -> Image.Image:
    ordered = [view for row in rows for view in row]
    return make_mosaic(
        [_view_tile(view, style, downscale) for view in ordered],
        tile_colors=[_HIGHLIGHT_COLOR if view.object_id in highlighted else None for view in ordered], row_sizes=[len(row) for row in rows],
    )


def _views_by_object(views: List[RetrievedView]) -> Dict[int, List[RetrievedView]]:
    """{object id: its views in order}, objects in order of their first view."""
    by_object = defaultdict(list)
    for view in views:
        by_object[view.object_id].append(view)
    return dict(by_object)


def _view_tile(view: RetrievedView, style: SegmentationStyle, downscale: int) -> Tuple[str, np.ndarray]:
    """view's rgb, downscaled by downscale, with its mask's box and class."""
    rgb, mask = np.ascontiguousarray(view.rgb[::downscale, ::downscale]), view.mask[::downscale, ::downscale]
    return box_tile(rgb, mask[None], torch.tensor([view.class_id]), style, view_label(view.object_id, view.frame_id))


def _object_frame_tile(frames: Dict[int, Frame], raytraced: dict, style: SegmentationStyle, object_id: int, frame_id: int) -> Tuple[str, np.ndarray]:
    return _retrieval_tile(frames[frame_id], frame_id, object_id, raytraced[frame_id], style)


def _select_views(raytraced_map: _RaytracedMap, object_id: int, selection: ViewSelection) -> List[int]:
    frame_ids = frames_showing(raytraced_map.raytraced, object_id)
    visibility = np.array([_visibility(raytraced_map, frame_id, object_id) for frame_id in frame_ids])
    weights = visibility ** selection.alpha
    elements = [_covered_elements(raytraced_map, frame_id, object_id) for frame_id in frame_ids]
    return [frame_ids[index] for index in greedy_coverage(elements, weights, selection)]


def raytraced_mask(raytraced: dict, frame_id: int, object_id: int) -> torch.Tensor:
    """The object's mask among those raytraced (image_memory.raytrace_frames) in the frame."""
    masks, ids, _ = raytraced[frame_id]
    return masks[ids == object_id][0]


def _visibility(raytraced_map: _RaytracedMap, frame_id: int, object_id: int) -> float:
    """mesh_visibility_fraction of the object's raytraced mask, capped at 1 as its box-over-face ratio can exceed it."""
    dimensions, depth = raytraced_map.fused.object_dimensions(object_id), np.asarray(raytraced_map.frames[frame_id].depth)
    return min(mesh_visibility_fraction(dimensions, raytraced_mask(raytraced_map.raytraced, frame_id, object_id).numpy(), depth, raytraced_map.camera.hfov), 1.0)


def _covered_elements(raytraced_map: _RaytracedMap, frame_id: int, object_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """(point index, viewing angle) of the object's resolved points its raytraced mask hits in the frame."""
    indices = raytraced_map.point_indices[frame_id][object_id]
    return indices, viewing_angles(raytraced_map.fused.resolved_points[indices], raytraced_map.frames[frame_id].pose[:3, 3])


def _retrieval_tile(frame: Frame, frame_id: int, object_id: int, frame_raytraced: tuple, style: SegmentationStyle) -> Tuple[str, np.ndarray]:
    """frame with the box and resolved class of the object's raytraced mask, the mask itself left undrawn."""
    masks, ids, classes = frame_raytraced
    object_masks = nearest_resized(masks[ids == object_id], frame.rgb.shape[:2])
    return box_tile(frame.rgb, object_masks, classes[ids == object_id], style, view_label(object_id, frame_id))


def box_tile(rgb: np.ndarray, masks: torch.Tensor, classes: torch.Tensor, style: SegmentationStyle, label: str) -> Tuple[str, np.ndarray]:
    """rgb with the boxes and classes of masks, the masks themselves left undrawn."""
    instances = instances_from_masks(masks, classes, rgb.shape[:2])
    instances.remove("gt_masks")
    return segmentation_tile(rgb, instances, style, label)


def view_label(object_id: int, frame_id: int) -> str:
    return f"object{object_id} frame{frame_id:03d}"


def retrieve_resolved_views(
    resolved: ResolvedObjects, frames: Dict[int, Frame], camera: DepthCamera, visibility_filter: VisibilityFilter, selection: ViewSelection,
) -> Tuple[dict, Dict[int, List[int]]]:
    """(frames raytraced with resolved's objects (image_memory.raytrace_frames), {object id: ids of the frames selection
    picks among those to show it} of every resolved object, largest first)."""
    raytraced_points = raytrace_frame_points(resolved, frames, camera, visibility_filter)
    raytraced = {frame_id: frame_raytraced[:3] for frame_id, frame_raytraced in raytraced_points.items()}
    point_indices = {frame_id: frame_raytraced[3] for frame_id, frame_raytraced in raytraced_points.items()}
    raytraced_map = _RaytracedMap(resolved, frames, raytraced, point_indices, camera)
    return raytraced, {object_id: _select_views(raytraced_map, object_id, selection) for object_id in objects_by_size(resolved)}
