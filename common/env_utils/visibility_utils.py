import itertools
from dataclasses import dataclass
from typing import Optional

import numpy as np
import quaternion
from scipy.spatial import ConvexHull

_VISIBILITY_TILE_FRACTION = 0.01
OCCLUSION_MARGIN_M = 0.01


def focal_length_px(width: int, camera_hfov: float) -> float:
    return (width / 2.0) / np.tan(np.deg2rad(camera_hfov / 2.0))


def camera_basis(camera_rot: quaternion.quaternion, width: int, camera_hfov: float):
    """(forward, right, up, focal_px) for the given sensor."""
    axes = (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    forward, right, up = (
        quaternion.rotate_vectors(camera_rot, axis) for axis in axes
    )
    forward, right, up = (v / np.linalg.norm(v) for v in (forward, right, up))
    return forward, right, up, focal_length_px(width, camera_hfov)


@dataclass(frozen=True)
class ConvexShape:
    """A convex solid as half-spaces, the points x with normals @ x <= offsets (normals (K, 3) pointing outward), and
    its (V, 3) vertices."""
    normals: np.ndarray
    offsets: np.ndarray
    vertices: np.ndarray


def box_shape(center: np.ndarray, extents: np.ndarray, rotation: np.ndarray) -> ConvexShape:
    """The box centered at center with sides extents along rotation's columns."""
    normals = np.concatenate([rotation.T, -rotation.T])
    corners = center + (np.array(list(itertools.product((-0.5, 0.5), repeat=3))) * extents) @ rotation.T
    return ConvexShape(normals, normals @ center + np.tile(extents / 2, 2), corners)


def hull_shape(points: np.ndarray) -> ConvexShape:
    """The convex hull of (N, 3) points: a mesh's vertices or a point cloud."""
    hull = ConvexHull(points)
    return ConvexShape(hull.equations[:, :3], -hull.equations[:, 3], points[hull.vertices])


def crop_rays(camera_rot: quaternion.quaternion, image_shape: tuple, camera_hfov: float, crop: tuple) -> np.ndarray:
    """(h, w, 3) directions through the pixel centers of crop, (x0, y0, x1, y1) of an image_shape (height, width) frame,
    each one unit deep along the view axis."""
    height, width = image_shape
    forward, right, up, focal = camera_basis(camera_rot, width, camera_hfov)
    x0, y0, x1, y1 = crop
    columns = (np.arange(x0, x1) + 0.5 - width / 2) / focal
    rows = (np.arange(y0, y1) + 0.5 - height / 2) / focal
    return forward + columns[None, :, None] * right - rows[:, None, None] * up


def entry_depths(shape: ConvexShape, camera_position: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """Depth along the view axis at which each of rays from camera_position enters shape (0 from inside it), inf where
    it misses: a lower bound of the depth of anything inside shape, still one with any of shape's half-spaces dropped."""
    entering, leaving = np.zeros(rays.shape[:-1]), np.full(rays.shape[:-1], np.inf)
    for normal, offset in zip(shape.normals, shape.offsets):
        facing, room = rays @ normal, offset - normal @ camera_position
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing = room / facing
        entering = np.where(facing < 0, np.maximum(entering, crossing), entering)
        leaving = np.where(facing > 0, np.minimum(leaving, crossing), leaving)
        leaving = np.where((facing == 0) & (room < 0), -np.inf, leaving)
    return np.where(entering <= leaving, entering, np.inf)


def projected_crop(vertices: np.ndarray, camera_position: np.ndarray, camera_rot: quaternion.quaternion, image_shape: tuple, camera_hfov: float) -> Optional[tuple]:
    """(x0, y0, x1, y1) pixel bounds of vertices' projection clipped to an image_shape (height, width) frame, the whole
    frame when one lies behind the camera, None when it misses the frame."""
    height, width = image_shape
    forward, right, up, focal = camera_basis(camera_rot, width, camera_hfov)
    offsets = vertices - camera_position
    depths = offsets @ forward
    if np.any(depths <= 0):
        return 0, 0, width, height
    columns, rows = focal * (offsets @ right) / depths + width / 2, -focal * (offsets @ up) / depths + height / 2
    x0, y0 = max(int(np.floor(columns.min())), 0), max(int(np.floor(rows.min())), 0)
    x1, y1 = min(int(np.ceil(columns.max())), width), min(int(np.ceil(rows.max())), height)
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def unclipped_depth(depth: np.ndarray, min_depth: float, max_depth: float) -> np.ndarray:
    """(H, W) depth with its values at or beyond min_depth and max_depth (no return, or too far) made inf: they hide nothing."""
    depth = np.asarray(depth).reshape(np.shape(depth)[:2])
    return np.where((depth > min_depth) & (depth < max_depth), depth, np.inf)


def occlusion(shape: ConvexShape, depth: np.ndarray, camera_position: np.ndarray, camera_rot: quaternion.quaternion, camera_hfov: float) -> float:
    """The blocked pixels: the share of the pixels whose ray meets shape, over its projection clipped to the (H, W) depth
    frame, where depth lies more than OCCLUSION_MARGIN_M nearer than shape's entry_depths, hidden by something in front
    of anything inside it. 1 when shape covers no pixel of the frame."""
    crop = projected_crop(shape.vertices, camera_position, camera_rot, depth.shape, camera_hfov)
    if crop is None:
        return 1.0
    x0, y0, x1, y1 = crop
    bounds = entry_depths(shape, camera_position, crop_rays(camera_rot, depth.shape, camera_hfov, crop))
    covered = np.isfinite(bounds)
    if not covered.any():
        return 1.0
    return float((depth[y0:y1, x0:x1] < bounds - OCCLUSION_MARGIN_M)[covered].mean())


@dataclass(frozen=True)
class VisibilityFilter:
    """Keeps an object's view when its mesh_visibility_fraction (the gap to its best view: a crop by the frame's
    border or a grazing angle lowers it, as does occlusion) is at least min_mesh_visibility_fraction and its occlusion
    (the blocked pixels) at most max_occlusion."""
    min_mesh_visibility_fraction: float
    max_occlusion: float

    def keeps(self, visibility_fraction: float, object_occlusion: float) -> bool:
        return visibility_fraction >= self.min_mesh_visibility_fraction and object_occlusion <= self.max_occlusion


def compute_dimensions_from_aabb(aabb) -> np.ndarray:
    min_v = aabb.min
    max_v = aabb.max
    return np.array([max_v.x - min_v.x, max_v.y - min_v.y, max_v.z - min_v.z])


def compute_obj_dimensions(obj) -> np.ndarray:
    return compute_dimensions_from_aabb(obj.collision_shape_aabb) # type: ignore


def compute_obj_render_dimensions(obj) -> np.ndarray:
    """Tight render-mesh extents; collision_shape_aabb is inflated by Bullet's 0.04 m collision margin per side."""
    return compute_dimensions_from_aabb(obj.root_scene_node.cumulative_bb)


def compute_dimensions_from_obb(obb) -> np.ndarray:
    """SemanticObject.aabb is unreliable for MP3D/Gibson-Semantic (confirmed against real
    data: a couch's aabb can be off by ~7x on one axis vs. its true size) - .obb.sizes is the
    tight, correctly oriented fit test_gibson.py/test_mp3d.py already trust for their own
    wireframes, so use that instead for these two envs."""
    return np.array([obb.sizes.x, obb.sizes.y, obb.sizes.z])


SIZE_MEASURES = ("volume", "shortest_edge", "largest_edge")


def box_size_measures(dimensions: np.ndarray) -> dict[str, float]:
    """SIZE_MEASURES of a box of dimensions."""
    return dict(zip(SIZE_MEASURES, (float(np.prod(dimensions)), float(np.min(dimensions)), float(np.max(dimensions)))))


def within_size_ranges(dimensions: np.ndarray, size_ranges: dict[str, tuple[float, float]]) -> bool:
    """Whether each box_size_measures of a box of dimensions lies in its (low, high) size_ranges entry, if it has one."""
    measures = box_size_measures(dimensions)
    return all(low <= measures[name] <= high for name, (low, high) in size_ranges.items())


def tile_covered_area(mask: np.ndarray) -> int:
    """Pixels of mask's bounding rectangle inside the square tiles, each _VISIBILITY_TILE_FRACTION of mask's width a side,
    that mask touches: its area with every part thinner than a tile counted a tile wide, never beyond its extent."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return 0
    tile = max(1, round(_VISIBILITY_TILE_FRACTION * mask.shape[1]))
    height, width = mask.shape
    padded = np.pad(mask.astype(bool), ((0, -height % tile), (0, -width % tile)))
    occupied = padded.reshape(padded.shape[0] // tile, tile, -1, tile).any(axis=(1, 3))
    covered = np.repeat(np.repeat(occupied, tile, axis=0), tile, axis=1)
    return int(covered[ys.min():ys.max() + 1, xs.min():xs.max() + 1].sum())


def mesh_visibility_fraction(
    obj_dimensions: np.ndarray,
    object_mask: np.ndarray,
    depth_obs: np.ndarray,
    camera_hfov: float = 90.0,
) -> float:
    obj_depth = depth_obs[object_mask].mean()
    if obj_depth <= 0:
        # 0 is the depth sensor's no-return sentinel (e.g. every masked pixel lies beyond
        # max_depth) - there's no reliable depth to size the object's unoccluded silhouette
        # against, so treat it as unverifiable/fully occluded rather than dividing by zero.
        return 0.0

    focal = focal_length_px(depth_obs.shape[1], camera_hfov)

    # Compute the pixels occupied by the object if not occluded

    face_area = max([obj_dimensions[0] * obj_dimensions[1], obj_dimensions[0] * obj_dimensions[2], obj_dimensions[1] * obj_dimensions[2]])
    face_pixels = face_area * (focal / obj_depth) ** 2

    # Compute the fraction of pixels that are visible
    visible_pixels = tile_covered_area(object_mask)
    visibility_fraction = visible_pixels / (face_pixels + 1e-8)

    return visibility_fraction
