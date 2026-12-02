"""Geometric camera poses for the views of one object (habitat_fewshot_od/experiment_readme.md, Geometric view proposal): the agent
stands on the object's floor island (floor_island) where the object's bounding sphere spans a share (fill) of the image width, its
camera at the sensor's height, yawed and pitched (however steep) onto the center of the object's world oriented
bounding box. Poses are kept if their floor point is navigable, every box corner inside the image and a top-down line
from the camera comes near the object's footprint past the walls (WallMap: the cells the scene's meshes fill at every
one of wall_heights above the floor, the object's own excepted), and ranked by the box's orthographic projected area times the fill's
closeness to fill_target. Other occlusion is left to the render (habitat_fewshot_od/collect_shots.py): visible_points, the
object's surface points that project onto its own rendered mask, since Bullet's collision shapes (what
sim.cast_ray tests) can enclose objects resting on others."""
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import habitat_sim
import magnum as mn
import numpy as np
import quaternion
import trimesh

from common.env_utils.object_annotations import get_all_objects, object_world_mesh, stage_world_mesh
from common.env_utils.visibility_utils import camera_basis
from common.utils.pose_utils import facing_rotation

_UP = np.array([0.0, 1.0, 0.0])
_MAX_SNAP_OFFSET_M = 0.1
_MIN_FLOOR_AREA_M2 = 4.0  # furniture tops form navmesh islands of their own, mostly smaller
_FLOOR_ABOVE_TOP_M = 0.2  # the navmesh lies above the floor mesh (0.12 m in HSSD-HAB), so above a rug's top
_WALL_CELL_M = 0.05
_WALL_LINE_CELLS = 3  # a section's outline drawn this thick, so the same wall lines up at every height
_OWN_WALL_CLEARANCE_M = 0.1  # the object itself and the wall it stands against lie within this of its footprint


@dataclass(frozen=True)
class ViewProposalConfig:
    max_fill: float = 0.8  # a large object framed whole at 0.5 is seen only from afar, often from behind a wall
    fill_target: float = 0.3
    fill_sigma: float = 0.15
    n_bearings: int = 16
    n_distances: int = 3
    distance_step_m: float = 0.5
    wall_heights: Tuple[float, ...] = (0.3, 1.0, 1.7)
    corner_margin: float = 0.02
    n_surface_points: int = 32
    min_visible_share: float = 0.6
    max_renders: int = 24
    top_m: int = 4  # verified views rendered before views_per_object of them are selected
    views_per_object: int = 1
    height_offsets_m: Tuple[float, ...] = (0.0, 0.5, -0.5)  # the sensor's height offsets tried in turn until a view verifies


@dataclass(frozen=True)
class CameraModel:
    hfov_deg: float
    image_size: int
    sensor_height: float
    agent_radius: float


@dataclass(frozen=True)
class WallMap:
    """Top-down grid (rows along z, columns along x, _WALL_CELL_M cells from origin's (x, z)) of the cells a floor's
    meshes fill at every one of several heights: walls, closed doors and tall furniture, not what lower furniture fills."""
    blocked: np.ndarray
    origin: np.ndarray


@dataclass(frozen=True)
class Surroundings:
    """What a pose is checked against: the scene's simulator, its camera, and its WallMap by floor height."""
    sim: habitat_sim.Simulator
    camera_model: CameraModel
    walls: Dict[float, WallMap] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectBox:
    """An object's oriented bounding box in world coordinates: rotation's columns are its axes, extents its sides along them."""
    center: np.ndarray
    extents: np.ndarray
    rotation: np.ndarray
    corners: np.ndarray


@dataclass(frozen=True)
class PoseCandidate:
    """An agent pose: its body standing at position, turned by the yaw-only body_rotation, and its camera at the
    sensor's height above position, turned by rotation (that yaw, then the pitch), as habitat's look_down tilts
    sensors and not the body."""
    position: np.ndarray
    body_rotation: np.quaternion
    rotation: np.quaternion
    fill: float
    bearing_deg: float
    pitch_deg: float
    area_score: float
    score: float
    visible_share: float = 0.0
    renders: int = 0


def object_box(mesh: trimesh.Trimesh) -> ObjectBox:
    box = mesh.bounding_box_oriented
    transform = np.array(box.primitive.transform)
    return ObjectBox(transform[:3, 3], np.array(box.primitive.extents), transform[:3, :3], np.array(box.vertices))


def projected_area_score(box: ObjectBox, view_direction: np.ndarray) -> float:
    """box's orthographic projected area along the unit view_direction, over its largest along any direction."""
    face_areas = np.prod(box.extents) / np.maximum(box.extents, 1e-9)
    return float(face_areas @ np.abs(box.rotation.T @ view_direction) / np.linalg.norm(face_areas))


def camera_of(candidate: PoseCandidate, camera_model: CameraModel) -> np.ndarray:
    return candidate.position + camera_model.sensor_height * _UP


def agent_state(candidate: PoseCandidate, camera_model: CameraModel, sensor_uuids: List[str]) -> habitat_sim.AgentState:
    """candidate's AgentState, each of sensor_uuids posed at its camera, for ExplorationEnv.teleport."""
    sensor_pose = habitat_sim.SixDOFPose(position=camera_of(candidate, camera_model), rotation=candidate.rotation)
    return habitat_sim.AgentState(position=candidate.position, rotation=candidate.body_rotation, sensor_states={uuid: sensor_pose for uuid in sensor_uuids})


def project(points: np.ndarray, camera: np.ndarray, rotation: np.quaternion, camera_model: CameraModel) -> Tuple[np.ndarray, np.ndarray]:
    """(N, 2) pixel (x, y) of each of points seen from camera, and its depth along the view axis (<= 0 behind the camera)."""
    forward, right, up, focal = camera_basis(rotation, camera_model.image_size, camera_model.hfov_deg)
    offsets = points - camera
    depths = offsets @ forward
    centered = focal * np.stack([offsets @ right, -(offsets @ up)], axis=1) / np.where(depths > 0, depths, np.inf)[:, None]
    return centered + camera_model.image_size / 2, depths


def corners_in_image(box: ObjectBox, camera: np.ndarray, rotation: np.quaternion, camera_model: CameraModel, margin: float) -> bool:
    """Whether every corner of box projects in front of the camera and at least margin of the image width inside its border."""
    pixels, depths = project(box.corners, camera, rotation, camera_model)
    inner = camera_model.image_size * margin
    return bool((depths > 0).all() and ((pixels >= inner) & (pixels <= camera_model.image_size - inner)).all())


def visible_points(surface_points: np.ndarray, mask: np.ndarray, candidate: PoseCandidate, camera_model: CameraModel) -> np.ndarray:
    """Indices of surface_points that project, from candidate's camera, onto mask: those no other object hides."""
    pixels, depths = project(surface_points, camera_of(candidate, camera_model), candidate.rotation, camera_model)
    columns, rows = np.clip(pixels.astype(int).T, 0, camera_model.image_size - 1)
    return np.flatnonzero((depths > 0) & mask[rows, columns])


def _standoffs(camera_model: CameraModel, box: ObjectBox, camera_y: float, cfg: ViewProposalConfig) -> List[Tuple[float, float]]:
    """(fill, horizontal distance from box's center) of cfg.n_distances horizontal distances cfg.distance_step_m apart
    from the nearest keeping the agent clear of box's footprint and the fill at most cfg.max_fill (with a snap's slack)."""
    radius, half_fov, rise = np.linalg.norm(box.extents) / 2, np.deg2rad(camera_model.hfov_deg / 2), abs(box.center[1] - camera_y)
    footprint = np.linalg.norm((box.corners - box.center)[:, [0, 2]], axis=1).max()
    framed = np.sqrt(max((radius / np.tan(cfg.max_fill * half_fov)) ** 2 - rise ** 2, 0.0))
    nearest = max(footprint + camera_model.agent_radius, framed) + _MAX_SNAP_OFFSET_M
    horizontal = nearest + cfg.distance_step_m * np.arange(cfg.n_distances)
    return list(zip((np.arctan(radius / np.hypot(horizontal, rise)) / half_fov).tolist(), horizontal.tolist()))


def _ring(box: ObjectBox, floor_y: float, standoffs: List[Tuple[float, float]], n_bearings: int) -> List[Tuple[float, float, np.ndarray]]:
    """(fill, bearing in degrees, point at floor_y) at each standoff's distance from box's center along each of n_bearings bearings."""
    bearings = np.linspace(0.0, 360.0, n_bearings, endpoint=False)
    return [
        (fill, float(bearing), np.array([box.center[0] + distance * np.cos(np.deg2rad(bearing)), floor_y, box.center[2] + distance * np.sin(np.deg2rad(bearing))]))
        for (fill, distance), bearing in itertools.product(standoffs, bearings)
    ]


def floor_island(pathfinder: habitat_sim.PathFinder, box: ObjectBox) -> Optional[Tuple[int, float]]:
    """(index, height) of the navmesh island box is viewed from, so that objects on any storey get poses: of the islands
    at least _MIN_FLOOR_AREA_M2, the one whose point nearest box's center is closest to it and at most _FLOOR_ABOVE_TOP_M
    above box's top."""
    nearest = {
        island: np.array(pathfinder.snap_point(mn.Vector3(*box.center), island_index=island))
        for island in range(pathfinder.num_islands) if pathfinder.island_area(island) >= _MIN_FLOOR_AREA_M2
    }
    below = {island: point for island, point in nearest.items() if not np.isnan(point).any() and point[1] <= box.corners[:, 1].max() + _FLOOR_ABOVE_TOP_M}
    if not below:
        return None
    island = min(below, key=lambda island: np.linalg.norm(below[island] - box.center))
    return island, float(below[island][1])


def _section_outline(meshes: List[trimesh.Trimesh], height: float, origin: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Top-down grid of shape from origin, True where the cross-section at height of a mesh reaching it has its outline."""
    outline = np.zeros(shape, dtype=np.uint8)
    for mesh in (mesh for mesh in meshes if mesh.bounds[0][1] <= height <= mesh.bounds[1][1]):
        section = mesh.section(plane_origin=height * _UP, plane_normal=_UP)
        lines = [np.round((section.vertices[entity.points][:, [0, 2]] - origin) / _WALL_CELL_M).astype(np.int32) for entity in section.entities] if section is not None else []
        cv2.polylines(outline, lines, isClosed=False, color=1, thickness=_WALL_LINE_CELLS)
    return outline.astype(bool)


def wall_map(sim: habitat_sim.Simulator, floor_y: float, heights: Tuple[float, ...]) -> WallMap:
    """The WallMap of the cells the stage's and objects' cross-sections outline at every one of heights above floor_y,
    each mesh sliced only at the heights it reaches (an object can't outline a height above it)."""
    meshes = [mesh for mesh in (stage_world_mesh(sim), *(object_world_mesh(obj, skip_materials=True) for obj in get_all_objects(sim))) if mesh is not None]
    lower, upper = np.min([mesh.bounds[0] for mesh in meshes], axis=0), np.max([mesh.bounds[1] for mesh in meshes], axis=0)
    shape = tuple(int(side) + 1 for side in np.ceil((upper - lower)[[2, 0]] / _WALL_CELL_M))
    return WallMap(np.logical_and.reduce([_section_outline(meshes, floor_y + height, lower[[0, 2]], shape) for height in heights]), lower[[0, 2]])


def in_footprint(box: ObjectBox, points_xz: np.ndarray) -> np.ndarray:
    """Whether each of points_xz lies within _OWN_WALL_CLEARANCE_M of box's footprint (its extents along its x and z
    axes at its center height)."""
    points = np.insert(points_xz, 1, box.center[1], axis=-1)
    local = (points - box.center) @ box.rotation
    return (np.abs(local) <= box.extents / 2 + _OWN_WALL_CLEARANCE_M).all(axis=-1)


def sees_past_walls(walls: WallMap, box: ObjectBox, camera: np.ndarray, surface_points: np.ndarray) -> bool:
    """Whether a top-down line from camera to any of surface_points comes within _OWN_WALL_CLEARANCE_M of box's
    footprint without crossing walls, so the object itself and the wall it stands against don't block it."""
    start, ends = camera[[0, 2]], surface_points[:, [0, 2]]
    steps = np.linspace(0.0, 1.0, int(np.linalg.norm(ends - start, axis=1).max() / (_WALL_CELL_M / 2)) + 2)
    samples = start + steps[None, :, None] * (ends - start)[:, None, :]
    cells = np.round((samples - walls.origin) / _WALL_CELL_M).astype(int)
    rows, columns = np.clip(cells[..., 1], 0, walls.blocked.shape[0] - 1), np.clip(cells[..., 0], 0, walls.blocked.shape[1] - 1)
    before_footprint = np.cumsum(in_footprint(box, samples), axis=1) == 0
    return bool((~(walls.blocked[rows, columns] & before_footprint)).all(axis=1).any())


def _floor_point(pathfinder: habitat_sim.PathFinder, island: int, point: np.ndarray) -> Optional[np.ndarray]:
    """point snapped onto island, None if that moves it over _MAX_SNAP_OFFSET_M horizontally."""
    snapped = np.array(pathfinder.snap_point(mn.Vector3(*point), island_index=island))
    if np.isnan(snapped).any() or np.linalg.norm((snapped - point)[[0, 2]]) > _MAX_SNAP_OFFSET_M:
        return None
    return snapped


def _candidate(surroundings: Surroundings, island: int, box: ObjectBox, ring_point: Tuple[float, float, np.ndarray], cfg: ViewProposalConfig) -> Optional[PoseCandidate]:
    """The pose standing at ring_point's floor point, its camera pitched onto box's center however steep, None unless
    that point is on island and every box corner inside the image."""
    fill, bearing, point = ring_point
    floor = _floor_point(surroundings.sim.pathfinder, island, point)
    if floor is None:
        return None
    camera = floor + surroundings.camera_model.sensor_height * _UP
    offset = box.center - camera
    pitch = float(np.rad2deg(np.arctan2(offset[1], np.linalg.norm(offset[[0, 2]]))))
    rotation = facing_rotation(camera, box.center)
    body_rotation = facing_rotation(camera, np.array([box.center[0], camera[1], box.center[2]]))
    if not corners_in_image(box, camera, rotation, surroundings.camera_model, cfg.corner_margin):
        return None
    area = projected_area_score(box, -offset / np.linalg.norm(offset))
    framing = float(np.exp(-(((fill - cfg.fill_target) / cfg.fill_sigma) ** 2)))
    return PoseCandidate(floor, body_rotation, rotation, fill, bearing, pitch, area, area * framing)


def floor_walls(surroundings: Surroundings, floor_y: float, cfg: ViewProposalConfig) -> WallMap:
    """surroundings' WallMap of the floor at floor_y, made on first use."""
    if floor_y not in surroundings.walls:
        surroundings.walls[floor_y] = wall_map(surroundings.sim, floor_y, cfg.wall_heights)
    return surroundings.walls[floor_y]


def geometric_candidates(surroundings: Surroundings, box: ObjectBox, cfg: ViewProposalConfig) -> Tuple[List[PoseCandidate], Optional[WallMap]]:
    """Every PoseCandidate of box from its floor_island, walls not yet checked, and that floor's WallMap (None without a floor)."""
    floor = floor_island(surroundings.sim.pathfinder, box)
    if floor is None:
        return [], None
    island, floor_y = floor
    standoffs = _standoffs(surroundings.camera_model, box, floor_y + surroundings.camera_model.sensor_height, cfg)
    candidates = [_candidate(surroundings, island, box, ring_point, cfg) for ring_point in _ring(box, floor_y, standoffs, cfg.n_bearings)]
    return [candidate for candidate in candidates if candidate is not None], floor_walls(surroundings, floor_y, cfg)


def propose_poses(surroundings: Surroundings, mesh: trimesh.Trimesh, surface_points: np.ndarray, cfg: ViewProposalConfig) -> Tuple[ObjectBox, List[PoseCandidate]]:
    """The world ObjectBox of a render mesh and every PoseCandidate of it that sees_past_walls to surface_points, best score first."""
    box = object_box(mesh)
    candidates, walls = geometric_candidates(surroundings, box, cfg)
    seen = [candidate for candidate in candidates if sees_past_walls(walls, box, camera_of(candidate, surroundings.camera_model), surface_points)]
    return box, sorted(seen, key=lambda candidate: -candidate.score)
