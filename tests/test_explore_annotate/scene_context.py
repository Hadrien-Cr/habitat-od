"""Scene context for graph_viewer.html's 3D map: the agent's own colored point cloud (every frame's depth back-projected
with its rgb, voxel-averaged at _CLOUD_VOXEL_SIZE) and the record's ground-truth scene mesh with its texture sampled per
vertex, both cut _CEILING_MARGIN above the agent's median camera height so the map is seen from above; the fused belief
objects' points, each belief in its timeline color; and each ground-truth object's views lifted to world points."""
import cv2
import numpy as np
import open3d as o3d
import torch
import trimesh

from typing import List

from common.utils.coco_utils import decoded_mask
from common.utils.concept_graph import ConceptGraphObject
from common.utils.image_memory import Frame
from common.utils.projection_utils import DepthCamera, downsample_points, nearest_resized, object_points
from common.utils.raw_scene import RawScene
from timeline import object_rgb

_CLOUD_VOXEL_SIZE = 0.04
_CEILING_MARGIN = 0.8


def colored_frame_cloud(frame: Frame, camera: DepthCamera) -> o3d.geometry.PointCloud:
    """frame's depth pixels within the camera's range as world points, each with its rgb pixel's color, voxel-averaged."""
    depth = torch.as_tensor(np.asarray(frame.depth)).squeeze()
    in_range = ((depth > camera.min_depth) & (depth < camera.max_depth)).numpy()
    rgb = cv2.resize(frame.rgb, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(object_points(frame.depth, frame.pose, np.ones_like(in_range), camera)))
    cloud.colors = o3d.utility.Vector3dVector(rgb[in_range] / 255.0)
    return cloud.voxel_down_sample(_CLOUD_VOXEL_SIZE)


def ceiling_height(raw: RawScene) -> float:
    return float(np.median([frame.pose[1, 3] for frame in raw.frames.values()])) + _CEILING_MARGIN


def rgb_cloud_record(raw: RawScene) -> dict:
    """Every frame's colored_frame_cloud merged, voxel-averaged again, without what lies above ceiling_height."""
    cloud = o3d.geometry.PointCloud()
    for frame in raw.frames.values():
        cloud += colored_frame_cloud(frame, raw.camera)
    cloud = cloud.voxel_down_sample(_CLOUD_VOXEL_SIZE)
    points, colors = np.asarray(cloud.points), (np.asarray(cloud.colors) * 255).astype(int)
    kept = points[:, 1] < ceiling_height(raw)
    return {"points": points[kept].round(3).tolist(), "colors": colors[kept].tolist()}


def mesh_record(raw: RawScene) -> dict:
    """The ground-truth scene mesh without its faces wholly above ceiling_height, its texture sampled per vertex."""
    mesh = raw.scene_mesh
    colors = mesh.visual.to_color().vertex_colors[:, :3] if isinstance(mesh.visual, trimesh.visual.TextureVisuals) else np.full((len(mesh.vertices), 3), 200)
    faces = mesh.faces[(mesh.vertices[mesh.faces][:, :, 1] < ceiling_height(raw)).any(axis=1)]
    return {"vertices": np.asarray(mesh.vertices).round(3).tolist(), "faces": faces.tolist(), "colors": np.asarray(colors).astype(int).tolist()}


def belief_cloud_record(beliefs: List[ConceptGraphObject], ids: List[int]) -> List[dict]:
    """Each fused belief's id, timeline color and points."""
    return [{"id": belief_id, "color": list(object_rgb(belief_id)), "points": belief.points.round(3).tolist()} for belief, belief_id in zip(beliefs, ids)]


def ground_truth_cloud_record(raw: RawScene, classes: List[str]) -> List[dict]:
    """Each ground-truth object's class, color and the world points of its views' masks (ignore regions left out), lifted
    at the depth's resolution and voxel-downsampled at _CLOUD_VOXEL_SIZE."""
    points = {}
    for view in (view for view in raw.ground_truth_views if not view.ignore):
        frame = raw.frames[view.frame_id]
        mask = nearest_resized(decoded_mask(view.rle), np.squeeze(frame.depth).shape).bool().numpy()
        points.setdefault((view.object_id, view.class_id), []).append(object_points(frame.depth, frame.pose, mask, raw.camera))
    return [
        {"id": object_id, "class": classes[class_id], "color": list(object_rgb(object_id)), "points": downsample_points(np.concatenate(lifted), _CLOUD_VOXEL_SIZE).round(3).tolist()}
        for (object_id, class_id), lifted in points.items()
    ]
