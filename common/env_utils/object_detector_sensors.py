import logging
from typing import Any, Optional

import cv2
import torch
import habitat # type: ignore
import numpy as np
from gym import spaces
from habitat.core.registry import registry # type: ignore[import]
from habitat.config.default_structured_configs import ObjectDetectorGTSensorConfig  # type: ignore[import]
from detectron2.structures import Boxes, Instances

from common.env_utils import object_annotations
from common.env_utils.object_annotations import ObjectAnnotation
from common.env_utils.visibility_utils import VisibilityFilter, mesh_visibility_fraction, occlusion, unclipped_depth

log = logging.getLogger(__name__)

FILTER_KEYS = ("filtered_class", "filtered_low_area", "filtered_low_visibility")


def _depth_range(sim) -> tuple:
    """(min_depth, max_depth) habitat-lab clips sim's depth frames to; a raw habitat_sim.Simulator's are unclipped, 0 where nothing is hit."""
    if not hasattr(sim, "habitat_config"):
        return 0.0, np.inf
    depth_sensor = sim.habitat_config.agents.main_agent.sim_sensors.depth_sensor
    return depth_sensor.min_depth, depth_sensor.max_depth


@registry.register_sensor
class ObjectDetectorGTSensor(habitat.Sensor): # type: ignore
    scene: str
    env_name: str
    vocab_name: str
    camera_hfov: float
    depth_range: tuple
    min_area_fraction: float
    filter_low_visibility: bool
    visibility_filter: VisibilityFilter
    filter_classes: Optional[set[str]]
    annotation: ObjectAnnotation

    def __init__(self, sim, config: ObjectDetectorGTSensorConfig, **kwargs: Any) -> None:
        super().__init__(config=config)
        self._sim = sim
        self.scene = ""
        self.annotation = None # type: ignore - populated by setup_semantic_labels()

        self.env_name = config.env_name
        self.vocab_name = config.vocab_name
        self.min_area_fraction = config.min_area_fraction
        self.filter_low_visibility = config.filter_low_visibility
        self.visibility_filter = VisibilityFilter(config.min_mesh_visibility_fraction, config.max_occlusion)
        # None means keep every class (except "unknown", always dropped) - see decompose_frame.
        self.filter_classes = set(config.filter_classes) if config.filter_classes else None
        self.camera_hfov = next(
            float(spec.hfov)
            for spec in self._sim.config.agents[0].sensor_specifications
            if spec.uuid == "depth"
        )
        self.depth_range = _depth_range(sim)

    def get_classes(self) -> list[str]:
        return self.annotation.classes

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return "bbsgt"

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return habitat.SensorTypes.MEASUREMENT # type: ignore

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(
            low=np.finfo(np.float32).min,
            high=np.finfo(np.float32).max,
            shape=(3,),
            dtype=np.float32,
        )

    def get_observation(self, *args: Any, **kwargs: Any):
        semantic_obs = kwargs['observations']['semantic']
        depth_obs = kwargs['observations']['depth']
        assert self.scene == self._sim.curr_scene_name, "Scene has changed since last setup of semantic labels. This should not happen, make sure to call setup_semantic_labels on the environment wrapper when changing scenes."
        return self.decompose_frame(semantic_obs, depth_obs=depth_obs)

    def decompose_frame(
        self, semantic_obs: np.ndarray, depth_obs: np.ndarray
    ) -> dict:
        # habitat-lab's step observations carry a channel axis the simulator's own (teleport, reset) don't
        semantic_obs, depth_obs = semantic_obs.reshape(semantic_obs.shape[:2]), depth_obs.reshape(depth_obs.shape[:2])
        detections = []
        classes = self.annotation.classes
        values = [v for v in set(semantic_obs.ravel().tolist()) if v != 0]
        depth = unclipped_depth(depth_obs, *self.depth_range)
        camera = self._sim.get_agent(0).get_state().sensor_states["depth"]

        for semantic_id in values:
            decoded = self.annotation.semantic_id_to_classid_obj_id(semantic_id)
            if decoded is None:
                continue
            class_id, obj_id = decoded

            mask = (semantic_obs == semantic_id).astype("uint8")

            assert class_id < len(classes), f"Class id {class_id} for semantic id {semantic_id} is out of range for vocabulary {classes}"

            filtered_class = classes[class_id] == "unknown" or (self.filter_classes is not None and classes[class_id] not in self.filter_classes)

            x, y, w, h = cv2.boundingRect(mask)
            bbx_area = w * h

            filtered_low_area = False
            filtered_low_visibility = False
            visibility_fraction, object_occlusion = 1.0, 0.0

            if bbx_area < self.min_area_fraction * mask.size:
                filtered_low_area = True

            elif self.filter_low_visibility:
                visibility_fraction = mesh_visibility_fraction(self.annotation.dimensions_by_obj_id[obj_id], mask.astype(bool), depth_obs)
                object_occlusion = occlusion(self.annotation.box_by_obj_id[obj_id], depth, camera.position, camera.rotation, self.camera_hfov)
                filtered_low_visibility = not self.visibility_filter.keeps(visibility_fraction, object_occlusion)

            detections.append({
                "class_id": torch.tensor(class_id).unsqueeze(0),
                "bounding_box": torch.tensor([x, y, x + w, y + h]).unsqueeze(0),
                "mask": torch.from_numpy(mask).bool().unsqueeze(0),
                "info": {
                    "object_id": obj_id,
                    "env_name": self.env_name,
                    **dict(zip(FILTER_KEYS, (filtered_class, filtered_low_area, filtered_low_visibility))),
                    "visibility_fraction": visibility_fraction,
                    "occlusion": object_occlusion,
                }
            })

        if not detections:
            return {'instances': Instances(
                image_size=(semantic_obs.shape[0], semantic_obs.shape[1]),
                pred_boxes=Boxes(torch.zeros((0,4))),
                pred_classes=torch.zeros((0,)).long(),
                pred_masks=torch.zeros((0, *semantic_obs.shape[:2]), dtype=torch.bool),
                scores=torch.zeros((0,)),
                infos=np.zeros((0,), dtype=object),
            )}

        get_center = lambda bbx: ((bbx[2] + bbx[0]) / 2.0, (bbx[3] + bbx[1]) / 2.0)
        sorted_detections = sorted(detections, key=lambda d: get_center(d["bounding_box"][0])[0] + get_center(d["bounding_box"][0])[1], reverse=False)
        pred_boxes = torch.cat([d["bounding_box"] for d in sorted_detections])
        pred_classes = torch.cat([d["class_id"] for d in sorted_detections])
        pred_masks = torch.cat([d["mask"] for d in sorted_detections])
        infos = np.array([d["info"] for d in sorted_detections], dtype=object)

        return {'instances': Instances(
            image_size=(semantic_obs.shape[0], semantic_obs.shape[1]),
            pred_boxes=Boxes(pred_boxes),
            pred_classes=pred_classes,
            pred_masks=pred_masks,
            scores=torch.ones(len(sorted_detections)),
            infos=infos,
        )}

    def setup_semantic_labels(self,)  -> None:
        self.scene = self._sim.curr_scene_name
        self.annotation = object_annotations.setup_semantic_labels(self._sim, self.env_name, self.vocab_name)
