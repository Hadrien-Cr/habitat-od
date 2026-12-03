"""Train set of object views, read from an ObjectViewsWriter json (common/utils/dataset_writers.py): one detectron2
record per view, its frame's image left on disk in the dataset's images folder and its mask as RLE, the record's single annotation labelled with its
object's class. Each record's "shot" says which object it is a view of (key, category_id), that object's rank among its
class's and the view's among the object's: a K-shot dataset's own (habitat_embodied_sl/build_shots.py), else the json's
order. The fully annotated frames of a K-shot dataset have one too (shot_frame_fields), so a ShotDraw keeps the same
frames of both its splits, and they are sampled alike: with replacement, every object of a class as likely whatever its
number of views, classes at N_c ** (1 - temperature), N_c their number of objects. Records are mapped to model inputs by
a detectron2 DatasetMapper."""
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Union

import numpy as np
import torch
from detectron2.data.build import trivial_batch_collator
from detectron2.data.common import MapDataset
from detectron2.structures import BoxMode
from PIL import Image
from pycocotools import mask as mask_util
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from common.utils.plot_utils import rows_mosaic
from common.utils.retrieval import SegmentationStyle, segmentation_tile


@dataclass(frozen=True)
class ShotDraw:
    """A K-shot subset: each class's first shots objects (K) in seed's order, the ranks' for 0, each one's first views
    views (N); 0 keeps every one. A seed's subsets nest, whatever the class set."""

    shots: int = 0
    views: int = 0
    seed: int = 0

    def order(self, shot: dict) -> Union[int, str]:
        return hashlib.md5(f"{self.seed} {shot['key']}".encode()).hexdigest() if self.seed else shot["rank"]


class ObjectViewsDataset(Dataset):
    records: List[dict]

    def __init__(self, records: List[dict]):
        self.records = records

    @classmethod
    def from_json(cls, json_path: Path, images_dir: Path) -> "ObjectViewsDataset":
        """One record per view of every object of json_path, its image in images_dir."""
        data = json.loads(json_path.read_text())
        class_ids = {class_id: class_id for class_id in range(len(data["info"]["categories"]))}
        return cls([
            {
                **_view_record(images_dir, data["frames"][view["frame"]], object_key, entry["gt_class"], view),
                "shot": {"key": object_key, "category_id": entry["gt_class"], "rank": rank, "view_rank": view_rank},
                **shot_frame_fields(data["frames"][view["frame"]], class_ids),
            }
            for rank, (object_key, entry) in enumerate(data["retrieved_objects"].items()) for view_rank, view in enumerate(entry["views"])
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return self.records[index]

    @property
    def has_shots(self) -> bool:
        """Whether every record is a view of some object: not V4_full's frames."""
        return all("shot" in record for record in self.records)

    def drawn(self, draw: ShotDraw) -> "ObjectViewsDataset":
        """The records draw keeps."""
        if not (draw.shots or draw.views):
            return self
        if not self.has_shots:
            raise ValueError(f"{draw} needs records that are views of objects, not fully annotated frames of no object")
        objects, class_keys = {record["shot"]["key"]: record["shot"] for record in self.records}, defaultdict(list)
        for shot in sorted(objects.values(), key=draw.order):
            class_keys[shot["category_id"]].append(shot["key"])
        kept = {key for keys in class_keys.values() for key in keys[:draw.shots or None]}
        max_views = draw.views or len(self.records)
        return ObjectViewsDataset([record for record in self.records if record["shot"]["key"] in kept and record["shot"]["view_rank"] < max_views])

    def sample_weights(self, temperature: float) -> torch.Tensor:
        """Each record's N_c ** -temperature / V_o, N_c the number of objects of its object's class and V_o its object's number of records."""
        shots = [record["shot"] for record in self.records]
        object_records = Counter(shot["key"] for shot in shots)
        class_objects = Counter({shot["key"]: shot["category_id"] for shot in shots}.values())
        return torch.tensor([class_objects[shot["category_id"]] ** -temperature / object_records[shot["key"]] for shot in shots], dtype=torch.double)


def shot_frame_fields(frame: dict, class_ids: Dict[int, int]) -> dict:
    """The record fields of a K-shot dataset's frame, its shot and LVIS's federated ones, their category ids mapped by
    class_ids to class indices; none for another dataset's frame."""
    if "shot_rank" not in frame:
        return {}
    return {
        "shot": {
            "key": frame["object_key"], "category_id": class_ids[frame["shot_category_id"]],
            "rank": frame["shot_rank"], "view_rank": frame["view_rank"],
        },
        **{name: [class_ids[category_id] for category_id in frame[name]] for name in ("neg_category_ids", "not_exhaustive_category_ids")},
    }


def _view_record(image_root: Path, frame: dict, object_key: str, class_id: int, view: dict) -> dict:
    annotation = {
        "bbox": mask_util.toBbox(view["mask"]).tolist(), "bbox_mode": BoxMode.XYWH_ABS, "category_id": class_id,
        "segmentation": view["mask"], "iscrowd": 0,
    }
    return {
        "file_name": str(image_root / f"{view['frame']}.jpg"), "height": frame["height"], "width": frame["width"],
        "image_id": view["frame"], "object_key": object_key, "annotations": [annotation],
    }


def balanced_loader(dataset: ObjectViewsDataset, batch_size: int, mapper: Callable[[dict], dict], temperature: float = 0.5) -> DataLoader:
    """Full batches of dataset's records mapped by mapper, drawn with replacement by their sample_weights, len(dataset) an
    epoch, at least a batch."""
    sampler = WeightedRandomSampler(dataset.sample_weights(temperature), num_samples=max(len(dataset), batch_size), replacement=True)
    return DataLoader(MapDataset(dataset, mapper), batch_size=batch_size, sampler=sampler, collate_fn=trivial_batch_collator, drop_last=True)


def batches_mosaic(batches: Iterable[List[dict]], style: SegmentationStyle) -> Optional[Image.Image]:
    """One mosaic row per batch of mapper-mapped records, each its rgb with its annotations' boxes and classes."""
    return rows_mosaic([[_record_tile(record, style) for record in batch] for batch in batches])


def _record_tile(record: dict, style: SegmentationStyle) -> tuple:
    instances = record["instances"]
    if instances.has("gt_masks"):  # absent on a frame without annotations
        instances.remove("gt_masks")
    frame = Path(record["file_name"]).stem
    label = f"{record['object_key']} @ {frame}" if "object_key" in record else frame
    return segmentation_tile(np.ascontiguousarray(record["image"].permute(1, 2, 0).numpy()), instances, style, label)
