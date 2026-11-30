"""LVIS v1 val (common/vision/detic.py's register_lvis_v1, under Detic's datasets/) as a static COCO test set of
detection_sources.py: each object
written as its polygons' mask. LVIS is federated, so each category unverified on an image gets an ignored whole-image
iscrowd box there (detection_sources.py's federated).

Usage (vanilla: every class; common_frequent: those with more than 10 objects, each among 2,000 random images):
  BASE_DIR=$(pwd) PYTHONPATH=. python habitat_embodied_sl/static_datasets/lvis_val.py datasets/lvis_vanilla --min-occurrences 1
  BASE_DIR=$(pwd) PYTHONPATH=. python habitat_embodied_sl/static_datasets/lvis_val.py datasets/lvis_common_frequent
"""
import numpy as np
import torch
from detectron2.data import DatasetCatalog  # type: ignore
from detectron2.structures import Instances, polygons_to_bitmask  # type: ignore

from common.vision.detic import LVIS, register_lvis_v1
from habitat_embodied_sl.static_datasets import test_set_parser
from habitat_embodied_sl.static_datasets.detection_sources import Source, federated, write_test_set


def polygon_instances(record: dict, image_size: tuple, class_ids: dict) -> Instances:
    """Ground truth of record's objects whose class is in class_ids, each its polygons' mask."""
    kept = [(index, annotation) for index, annotation in enumerate(record["annotations"]) if annotation["category_id"] in class_ids]
    masks = [polygons_to_bitmask(annotation["segmentation"], *image_size) for _, annotation in kept]
    ground_truth = Instances(image_size)
    ground_truth.gt_masks = torch.from_numpy(np.stack(masks)) if masks else torch.zeros((0, *image_size), dtype=torch.bool)
    ground_truth.gt_classes = torch.tensor([class_ids[annotation["category_id"]] for _, annotation in kept], dtype=torch.long)
    ground_truth.infos = [{"object_id": index} for index, _ in kept]
    return ground_truth


def lvis_val_records() -> list:
    """LVIS v1 val's records, their neg_category_ids and not_exhaustive_category_ids (LVIS ids, from 1) as class indices."""
    register_lvis_v1(["lvis_v1_val"])
    return [
        dict(record, neg_category_ids=[index - 1 for index in record["neg_category_ids"]],
             not_exhaustive_category_ids=[index - 1 for index in record["not_exhaustive_category_ids"]])
        for record in DatasetCatalog.get("lvis_v1_val")
    ]


if __name__ == "__main__":
    args = test_set_parser(__doc__).parse_args()
    print(f"Wrote {write_test_set(Source(LVIS, lvis_val_records(), federated(polygon_instances)), args)}")
