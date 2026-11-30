"""SUN RGB-D's 2D boxes (SUNRGBDMeta2DBB_v2.mat's groundtruth2DBB, read with scipy; notebooks/sunrgbd_visualization.ipynb)
written as a static COCO test set, <out_dir>/test/test.json and its images in <out_dir>/images/, by
common/utils/dataset_writers.py's CocoFramesWriter; registered as <out_dir's name>_test (common/env_utils/dataset_registry.py),
a training config's DATASETS.TEST scores it. Its vocabulary is
vocabulary.py's frequent classes of the written frames' boxes (--min-occurrences), sorted; the other classes' boxes are left out. Each box is written as its
filled rectangle (box_instances). The NYU Depth V2 frames SUN RGB-D includes are left out
by default: nyu_depth_v2.py writes them as their own test set.

Usage (2,000 random non-NYU frames; vanilla: every class; common_frequent: those with more than 10 objects):
  BASE_DIR=$(pwd) PYTHONPATH=. python habitat_embodied_sl/static_datasets/sunrgbd.py datasets/sunrgbd_vanilla --min-occurrences 1
  BASE_DIR=$(pwd) PYTHONPATH=. python habitat_embodied_sl/static_datasets/sunrgbd.py datasets/sunrgbd_common_frequent
"""
import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio
from detectron2.structures import Instances  # type: ignore
from PIL import Image

from common.utils.dataset_writers import IMAGES_DIR, CocoFramesWriter, box_instances
from habitat_embodied_sl.static_datasets import RAW_DATA_DIR, random_subset, test_set_parser
from habitat_embodied_sl.static_datasets.vocabulary import frequent_classes

SUNRGBD_ROOT = RAW_DATA_DIR / "sunrgbd"


def frame_boxes(entry) -> list:
    """entry's groundtruth2DBB as a list: squeeze_me collapses a 1-box struct array to the struct, a 0-box one to an array."""
    boxes = entry.groundtruth2DBB
    return list(boxes) if isinstance(boxes, np.ndarray) else [boxes]


def frame_instances(boxes: list, image_size: tuple, class_ids: dict) -> Instances:
    """Ground truth of a frame's boxes whose raw class name is in class_ids and that overlap the image, as CocoFramesWriter
    writes it."""
    kept = [(index, box) for index, box in enumerate(boxes) if box.classname in class_ids]
    corners = np.array([box.gtBb2D for _, box in kept], dtype=float).reshape(-1, 4)
    return box_instances(corners, [class_ids[box.classname] for _, box in kept], [{"object_id": index} for index, _ in kept], image_size)


def write_test_set(meta: np.ndarray, frames: list, args: argparse.Namespace) -> Path:
    """Writes meta's frames (indices) as args.out_dir/test, one scene "sunrgbd", and returns that test directory."""
    root, out_dir = args.root, args.out_dir
    boxes = {index: frame_boxes(meta[index]) for index in frames}
    classes = frequent_classes((box.classname for frame in boxes.values() for box in frame), args.min_occurrences)
    categories = sorted(set(classes.values()))
    class_ids = {name: categories.index(category) for name, category in classes.items()}
    info = {"source": str(root), "frames": frames, "min_occurrences": args.min_occurrences}
    writer = CocoFramesWriter(out_dir / "test", info, categories, out_dir / IMAGES_DIR)
    rgbs = ((index, np.asarray(Image.open(root / meta[index].rgbpath[meta[index].rgbpath.index("SUNRGBD"):]).convert("RGB"))) for index in frames)
    writer.write_scene("sunrgbd", ((index, rgb, frame_instances(boxes[index], rgb.shape[:2], class_ids)) for index, rgb in rgbs))
    writer.merge(np.random.default_rng(0))
    return out_dir / "test"


if __name__ == "__main__":
    parser = test_set_parser(__doc__)
    parser.add_argument("--root", type=Path, default=SUNRGBD_ROOT, help="Holds SUNRGBD/ and SUNRGBDMeta2DBB_v2.mat.")
    args = parser.parse_args()
    meta = sio.loadmat(args.root / "SUNRGBDMeta2DBB_v2.mat", struct_as_record=False, squeeze_me=True)["SUNRGBDMeta2DBB"]
    frames = random_subset([index for index, entry in enumerate(meta) if "/NYUdata/" not in entry.rgbpath], args.max_images)
    print(f"Wrote {write_test_set(meta, frames, args)}")
