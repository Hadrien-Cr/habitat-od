"""Registers built dataset splits (common/utils/dataset_writers.py shape: <dataset>/<split>/<split>.json, its images in
<dataset>/images/) with detectron2, lazily, each as <dataset folder>_<split>, e.g. procthor_30c_eval_test or
procthor_30c_V2_drop_add_object_ds, so configs name them in DATASETS.TRAIN and DATASETS.TEST: fully annotated frames as
COCO instances, each annotation keeping its object_id, and a K-shot dataset's train frames their shot and federated
fields (shot_frame_fields), and object views (an OBJECT_DS_DIR split) as ObjectViewsDataset's records. A K-shot draw's
frames are also written and registered as a test split of their own (register_drawn_train_split). A split's thing_classes are set once it is loaded (load_dataset)."""
import json
import os
from pathlib import Path

from detectron2.data import DatasetCatalog, MetadataCatalog  # type: ignore
from detectron2.data.datasets import load_coco_json  # type: ignore

from common.utils.coco_utils import write_json
from common.utils.dataset_writers import DATASETS_DIR, IMAGES_DIR, OBJECT_DS_DIR, TRAIN_DIR, split_json_path
from common.utils.object_views_dataset import ObjectViewsDataset, ShotDraw, shot_frame_fields
from common.utils.retrieval import SegmentationStyle

DATASETS_ROOT = Path(DATASETS_DIR)


def register_dataset(split_dir: Path) -> str:
    """Registers split_dir's <split>.json as <its parent directory's name>_<its name>, so the splits of different datasets
    don't collide; its name. Idempotent: a name already in DatasetCatalog is left as-is."""
    name, json_path, images_dir = f"{split_dir.parent.name}_{split_dir.name}", split_json_path(split_dir), split_dir.parent / IMAGES_DIR
    if name in DatasetCatalog:
        return name
    if split_dir.name == OBJECT_DS_DIR:
        DatasetCatalog.register(name, lambda: _object_view_records(name, json_path, images_dir))
    else:
        load_records = _train_frame_records if split_dir.name == TRAIN_DIR else _frame_records
        DatasetCatalog.register(name, lambda: load_records(name, json_path, images_dir))
        MetadataCatalog.get(name).set(json_file=str(json_path), image_root=str(images_dir), evaluator_type="coco")
    return name


def _frame_records(name: str, json_path: Path, images_dir: Path) -> list:
    return load_coco_json(str(json_path), str(images_dir), name, extra_annotation_keys=["object_id"])


def _train_frame_records(name: str, json_path: Path, images_dir: Path) -> list:
    """_frame_records with their images' shot_frame_fields, which load_coco_json leaves out."""
    records = _frame_records(name, json_path, images_dir)
    images = {image["id"]: image for image in json.loads(json_path.read_text())["images"]}
    class_ids = MetadataCatalog.get(name).thing_dataset_id_to_contiguous_id
    return [{**record, **shot_frame_fields(images[record["image_id"]], class_ids)} for record in records]


def _object_view_records(name: str, json_path: Path, images_dir: Path) -> list:
    """ObjectViewsDataset's records of json_path, its categories set as name's thing_classes."""
    MetadataCatalog.get(name).set(thing_classes=json.loads(json_path.read_text())["info"]["categories"])
    return ObjectViewsDataset.from_json(json_path, images_dir).records


def register_drawn_train_split(train_name: str, draw: ShotDraw) -> str:
    """Registers the frames draw keeps of train_name's K-shot dataset (its object_ds or train split), every box of its
    train split labelled, as a split of their own, train_k<K>n<N>[_s<seed>], written into the dataset; its name."""
    dataset_dir = next(path for path in DATASETS_ROOT.iterdir() if train_name in (f"{path.name}_{OBJECT_DS_DIR}", f"{path.name}_{TRAIN_DIR}"))
    full_frames = register_dataset(dataset_dir / TRAIN_DIR)
    kept = {Path(record["file_name"]).name for record in ObjectViewsDataset(DatasetCatalog.get(full_frames)).drawn(draw).records}
    data = json.loads(split_json_path(dataset_dir / TRAIN_DIR).read_text())
    images = [image for image in data["images"] if image["file_name"] in kept]
    image_ids = {image["id"] for image in images}
    split_dir = dataset_dir / f"{TRAIN_DIR}_k{draw.shots}n{draw.views}{f'_s{draw.seed}' if draw.seed else ''}"
    partial = split_dir / f".{os.getpid()}.json"  # renamed once written: runs of the same draw may write it at once
    write_json(partial, {**data, "images": images, "annotations": [annotation for annotation in data["annotations"] if annotation["image_id"] in image_ids]})
    partial.replace(split_json_path(split_dir))
    return register_dataset(split_dir)


def register_datasets(root: Path = DATASETS_ROOT) -> None:
    """register_dataset of every split of every dataset under root."""
    for json_path in sorted(root.glob("*/*/*.json")):
        if json_path.stem == json_path.parent.name:
            register_dataset(json_path.parent)


def load_dataset(name: str) -> str:
    """Loads the registered split name, which sets its thing_classes, and gives each class a color for drawing; its name."""
    DatasetCatalog.get(name)
    meta = MetadataCatalog.get(name)
    if not meta.get("thing_colors"):
        meta.thing_colors = SegmentationStyle.of(meta.thing_classes).colors
    return name
