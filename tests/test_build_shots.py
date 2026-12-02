"""
habitat_fewshot_od/build_shots.py on small synthetic raw runs, one like collect_shots.py's and one like scrape_shots.py's,
without the simulator or a GPU: both splits of a dataset must hold the same frames, object_ds labelling the shots' regions
only and train every region of the dataset's classes, each frame saying which shot and view it is and which classes its
unmatched proposals may be negatives of. A class whose instances the ground truth doesn't all label must never be
exhaustive, the records training loads from both splits must draw the same frames and carry the same class indices,
a failed shot must keep the later ones' ranks, a class must not delete the frames of one whose name it
starts (table, table_lamp), and a run with a scene left to record must be refused.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from detectron2.data import DatasetCatalog, MetadataCatalog
from omegaconf import OmegaConf

from common.env_utils.dataset_registry import register_dataset
from common.utils.coco_utils import write_json
from common.utils.dataset_writers import box_instances
from common.utils.object_views_dataset import ObjectViewsDataset, ShotDraw
from common.utils.raw_scene import RECORD_JSON, save_annotated_frames, save_views
from habitat_fewshot_od.build_shots import main

_SIZE = (64, 64)
_SCENE = "scene_1"


def save_record(raw_dir: Path, classes: list, frames: list, shots: list) -> None:
    """Saves raw_dir's record: frames lists each frame's (object id, class) instances, as boxes side by side."""
    annotated = [
        (frame_id, np.full((*_SIZE, 3), 40 * frame_id, dtype=np.uint8), box_instances(
            np.array([[8 * index, 8, 6, 6] for index in range(len(instances))], dtype=float), [classes.index(name) for _, name in instances],
            [{"object_id": object_id, "visibility_fraction": 1.0, "occlusion": 0.0} for object_id, _ in instances], _SIZE,
        ))
        for frame_id, instances in enumerate(frames)
    ]
    save_views(raw_dir, save_annotated_frames(raw_dir, annotated))
    write_json(raw_dir / RECORD_JSON, {"scene": raw_dir.name, "shots": shots})


def shot(handle: str, class_name: str, object_id: int, views: list) -> dict:
    return {"handle": handle, "class": class_name, "object_id": object_id, "status": "ok" if views else "failed", "views": views}


def build(tmp_path: Path, raw_run: Path, vocab_name: str) -> tuple:
    """The object_ds and train jsons main builds from raw_run."""
    config = tmp_path / "build.yaml"
    OmegaConf.save({"run_name": "built", "raw_run": str(raw_run), "dataset_root": str(tmp_path / "datasets"), "vocab_name": vocab_name}, config)
    main(config)
    root = tmp_path / "datasets" / "built"
    regions, full = (json.loads((root / split / f"{split}.json").read_text()) for split in ("object_ds", "train"))
    assert {f"{key}.jpg" for key in regions["frames"]} == {image["file_name"] for image in full["images"]}
    assert all((root / "images" / image["file_name"]).exists() for image in full["images"])
    return regions, full


@pytest.fixture
def sim_run(tmp_path: Path) -> Path:
    """chair, bed and sofa are PROCTHOR30's, spoon is not. Frame 0 shows one labelled chair and one left out, frame 1 two
    labelled chairs, frame 2 a bed and a sofa, another sofa left out beside the labelled one, frame 3 is a spoon's."""
    raw_run, classes = tmp_path / "raw" / "sim", ["spoon", "chair", "bed", "sofa"]
    run_shots = {"chair": [["elsewhere", "failed"], [_SCENE, "chair_a"], [_SCENE, "chair_b"]], "bed": [[_SCENE, "bed_a"]], "spoon": [["spoons", "spoon_a"], [_SCENE, "spoon_b"]]}
    save_record(raw_run / _SCENE, classes, [[(5, "chair"), (9, "spoon")], [(5, "chair"), (6, "chair")], [(7, "bed"), (8, "sofa")], [(9, "spoon")]], [
        shot("chair_a", "chair", 5, [
            {"frame_id": 0, "present_classes": ["chair", "spoon"], "unlabelled_classes": ["chair"]},
            {"frame_id": 1, "present_classes": ["chair"], "unlabelled_classes": []},
        ]),
        shot("chair_b", "chair", 6, []),
        shot("bed_a", "bed", 7, [{"frame_id": 2, "present_classes": ["bed", "sofa"], "unlabelled_classes": ["sofa"]}]),
        shot("spoon_b", "spoon", 9, [{"frame_id": 3, "present_classes": ["spoon"], "unlabelled_classes": []}]),
    ])
    save_record(raw_run / "elsewhere", classes, [], [shot("failed", "chair", 1, [])])
    OmegaConf.save({"classes": classes, "shots": run_shots}, raw_run / "config.yaml")
    return raw_run


def test_both_splits_of_a_sim_run(tmp_path: Path, sim_run: Path):
    regions, full = build(tmp_path, sim_run, "PROCTHOR30")  # without the "spoons" scene, which only a spoon needs
    chair, bed, sofa = 0, 1, 2
    assert regions["info"]["categories"] == ["chair", "bed", "sofa"]
    assert set(regions["frames"]) == {f"{_SCENE}_{frame_id}" for frame_id in range(3)}
    assert {key: (entry["gt_class"], len(entry["views"])) for key, entry in regions["retrieved_objects"].items()} == {f"{_SCENE}/chair_a": (chair, 2), f"{_SCENE}/bed_a": (bed, 1)}
    assert [frame["shot_rank"] for frame in regions["frames"].values()] == [1, 1, 0]
    assert [frame["view_rank"] for frame in regions["frames"].values()] == [0, 1, 0]
    assert [frame["neg_category_ids"] for frame in regions["frames"].values()] == [[bed, sofa], [bed, sofa], [chair]]
    assert [frame["not_exhaustive_category_ids"] for frame in regions["frames"].values()] == [[chair], [chair], []]

    images = {image["file_name"]: image for image in full["images"]}
    frames = [images[f"{_SCENE}_{frame_id}.jpg"] for frame_id in range(3)]
    assert {category["name"]: category["id"] for category in full["categories"]} == {"chair": 1, "bed": 2, "sofa": 3}
    assert [sorted(annotation["category_id"] for annotation in full["annotations"] if annotation["image_id"] == frame["id"]) for frame in frames] == [[1], [1, 1], [2, 3]]
    assert [frame["shot_category_id"] for frame in frames] == [1, 1, 2]
    assert [frame["neg_category_ids"] for frame in frames] == [[2, 3], [2, 3], [1]]
    assert [frame["not_exhaustive_category_ids"] for frame in frames] == [[1], [], [3]]


def test_loaded_records_of_both_splits_agree(tmp_path: Path, sim_run: Path):
    build(tmp_path, sim_run, "PROCTHOR30")
    names = [register_dataset(tmp_path / "datasets" / "built" / split) for split in ("object_ds", "train")]
    try:
        regions, full = (ObjectViewsDataset(DatasetCatalog.get(name)) for name in names)
        assert MetadataCatalog.get(names[0]).thing_classes == MetadataCatalog.get(names[1]).thing_classes == ["chair", "bed", "sofa"]
    finally:
        for name in names:
            DatasetCatalog.remove(name)
            MetadataCatalog.remove(name)
    by_frame = [{Path(record["file_name"]).stem: record for record in dataset.records} for dataset in (regions, full)]
    assert by_frame[0].keys() == by_frame[1].keys()
    for frame, region_record in by_frame[0].items():
        full_record = by_frame[1][frame]
        assert region_record["shot"] == full_record["shot"]
        assert region_record["neg_category_ids"] == full_record["neg_category_ids"]
        assert region_record["shot"]["category_id"] == region_record["annotations"][0]["category_id"]
        assert not set(full_record["neg_category_ids"]) & {annotation["category_id"] for annotation in full_record["annotations"]}
    assert by_frame[1][f"{_SCENE}_2"]["not_exhaustive_category_ids"] == [2]
    for draw in (ShotDraw(1, 1), ShotDraw(1, 2), ShotDraw(20, 4, 1)):
        region_frames, full_frames = ({Path(record["file_name"]).stem for record in dataset.drawn(draw).records} for dataset in (regions, full))
        assert region_frames == full_frames
    assert regions.sample_weights(0.5).sum() == full.sample_weights(0.5).sum()


def test_web_classes_sharing_a_prefix(tmp_path: Path):
    """Each class is a scene; only the queried class's labels are exhaustive, and only where they all are in the split."""
    raw_run, classes = tmp_path / "raw" / "web", ["table_lamp", "table"]
    view = {"frame_id": 1, "present_classes": ["table", "table_lamp"]}
    save_record(raw_run / "table", classes, [[(0, "table")], [(0, "table"), (1, "table"), (2, "table_lamp")]], [shot("0", "table", 0, []), shot("1", "table", 0, [view])])
    save_record(raw_run / "table_lamp", classes, [[], [(0, "table_lamp")]], [shot("1", "table_lamp", 0, [view])])
    OmegaConf.save({"classes": classes}, raw_run / "config.yaml")
    for _ in range(2):  # a rebuild, which first deletes the earlier build's frames
        regions, full = build(tmp_path, raw_run, "HSSD30")
    lamp, table = regions["info"]["categories"].index("table_lamp"), regions["info"]["categories"].index("table")
    assert set(regions["frames"]) == {"table_1", "table_lamp_1"}
    assert regions["frames"]["table_1"]["shot_rank"] == 1
    assert regions["frames"]["table_1"]["not_exhaustive_category_ids"] == [table]
    assert regions["frames"]["table_lamp_1"]["not_exhaustive_category_ids"] == []
    images = {image["file_name"]: image for image in full["images"]}
    assert images["table_1.jpg"]["not_exhaustive_category_ids"] == [lamp + 1]


def test_incomplete_run_is_refused(tmp_path: Path, sim_run: Path):
    (sim_run / "elsewhere" / RECORD_JSON).unlink()
    with pytest.raises(ValueError, match="elsewhere"):
        build(tmp_path, sim_run, "PROCTHOR30")
    assert not (tmp_path / "datasets").exists()
