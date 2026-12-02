"""
The K-shot draw and sampling of common/utils/object_views_dataset.py, without the simulator or a GPU: draws keep K objects
per class and their first N views, nest within a seed, leave gaps in the ranks alone and don't depend on the class set;
every object of a class is as likely to be sampled whatever its number of views; and training's loader
(habitat_embodied_sl/main.py) redraws each epoch, so it reaches every shot of a set smaller than its run.
"""
from collections import Counter
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import habitat_embodied_sl.main as training
from common.utils.object_views_dataset import ObjectViewsDataset, ShotDraw, balanced_loader


def records(class_views: dict) -> list:
    """Records of {class id: each object's number of views}, ranked 0, 2, 4, ... as between failed shots, last ranks first."""
    return [
        {"image_id": f"{class_id}/{index}/{view_rank}", "shot": {"key": f"{class_id}/{index}", "category_id": class_id, "rank": 2 * index, "view_rank": view_rank}}
        for class_id, views in class_views.items() for index, count in reversed(list(enumerate(views))) for view_rank in range(count)
    ]


def drawn_keys(dataset: ObjectViewsDataset, draw: ShotDraw) -> set:
    return {record["shot"]["key"] for record in dataset.drawn(draw).records}


def test_seed_0_keeps_the_first_objects_and_views():
    dataset = ObjectViewsDataset(records({0: [4, 1, 4], 1: [2]}))
    kept = dataset.drawn(ShotDraw(shots=2, views=3)).records
    assert {record["image_id"] for record in kept} == {"0/0/0", "0/0/1", "0/0/2", "0/1/0", "1/0/0", "1/0/1"}
    assert dataset.drawn(ShotDraw(seed=1)).records == dataset.records


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_draws_nest_and_do_not_depend_on_the_class_set(seed):
    dataset, smaller = ObjectViewsDataset(records({0: [2] * 20, 1: [2] * 20})), ObjectViewsDataset(records({1: [2] * 20}))
    draws = [drawn_keys(dataset, ShotDraw(shots, 1, seed)) for shots in (1, 5, 10, 20)]
    assert [len(keys) for keys in draws] == [2, 10, 20, 40]
    assert all(small < large for small, large in zip(draws, draws[1:]))
    assert drawn_keys(smaller, ShotDraw(5, 1, seed)) == {key for key in draws[1] if key.startswith("1/")}


def test_seeds_draw_differently():
    dataset = ObjectViewsDataset(records({0: [1] * 20}))
    draws = [frozenset(drawn_keys(dataset, ShotDraw(5, 1, seed))) for seed in (0, 1, 2)]
    assert len(set(draws)) == 3


def test_frames_of_no_object_cannot_be_drawn():
    frames = ObjectViewsDataset([{"image_id": 1}])
    assert not frames.has_shots and frames.drawn(ShotDraw()) is frames
    with pytest.raises(ValueError):
        frames.drawn(ShotDraw(shots=5))


def test_objects_are_as_likely_whatever_their_number_of_views():
    dataset = ObjectViewsDataset(records({0: [4, 1, 2, 3], 1: [4]}))
    weights, object_weights = dataset.sample_weights(0.5), Counter()
    for record, weight in zip(dataset.records, weights.tolist()):
        object_weights[record["shot"]["key"]] += weight
    assert np.allclose([object_weights[f"0/{index}"] for index in range(4)], 4 ** -0.5)
    assert np.isclose(object_weights["1/0"], 1.0)


def test_training_loader_redraws_every_epoch(monkeypatch):
    """Also from fewer records than a batch holds."""
    torch.manual_seed(0)
    monkeypatch.setattr(training, "DatasetMapper", lambda **kwargs: lambda record: record["image_id"])
    monkeypatch.setattr(training.detection_utils, "build_augmentation", lambda cfg, is_train: [])
    cfg = SimpleNamespace(SOLVER=SimpleNamespace(IMS_PER_BATCH=4))
    for class_views in ({class_id: [1] for class_id in range(30)}, {0: [1, 1]}):
        dataset = ObjectViewsDataset(records(class_views))
        loader = training.ObjectViewsTrainer.build_train_loader(SimpleNamespace(train_dataset=dataset), cfg)
        batches = list(islice(loader, 200))
        assert all(len(batch) == 4 for batch in batches)
        assert {image_id for batch in batches for image_id in batch} == {record["image_id"] for record in dataset.records}


def test_balanced_loader_draws_objects_equally():
    torch.manual_seed(0)
    dataset = ObjectViewsDataset(records({0: [4, 1]}))
    loader = balanced_loader(dataset, 5, lambda record: record["shot"]["key"])
    counts = Counter(key for _ in range(800) for batch in loader for key in batch)
    assert abs(counts["0/0"] / sum(counts.values()) - 0.5) < 0.03
