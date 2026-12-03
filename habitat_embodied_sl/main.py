"""Fine-tuning entry point for habitat_embodied_sl/meta_arch.py's CustomFT_Detic on the train split its config names in
DATASETS.TRAIN (common/env_utils/dataset_registry.py's names): one variant's dataset (habitat_embodied_sl/build_dataset.py),
an object-view split (V1_pseudo, V2_drop_add, V3_cls_box_drop_add) or V4_full's frames with every ground-truth instance,
or a K-shot dataset's (habitat_embodied_sl/build_shots.py), its shots' regions or all of its frames' -- cut to the K-shot
subset its DATASETS.SHOTS, VIEWS and SHOT_SEED draw, and scored against DATASETS.TEST, whose first split (build_eval.py's val or test split) gives the training classes,
and at the last evaluation, for a K-shot draw, against the drawn frames themselves, every box labelled (register_drawn_train_split). For a plain COCO architecture trained from scratch/a COCO checkpoint
instead (e.g. BoxSup-C2_L_CLIP_SwinB_896b32_4x), use pretrain.py.

Key methods:
  ObjectViewsTrainer.build_model        -- CustomFT_Detic loaded from cfg.MODEL.WEIGHTS, its
                                            zero-shot classifier reset to the test set's classes,
                                            its teacher loaded from the checkpoint's
                                            backbone and proposal generator.
  ObjectViewsTrainer.build_train_loader -- balanced_loader over a DATASETS.TRAIN split whose
                                            records are views of objects (detectron2's shuffled
                                            loader over V4_full's frames), its frames resized and
                                            flipped as cfg.INPUT's MIN_SIZE_TRAIN and RANDOM_FLIP
                                            say (test frames: MIN_SIZE_TEST), started again after
                                            each epoch since SimpleTrainer.run_step expects an
                                            infinite iterable.
  ObjectViewsTrainer.build_optimizer    -- Detic's build_custom_optimizer, so SOLVER.OPTIMIZER and
                                            SOLVER.BACKBONE_MULTIPLIER apply (detectron2's own is SGD only).
ObjectViewsTrainer.test scores the first DATASETS.TEST split at every evaluation, and at the last one every DATASETS.TEST
split (e.g. procthor_30c's train frames and habitat_embodied_sl/static_datasets/nyu_depth_v2.py's set), each in its own vocabulary, the classifier
reset to its classes' CLIP embeddings meanwhile: their initial scores are the source model's (score_source.py).
Dataset registration, the evaluator-wired Trainer base (each evaluation's sample predictions logged to TensorBoard), and
final-checkpoint reporting are shared with pretrain.py via common/utils/detectron_trainer.py. After training,
write_run_analysis adds per-class and box-size plots and tables to the run's logs.

Single-GPU only (no launch()/--num-gpus, unlike pretrain.py).

Usage (--config-file required; run.sh names each run's train split in DATASETS.TRAIN):
  PYTHONPATH=. python habitat_embodied_sl/main.py --config-file habitat_embodied_sl/config/r50_procthor_30c_embodied_sl.yaml \
      --run-name r50_procthor_30c_embodied_sl_V2_drop_add DATASETS.TRAIN '("procthor_30c_V2_drop_add_object_ds",)'
"""
import csv
from collections import Counter
from itertools import chain, repeat
from pathlib import Path
from typing import Callable

import numpy as np
from detectron2.data import DatasetCatalog, DatasetMapper, MetadataCatalog, build_detection_train_loader, detection_utils  # type: ignore
from detectron2.engine import default_argument_parser, default_setup, hooks as detectron2_hooks  # type: ignore
from detectron2.engine import defaults as detectron2_defaults  # type: ignore

from common.env_utils.dataset_registry import load_dataset, register_datasets, register_drawn_train_split
from common.utils.detectron_trainer import IMAGE_LOG_SAMPLES, GpuIdleHook, InitialEvalHook, PeriodicImageWriter, Trainer, report_results
from common.utils.dataset_writers import frame_scene
from common.utils.object_views_dataset import ObjectViewsDataset, ShotDraw, balanced_loader
from common.utils.plot_utils import (
    class_ap_history, load_metrics, plot_box_areas, plot_class_ap, plot_embedding_tsne, plot_metrics, plot_similarity_triangle,
)
from common.vision.detic import build_vocabulary_model, dataset_vocabulary, detic_cfg, reset_vocabulary
from detic.custom_solver import build_custom_optimizer  # type: ignore

import habitat_embodied_sl.meta_arch  # noqa: F401  registers CustomFT_Detic/PositiveOnlyDeticCascadeROIHeads

# default_setup logs the config through _highlight's terminal colour codes, which land in log.txt too
detectron2_defaults._highlight = lambda code, filename: code


class ObjectViewsTrainer(Trainer):
    """vocabulary/train_dataset must be set before __init__ (i.e. super().__init__) runs, since
    DefaultTrainer.__init__ calls build_model/build_train_loader before cfg is stored on self."""

    def __init__(self, cfg, vocabulary, train_dataset: ObjectViewsDataset):
        self.vocabulary = vocabulary
        self.train_dataset = train_dataset
        super().__init__(cfg)

    def build_model(self, cfg):
        return build_vocabulary_model(cfg, self.vocabulary)

    @classmethod
    def build_optimizer(cls, cfg, model):
        return build_custom_optimizer(cfg, model)

    def test(self, cfg, model):
        """Trainer.test of the collection's test set, and at the last evaluation of every cfg.DATASETS.TEST dataset in its
        own vocabulary (score_each_vocabulary)."""
        if self.iter + 1 < self.max_iter:
            return Trainer.test(with_test_dataset(cfg, cfg.DATASETS.TEST[0]), model)
        return score_each_vocabulary(cfg, model, lambda dataset_name: Trainer.test(with_test_dataset(cfg, dataset_name), model))

    def build_train_loader(self, cfg):
        mapper = DatasetMapper(is_train=True, augmentations=detection_utils.build_augmentation(cfg, is_train=True), image_format="RGB")
        if not self.train_dataset.has_shots:
            return build_detection_train_loader(
                self.train_dataset.records, mapper=mapper, total_batch_size=cfg.SOLVER.IMS_PER_BATCH, num_workers=cfg.DATALOADER.NUM_WORKERS,
            )
        # itertools.cycle would replay the first epoch's batches, so some shots of a small set would never be drawn
        return chain.from_iterable(repeat(balanced_loader(self.train_dataset, cfg.SOLVER.IMS_PER_BATCH, mapper)))

    def build_hooks(self):
        """Trainer's hooks, keeping only the latest periodic checkpoint, which a crashed run resumes from (--resume), plus,
        before training, the loaded weights' test scores, the predictions on IMAGE_LOG_SAMPLES training views (fixed
        seed) logged to TensorBoard at every evaluation, and MODEL.GPU_IDLE_RATIO's idling of every step when set."""
        hooks = super().build_hooks()
        for hook in hooks:
            if isinstance(hook, detectron2_hooks.PeriodicCheckpointer):
                hook.max_to_keep = 1  # each is a 1 GB copy of the model
        hooks.insert(-1, InitialEvalHook())
        if self.cfg.MODEL.GPU_IDLE_RATIO:
            hooks.insert(-1, GpuIdleHook(self.cfg.MODEL.GPU_IDLE_RATIO))
        records = self.train_dataset.records
        views = [records[index] for index in np.random.default_rng(0).choice(len(records), size=IMAGE_LOG_SAMPLES, replace=False)]
        hooks.insert(-1, PeriodicImageWriter(self.cfg, self.model, {"train_views": views}))
        return hooks


def with_test_dataset(cfg, dataset_name: str):
    """A copy of cfg scoring dataset_name only."""
    dataset_cfg = cfg.clone()
    dataset_cfg.defrost()
    dataset_cfg.DATASETS.TEST = (dataset_name,)
    return dataset_cfg


def score_each_vocabulary(cfg, model, score: Callable[[str], dict]) -> dict:
    """score(dataset name) of each cfg.DATASETS.TEST dataset, model's classifier reset to the dataset's classes meanwhile
    and back to the first's (the training classes) after: the first's results, with every other's under its name."""
    results = {}
    for dataset_name in cfg.DATASETS.TEST:
        reset_vocabulary(model, dataset_vocabulary(dataset_name))
        results[dataset_name] = score(dataset_name)
    first, *others = cfg.DATASETS.TEST
    reset_vocabulary(model, dataset_vocabulary(first))
    return {**results[first], **{dataset_name: results[dataset_name] for dataset_name in others}}


def object_appearances(records: list) -> list:
    """(object key, class id) of every annotation of records: an object view's object_key, or a full frame's
    <scene>/<object_id>."""
    return [
        (record.get("object_key") or f"{frame_scene(record['file_name'])}/{annotation['object_id']}", annotation["category_id"])
        for record in records for annotation in record["annotations"]
    ]


def write_class_table(class_aps: dict, classes: list, train_records: list, test_records: list, out_path: Path) -> Path:
    """CSV of each class's training objects and views (annotations), test instances (ignore regions left out), and AP50 at the first, best and last
    evaluation."""
    appearances = object_appearances(train_records)
    train_objects = Counter(dict(appearances).values())
    train_views = Counter(class_id for _, class_id in appearances)
    test_instances = Counter(annotation["category_id"] for record in test_records for annotation in record["annotations"] if not annotation.get("iscrowd"))
    columns = ["class", "train_objects", "train_views", "test_instances", "ap50_initial", "ap50_best", "ap50_final", "ap50_change"]
    with open(out_path, "w", newline="") as table:
        writer = csv.DictWriter(table, columns)
        writer.writeheader()
        for class_id in sorted(range(len(classes)), key=lambda class_id: -test_instances[class_id]):
            aps = class_aps.get(classes[class_id])
            ap_columns = {} if aps is None else {"ap50_initial": aps[0], "ap50_best": aps.max(), "ap50_final": aps[-1], "ap50_change": aps[-1] - aps[0]}
            writer.writerow({
                "class": classes[class_id], "train_objects": train_objects[class_id], "train_views": train_views[class_id],
                "test_instances": test_instances[class_id], **{column: round(value, 2) for column, value in ap_columns.items()},
            })
    return out_path


def write_run_analysis(cfg, trainer: ObjectViewsTrainer) -> None:
    """class_ap.png, class_table.csv and box_areas.png of a finished run, in cfg.OUTPUT_DIR."""
    out_dir = Path(cfg.OUTPUT_DIR)
    train_records, test_records = trainer.train_dataset.records, DatasetCatalog.get(cfg.DATASETS.TEST[0])
    iterations, class_aps = class_ap_history(out_dir / "metrics.json")
    print(f"Wrote per-class AP to {plot_class_ap(iterations, class_aps, out_dir / 'class_ap.png')}")
    class_table = write_class_table(class_aps, list(trainer.vocabulary.classes), train_records, test_records, out_dir / "class_table.csv")
    print(f"Wrote per-class table to {class_table}")
    split_areas = {
        split: np.array([annotation["bbox"][2] * annotation["bbox"][3] for record in records for annotation in record["annotations"] if not annotation.get("iscrowd")])
        for split, records in {"train": train_records, "test": test_records}.items()
    }
    print(f"Wrote box sizes to {plot_box_areas(split_areas, out_dir / 'box_areas.png')}")


def setup(args, run_name: str):
    """(cfg logged to logs/<run_name>, every built split registered (register_datasets) and its DATASETS.TEST loaded, its
    classes its first test split's, a K-shot draw's frames, every box labelled, appended to it, and its schedule
    DATASETS.BASE_SCHEDULE and BASE_EVAL_PERIOD times K when set; that split's Vocabulary, the training classes)."""
    register_datasets()
    cfg = detic_cfg(args.config_file, args.opts)
    if cfg.DATASETS.SHOTS:
        cfg.DATASETS.TEST = (*cfg.DATASETS.TEST, register_drawn_train_split(cfg.DATASETS.TRAIN[0], shot_draw(cfg)))
        cfg.SOLVER.MAX_ITER = cfg.DATASETS.BASE_SCHEDULE * cfg.DATASETS.SHOTS or cfg.SOLVER.MAX_ITER
        cfg.TEST.EVAL_PERIOD = cfg.DATASETS.BASE_EVAL_PERIOD * cfg.DATASETS.SHOTS or cfg.TEST.EVAL_PERIOD
    for dataset_name in cfg.DATASETS.TEST:
        load_dataset(dataset_name)
    vocabulary = dataset_vocabulary(cfg.DATASETS.TEST[0])
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(vocabulary.classes)
    cfg.OUTPUT_DIR = str(Path(args.config_file).resolve().parent.parent / "logs" / run_name)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg, vocabulary


def shot_draw(cfg) -> ShotDraw:
    return ShotDraw(cfg.DATASETS.SHOTS, cfg.DATASETS.VIEWS, cfg.DATASETS.SHOT_SEED)


def train_set(cfg, vocabulary) -> ObjectViewsDataset:
    """The records of cfg's one DATASETS.TRAIN split, object views or fully annotated frames, its ShotDraw's, its classes vocabulary's."""
    (dataset_name,) = cfg.DATASETS.TRAIN
    dataset = ObjectViewsDataset(DatasetCatalog.get(dataset_name)).drawn(shot_draw(cfg))
    if tuple(MetadataCatalog.get(dataset_name).thing_classes) != vocabulary.classes:
        raise ValueError(f"{dataset_name}'s classes differ from the test set's, in content or order: train labels would index the wrong class")
    return dataset


def main(args):
    cfg, vocabulary = setup(args, args.run_name or Path(args.config_file).stem)

    trainer = ObjectViewsTrainer(cfg, vocabulary, train_set(cfg, vocabulary))
    embeddings, classes = vocabulary.clip_embeddings().T.numpy(), list(vocabulary.classes)
    print(f"Wrote vocabulary t-SNE to {plot_embedding_tsne(embeddings, classes, Path(cfg.OUTPUT_DIR) / 'vocabulary_tsne.png')}")
    print(f"Wrote vocabulary similarity to {plot_similarity_triangle(embeddings, classes, Path(cfg.OUTPUT_DIR) / 'vocabulary_similarity.png')}")
    trainer.resume_or_load(resume=args.resume)
    trainer.train()

    metrics_json = Path(cfg.OUTPUT_DIR) / "metrics.json"
    best = max((record for record in load_metrics(metrics_json) if "AP/AP" in record), key=lambda record: record["AP/AP"])
    best_evaluation = {key: best[key] for key in ("iteration", "AP/AP", "AP/AP50", "AP/AP75", "AP/APs", "AP/APm", "AP/APl")}
    checkpoint = str(Path(cfg.OUTPUT_DIR) / "model_final.pth")
    report_results(cfg, list(cfg.DATASETS.TEST[:1]), trainer._last_eval_results, checkpoint, best_evaluation)
    print(f"Wrote training/eval curves to {plot_metrics(metrics_json, Path(cfg.OUTPUT_DIR) / 'metrics.png')}")
    write_run_analysis(cfg, trainer)

    print(f"Run '{Path(cfg.OUTPUT_DIR).name}' logged to {cfg.OUTPUT_DIR}")


def train_argument_parser():
    """detectron2's default_argument_parser plus the log folder name of a run."""
    parser = default_argument_parser()
    parser.add_argument("--run-name", help="Log folder name under logs/, defaulting to --config-file's stem; a <group>/ prefix (e.g. tfa/) files it under logs/<group>/.")
    return parser


if __name__ == "__main__":
    parser = train_argument_parser()
    args = parser.parse_args()
    if not args.config_file:
        parser.error("--config-file is required")
    main(args)
