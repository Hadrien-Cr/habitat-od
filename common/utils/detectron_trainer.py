"""Training/eval infra shared by pretrain.py (COCO training, e.g. BoxSup-C2_L_CLIP_SwinB_896b32_4x
from scratch) and habitat_embodied_sl/main.py (CustomFT_Detic fine-tuning on ObjectViewsDataset): dataset
registration, the evaluator-wired Trainer, periodic TensorBoard image logging, and
final-checkpoint reporting."""
import contextlib
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from detectron2.data import DatasetCatalog, MetadataCatalog  # type: ignore
from detectron2.data import detection_utils  # type: ignore
from detectron2.data.datasets import register_coco_instances  # type: ignore
from detectron2.engine import DefaultTrainer, HookBase  # type: ignore
from detectron2.evaluation import COCOEvaluator  # type: ignore
from detectron2.evaluation.testing import flatten_results_dict  # type: ignore
from detectron2.structures import Boxes, BoxMode, Instances  # type: ignore
from detectron2.utils.events import EventStorage, get_event_storage  # type: ignore
from PIL import Image
from torchvision.ops import nms

from common.env_utils.vocab_constants import make_colors
from common.utils.eval_utils import DISPLAY_SCORE_THRESH, FailureCase, class_failure_cases, detection_report, failure_report, save_detection_plots, score_predictions
from common.utils.plot_utils import MOSAIC_JPEG_QUALITY, boxes_on_frame, make_mosaic, plot_boxes_overlay, plot_error_bars, rows_mosaic

COCO_ROOT = Path(__file__).resolve().parents[2] / "coco_testbench" / "datasets" / "coco"
IMAGE_LOG_SAMPLES = 4
IMAGE_LOG_HEIGHT = 512
FAILURE_TILE_SIZE = 512
FAILURE_COLUMNS = 6
_REPORT_XLABEL = "count (share of FP or FN, or of detections or labels)"
DISPLAY_NMS_IOU = 0.5
PREDICTIONS_JSON = "coco_instances_results.json"


def displayed_predictions(predictions: Instances) -> Instances:
    """predictions scored over DISPLAY_SCORE_THRESH, one class per box: class-agnostic NMS at DISPLAY_NMS_IOU keeps the top-scored class."""
    predictions = predictions[predictions.scores > DISPLAY_SCORE_THRESH]
    return predictions[nms(predictions.pred_boxes.tensor, predictions.scores, DISPLAY_NMS_IOU)]


def sample_overlay(sample: dict, rgb: np.ndarray, predictions: Instances, metadata) -> Image.Image:
    """sample's rgb IMAGE_LOG_HEIGHT pixels high, its annotations' boxes and its displayed_predictions drawn on it (plot_boxes_overlay)."""
    ground_truth = detection_utils.annotations_to_instances(sample["annotations"], rgb.shape[:2], mask_format="bitmask")
    return plot_boxes_overlay(rgb, ground_truth, displayed_predictions(predictions), metadata, IMAGE_LOG_HEIGHT / rgb.shape[0])


def _predicted_instances(results: list, image_size: tuple, dataset_to_contiguous_id: dict) -> Instances:
    """One image's COCO json detections (dataset category ids) as detectron2 predictions."""
    predictions = Instances(image_size)
    boxes = torch.tensor([result["bbox"] for result in results], dtype=torch.float).reshape(-1, 4)
    predictions.pred_boxes = Boxes(BoxMode.convert(boxes, BoxMode.XYWH_ABS, BoxMode.XYXY_ABS))
    predictions.scores = torch.tensor([result["score"] for result in results], dtype=torch.float)
    predictions.pred_classes = torch.tensor([dataset_to_contiguous_id[result["category_id"]] for result in results], dtype=torch.long)
    return predictions


def _event_storage() -> Optional[EventStorage]:
    """The training's event storage, None outside training."""
    try:
        return get_event_storage()
    except AssertionError:
        return None


def inference_sample_tiles(predictions_json: Path, metadata) -> List[Tuple[str, np.ndarray]]:
    """(frame, sample_overlay) of IMAGE_LOG_SAMPLES of metadata's dataset frames, evenly spaced, each with its detections in
    predictions_json."""
    records = DatasetCatalog.get(metadata.name)
    samples = [records[index] for index in np.linspace(0, len(records) - 1, min(IMAGE_LOG_SAMPLES, len(records))).astype(int)]
    image_results = defaultdict(list)
    for result in json.loads(predictions_json.read_text()):
        image_results[result["image_id"]].append(result)
    tiles = []
    for sample in samples:
        rgb = detection_utils.read_image(sample["file_name"], format="RGB")
        predictions = _predicted_instances(image_results[sample["image_id"]], rgb.shape[:2], metadata.thing_dataset_id_to_contiguous_id)
        tiles.append((Path(sample["file_name"]).stem, np.array(sample_overlay(sample, rgb, predictions, metadata))))
    return tiles


def _failure_label(case: FailureCase, class_names: dict) -> str:
    """case's kind, then its detection's class and score and its ground truth's class, of those it has."""
    detection = [f"pred {class_names[case.detection['category_id']]} {case.detection['score']:.2f}"] if case.detection else []
    ground_truth = [f"gt {class_names[case.ground_truth['category_id']]}"] if case.ground_truth else []
    return "\n".join([case.kind, *detection, *ground_truth])


def _failure_tile(case: FailureCase, file_names: dict, class_names: dict) -> Tuple[str, np.ndarray]:
    """(_failure_label, boxes_on_frame of case's whole frame, its ground truth outlined green and its detection red)."""
    colored_boxes = [(annotation["bbox"], color) for annotation, color in ((case.ground_truth, (0, 255, 0)), (case.detection, (255, 0, 0))) if annotation]
    rgb = detection_utils.read_image(file_names[(case.detection or case.ground_truth)["image_id"]], format="RGB")
    return _failure_label(case, class_names), boxes_on_frame(rgb, colored_boxes, FAILURE_TILE_SIZE)


def save_failure_cases(predictions_json: Path, metadata, iteration: int) -> None:
    """Each class's class_failure_cases of predictions_json against metadata's dataset, its false positives in rows of
    FAILURE_COLUMNS over its false negatives, as failure_cases_iter<iteration>/<class>.jpg next to predictions_json, and
    its failure_report, every failure counted by its TIDE type, as <class>_report.png beside it."""
    file_names = {record["image_id"]: record["file_name"] for record in DatasetCatalog.get(metadata.name)}
    class_names = {dataset_id: metadata.thing_classes[index] for dataset_id, index in metadata.thing_dataset_id_to_contiguous_id.items()}
    out_dir = predictions_json.parent / f"failure_cases_iter{iteration:05d}"
    out_dir.mkdir(exist_ok=True)
    for class_id, failures in class_failure_cases(Path(metadata.json_file), predictions_json).items():
        cases, name = (failures.false_positives, failures.false_negatives), class_names[class_id].replace("/", "-")
        rows = [row[start:start + FAILURE_COLUMNS] for row in cases for start in range(0, len(row), FAILURE_COLUMNS)]
        mosaic = rows_mosaic([[_failure_tile(case, file_names, class_names) for case in row] for row in rows])
        mosaic.save(out_dir / f"{name}.jpg", quality=MOSAIC_JPEG_QUALITY)
        title = f"{class_names[class_id]}: {failures.counts['labels']} labels, {failures.counts['detections']} detections over {DISPLAY_SCORE_THRESH}"
        plot_error_bars(*failure_report(failures.counts), title, _REPORT_XLABEL, out_dir / f"{name}_report.png")


@contextlib.contextmanager
def gpu_idled(ratio: float):
    """Sleeps ratio times its block's duration once the GPU has finished it: the GPU busy 1 / (1 + ratio) of the time,
    which a marginal card (GPU 0 here) needs to survive long runs."""
    start = time.perf_counter()
    yield
    if ratio:
        torch.cuda.synchronize()
        time.sleep(ratio * (time.perf_counter() - start))


class GpuIdleHook(HookBase):
    """gpu_idled around every training step."""

    def __init__(self, ratio: float):
        self.ratio = ratio

    def before_step(self):
        self._idle = gpu_idled(self.ratio)
        self._idle.__enter__()

    def after_step(self):
        self._idle.__exit__(None, None, None)


_LOGGER = logging.getLogger("detectron2.evaluation.tasks")  # under detectron2's logger, so its run's log.txt has it


@contextlib.contextmanager
def _logged_stage(stage: str, dataset_name: str):
    """Logs stage's start and its duration once done, the evaluation stages after inference logging nothing else."""
    _LOGGER.info(f"{dataset_name}: {stage}...")
    start = time.perf_counter()
    yield
    _LOGGER.info(f"{dataset_name}: {stage} done in {time.perf_counter() - start:.0f} s")


def evaluate_predictions(predictions_json: Path, metadata, iteration: int) -> Tuple[dict, List[Tuple[str, np.ndarray]]]:
    """score_predictions of predictions_json against metadata's dataset, its save_detection_plots, save_failure_cases and
    the mosaic of its inference_sample_tiles saved next to it as of iteration, each stage logged; (its tasks, the tiles)."""
    with _logged_stage("scoring (AP, OCPP, TIDE)", metadata.name):
        tasks = score_predictions(Path(metadata.json_file), predictions_json)
    with _logged_stage("confusion matrix and TIDE plots", metadata.name):
        save_detection_plots(tasks, Path(metadata.json_file), predictions_json, iteration)
    with _logged_stage("failure-case mosaics", metadata.name):
        save_failure_cases(predictions_json, metadata, iteration)
    with _logged_stage("inference samples", metadata.name):
        tiles = inference_sample_tiles(predictions_json, metadata)
        make_mosaic(tiles).save(predictions_json.parent / f"inference_samples_iter{iteration:05d}.jpg", quality=MOSAIC_JPEG_QUALITY)
    return tasks, tiles


class DetectionTasksEvaluator(COCOEvaluator):
    """COCOEvaluator (output_dir required) whose results are evaluate_predictions' tasks of its PREDICTIONS_JSON, logged
    as detection_report; during training, the inference samples also go to TensorBoard as images/<dataset>/<frame>."""

    def evaluate(self):
        if not super().evaluate():
            return {}
        storage = _event_storage()
        tasks, tiles = evaluate_predictions(Path(self._output_dir) / PREDICTIONS_JSON, self._metadata, storage.iter if storage else 0)
        self._logger.info(detection_report(tasks))
        for frame, tile in tiles if storage else []:
            storage.put_image(f"images/{self._metadata.name}/{frame}", tile.transpose(2, 0, 1))
        return tasks


def build_evaluator(cfg, dataset_name):
    """output_dir is namespaced per dataset_name so scoring several datasets in one process
    doesn't have every COCOEvaluator overwrite the same coco_instances_results.json. bbox-only."""
    return DetectionTasksEvaluator(dataset_name, tasks=("bbox",), output_dir=str(Path(cfg.OUTPUT_DIR) / "eval" / dataset_name))


class PeriodicImageWriter(HookBase):
    """Before training and every cfg.TEST.EVAL_PERIOD iterations (same cadence as the EvalHook), logs each split's
    fixed samples' ground truth and the model's predictions on one frame to TensorBoard as images/<split>/<frame> via
    EventStorage.put_image, so detection quality can be watched visually alongside the scalar
    loss/AP curves."""

    def __init__(self, cfg, model, split_samples: dict):
        self.model = model
        self.period = cfg.TEST.EVAL_PERIOD
        self.metadata = MetadataCatalog.get(cfg.DATASETS.TEST[0])
        self.split_samples = split_samples
        self.input_format = cfg.INPUT.FORMAT

    def before_train(self):
        self._log_images()

    def after_step(self):
        if self.period == 0 or (self.trainer.iter + 1) % self.period != 0:
            return
        self._log_images()

    def _log_images(self):
        """Puts each split's samples' sample_overlay to the event storage as images/<split>/<frame>, the model in eval mode
        meanwhile."""
        storage = get_event_storage()
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            for split, sample in [(split, sample) for split, samples in self.split_samples.items() for sample in samples]:
                rgb, predictions = self._predict(sample)
                overlay = sample_overlay(sample, rgb, predictions, self.metadata)
                storage.put_image(f"images/{split}/{Path(sample['file_name']).stem}", np.array(overlay).transpose(2, 0, 1))
        self.model.train(was_training)

    def _predict(self, sample: dict) -> tuple:
        """(sample's rgb, the model's predictions on it)."""
        rgb = detection_utils.read_image(sample["file_name"], format="RGB")
        image = rgb if self.input_format == "RGB" else rgb[:, :, ::-1]
        inputs = {"image": torch.as_tensor(image.transpose(2, 0, 1).copy()), "height": rgb.shape[0], "width": rgb.shape[1]}
        return rgb, self.model([inputs])[0]["instances"].to("cpu")


class InitialEvalHook(HookBase):
    """Scores the loaded weights on cfg.DATASETS.TEST before the first step, logged at iteration 0 under the same
    keys as the EvalHook's later scores."""

    def before_train(self):
        if self.trainer.start_iter:
            return  # a resumed run was scored when it first started
        results = self.trainer.test(self.trainer.cfg, self.trainer.model)
        self.trainer.storage.put_scalars(**flatten_results_dict(results), smoothing_hint=False)


class Trainer(DefaultTrainer):
    """DefaultTrainer testing with build_evaluator, for pretrain.py/habitat_embodied_sl/main.py's own training-time
    EvalHook, whose evaluator also logs each test set's sample predictions to TensorBoard."""

    @classmethod
    def test(cls, cfg, model):
        """DefaultTrainer.test with each of cfg.DATASETS.TEST's build_evaluator."""
        return super().test(cfg, model, [build_evaluator(cfg, dataset_name) for dataset_name in cfg.DATASETS.TEST])


def register_coco(split: str) -> str:
    """Registers coco_testbench's local COCO copy under a name distinct
    from any real coco_2017_* names detectron2's own builtins might
    separately register. register_coco_instances only wires up a lazy
    DatasetCatalog loader -- thing_classes isn't populated onto
    MetadataCatalog until that loader actually runs once, so we force it
    here to then fill in thing_colors (never set by register_coco_instances,
    only needed if something visualizes predictions against this name)."""
    name = f"coco_testbench_{split}"
    register_coco_instances(
        name,
        {},
        str(COCO_ROOT / "annotations" / f"instances_{split}.json"),
        str(COCO_ROOT / split),
    )
    DatasetCatalog.get(name)
    meta = MetadataCatalog.get(name)
    meta.thing_colors = make_colors(len(meta.thing_classes), seed=0, ctype=0)
    return name


def report_results(cfg, dataset_names: list, results: dict, checkpoint: str, best_evaluation: Optional[dict] = None) -> None:
    """Writes cfg.OUTPUT_DIR/results.json summarizing every dataset_names' COCOEvaluator
    results (Trainer.test returns a flat dict for one dataset, {dataset_name: metrics} for
    several), and best_evaluation when given. Shared by pretrain.py/habitat_embodied_sl/main.py's post-train report."""
    per_dataset = results if len(dataset_names) > 1 else {dataset_names[0]: results}
    print(f"Results: {per_dataset}")

    out_dir = Path(cfg.OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"run_name": out_dir.name, "checkpoint": checkpoint, "results": per_dataset}
    if best_evaluation is not None:
        summary["best_evaluation"] = best_evaluation
    with open(out_dir / "results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Wrote {out_dir / 'results.json'}")
