"""Scores a saved COCO detections json (any detector's coco_instances_results.json, its image and category ids those of
the split's json) on a split written by habitat_embodied_sl/build_eval.py, as training's evaluator does
(detectron_trainer.evaluate_predictions): its detection_report printed, its confusion matrix, TIDE plots, per-class
failure-case mosaics and inference-sample mosaic saved next to the json, named after --iteration.

Usage:
  PYTHONPATH=. python evaluate_predictions.py --test-dir datasets/procthor_30c_eval/test \
      --predictions habitat_embodied_sl/logs/<run>/eval/procthor_30c_eval_test/coco_instances_results.json --iteration 1000
"""
import argparse
from pathlib import Path

from detectron2.data import MetadataCatalog  # type: ignore
from detectron2.utils.logger import setup_logger  # type: ignore

from common.env_utils.dataset_registry import load_dataset, register_dataset
from common.utils.detectron_trainer import evaluate_predictions
from common.utils.eval_utils import detection_report


def main(args):
    setup_logger()  # detectron2's, so evaluate_predictions' stages are logged
    metadata = MetadataCatalog.get(load_dataset(register_dataset(Path(args.test_dir))))
    tasks, _ = evaluate_predictions(Path(args.predictions), metadata, args.iteration)
    print(detection_report(tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", required=True, help="The COCO split folder the detections are of: <split>.json, its images in ../images/.")
    parser.add_argument("--predictions", required=True, help="A COCO detections json of the split's images.")
    parser.add_argument("--iteration", type=int, default=0, help="The training iteration the detections are of, naming the saved plots.")
    main(parser.parse_args())
