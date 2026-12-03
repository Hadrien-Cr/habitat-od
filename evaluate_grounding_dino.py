"""Evaluates Grounding DINO (common/vision/grounding_dino.py) zero-shot on COCO splits written by
habitat_embodied_sl/build_eval.py, each prompted with its split's categories, with detectron2's inference_on_dataset and
training's evaluator (build_evaluator). Into habitat_embodied_sl/logs/<--run-name, or the model's name>/: log.txt,
results.json and, per split, eval/<split name>/ (coco_instances_results.json, confusion matrix, TIDE plots, inference samples).

Usage:
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python evaluate_grounding_dino.py --test-dirs datasets/procthor_30c_eval/test datasets/procthor_100c_eval/test
"""
import argparse
from pathlib import Path

from detectron2.config import CfgNode  # type: ignore
from detectron2.data import DatasetCatalog, DatasetMapper, MetadataCatalog, build_detection_test_loader  # type: ignore
from detectron2.evaluation import inference_on_dataset  # type: ignore
from detectron2.utils.logger import setup_logger  # type: ignore

from common.env_utils.dataset_registry import load_dataset, register_dataset
from common.utils.detectron_trainer import build_evaluator, report_results
from common.vision.grounding_dino import GROUNDING_DINO_MODEL, GroundingDino

LOGS_DIR = Path(__file__).resolve().parent / "habitat_embodied_sl" / "logs"


def evaluate_split(cfg: CfgNode, dataset_name: str, model_name: str) -> dict:
    """build_evaluator's scores of model_name on dataset_name, prompted with its classes."""
    model = GroundingDino(MetadataCatalog.get(dataset_name).thing_classes, model_name).to("cuda")
    mapper = DatasetMapper(is_train=False, augmentations=[], image_format="RGB")
    loader = build_detection_test_loader(DatasetCatalog.get(dataset_name), mapper=mapper, num_workers=4)
    return inference_on_dataset(model, loader, build_evaluator(cfg, dataset_name))


def main(args):
    cfg = CfgNode({"OUTPUT_DIR": str(LOGS_DIR / (args.run_name or Path(args.model).name))})
    setup_logger(cfg.OUTPUT_DIR)
    dataset_names = [load_dataset(register_dataset(Path(test_dir))) for test_dir in args.test_dirs]
    results = {dataset_name: evaluate_split(cfg, dataset_name, args.model) for dataset_name in dataset_names}
    report_results(cfg, dataset_names, results if len(dataset_names) > 1 else results[dataset_names[0]], args.model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dirs", nargs="+", default=["datasets/procthor_30c_eval/test"], help="COCO split folders: <split>.json, its images in ../images/.")
    parser.add_argument("--model", default=GROUNDING_DINO_MODEL, help="A Hugging Face Grounding DINO checkpoint.")
    parser.add_argument("--run-name", help="The log folder's name, the model's by default.")
    main(parser.parse_args())
