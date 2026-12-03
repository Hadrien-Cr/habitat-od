"""The source model's scores, the baseline of habitat_embodied_sl/main.py's fine-tuning: CustomFT_Detic as main.py builds
it, before any training step, scored once on every DATASETS.TEST split of --config-file, each in its own vocabulary, the
first giving the classes; the same scores as main.py's iteration 0 on that config. Logged to
logs/<--run-name, or the config-file stem and _source>.

Usage:
  PYTHONPATH=. python habitat_embodied_sl/score_source.py --config-file habitat_embodied_sl/config/r50_procthor_30c_embodied_sl.yaml \
      --run-name r50_procthor_30c_source
"""
from pathlib import Path

from common.utils.detectron_trainer import Trainer, report_results
from common.vision.detic import build_vocabulary_model
from habitat_embodied_sl.main import score_each_vocabulary, setup, train_argument_parser, with_test_dataset


def main(args):
    cfg, vocabulary = setup(args, args.run_name or f"{Path(args.config_file).stem}_source")
    model = build_vocabulary_model(cfg, vocabulary)
    results = score_each_vocabulary(cfg, model, lambda dataset_name: Trainer.test(with_test_dataset(cfg, dataset_name), model))
    report_results(cfg, list(cfg.DATASETS.TEST[:1]), results, cfg.MODEL.WEIGHTS)
    print(f"Run '{Path(cfg.OUTPUT_DIR).name}' logged to {cfg.OUTPUT_DIR}")


if __name__ == "__main__":
    parser = train_argument_parser()
    args = parser.parse_args()
    if not args.config_file:
        parser.error("--config-file is required")
    main(args)
