# habitat-od

Generates COCO-format object-detection datasets from simulated indoor scenes (HSSD-HAB, ProcTHOR-hab, MP3D,
Gibson-Semantic) in Habitat, fine-tunes detectors on them, and evaluates Detic-driven object search on IMPRINT's
HSSD-rare ObjectNav episodes. Ground truth comes from the simulator's semantic sensor. See `INSTALL.MD` for setup.

The goal is weakly supervised learning from autonomous data collection over a medium number of scenes, aimed at
indoor classes that are hard to detect or classify, measured by detection AP after fine-tuning (object search is an
optional downstream test). See `ROADMAP.md` for the plan and its status, and `habitat_embodied_sl/experiment_readme.md`
for the results.

# Modules

| Module | What it does | Docs |
|---|---|---|
| `habitat_embodied_sl/` | explores train scenes, maps class-agnostic detections into 3D objects, builds the weakly supervised train variants and the evaluation splits, and fine-tunes Detic on them (`main.py`), against the source model (`score_source.py`); also collects and builds balanced K-shot sets of simulator views and web images (`collect_shots.py`, `scrape_shots.py`, `build_shots.py`), for TFA-style fine-tuning through the same `main.py` | `habitat_embodied_sl/README.md`, `habitat_embodied_sl/kshot_pipeline.md` |
| `habitat_od_search/` | Detic-driven object search on HSSD-rare, with text or image queries | `habitat_od_search/README.md` |
| `common/` | simulator environments and sensors, vocabularies, dataset registration, mapping, agents, detectors and the shared detectron2 trainer and evaluator | `CLAUDE.md` (Architecture) |
| repo root | `pretrain.py`, `evaluate.py`, `evaluate_grounding_dino.py`, `evaluate_predictions.py` | below |

# Quickstart

Every script runs from the repo root on the GPU `CUDA_VISIBLE_DEVICES` names:

```bash
export BASE_DIR=$(pwd) PYTHONPATH=. PYTHONNOUSERSITE=1  # HABITAT_DATA already exported, see INSTALL.MD
GPUS="1 2 3" bash scripts/procthor_datasets.sh 20  # collect and build the procthor_30c and procthor_100c datasets
GPUS="1 2 3" bash habitat_embodied_sl/run.sh        # train the baselines and every variant on them
python habitat_od_search/main.py --config habitat_od_search/config/hssd_rare_eval.yaml  # object search
```

The step-by-step commands are in each module's README, under Running.

# Root scripts

Each evaluation goes through `common/utils/detectron_trainer.py`'s `DetectionTasksEvaluator`. It writes
`coco_instances_results.json` and scores it (tasks `AP`, `class_AP`, `tide`, `AP_OCPP`, `class_AP_OCPP`,
`tide_OCPP`). Next to the json it saves the confusion matrix, the TIDE plots, per-class failure-case mosaics
and reports (`failure_cases_iter<N>/<class>.jpg`, `<class>_report.png`) and an inference-sample mosaic (`inference_samples_iter<N>.jpg`). During
training, these tiles also go to TensorBoard.

- **`pretrain.py`:** detectron2's `train_net.py` with a plain `DefaultTrainer`. It trains whichever COCO architecture
  `--config-file` names on `coco_testbench`'s local COCO copy, to reproduce detectron2's model-zoo baselines. Logs go to
  `<config-file's parent's parent>/logs/<config stem>/`. Supports multiple GPUs via `--num-gpus`.
- **`evaluate.py`:** evaluates a Detic config and checkpoint on a COCO split written by
  `habitat_embodied_sl/build_eval.py`, using Detic's own `do_test`. Detic's zero-shot classifier is reset to the split's
  categories.
- **`evaluate_grounding_dino.py`:** zero-shot Grounding DINO (`IDEA-Research/grounding-dino-base` by default, or
  another checkpoint via `--model`). Each split is prompted with its own categories. Results go to
  `habitat_embodied_sl/logs/<model name>/`.
- **`evaluate_predictions.py`:** scores any saved COCO detections json the same way, for example from another
  detector, or from a run in a torch 2 environment.

```bash
python pretrain.py --config-file coco_testbench/config/faster_rcnn_R_50_FPN_1x.yaml --num-gpus 2
python evaluate.py --test-dir datasets/procthor_30c_eval/test \
    --config-file third_party/Detic/configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml \
    MODEL.WEIGHTS models/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth
CUDA_VISIBLE_DEVICES=1 python evaluate_grounding_dino.py --test-dirs datasets/procthor_30c_eval/test datasets/procthor_100c_eval/test
python evaluate_predictions.py --test-dir datasets/procthor_30c_eval/test \
    --predictions <run>/eval/procthor_30c_eval_test/coco_instances_results.json --iteration 1000
```
