# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.
`habitat-od` generates COCO-format object-detection datasets from HSSD-HAB scenes inside the Habitat simulator, and fine-tunes a detectron2 Mask R-CNN on them. Ground-truth boxes/masks come from the simulator's semantic sensor (object IDs baked into `semantic_id`), not from a hand-labeled dataset.

## Code style (strict — applies to every change)

Do not edit the logic of `fmm_planner.py` or `discrete_planner.py`. Remove `if TYPE_CHECKING:` blocks — always import unconditionally.

**Reuse before writing.**
- Before adding a function, search the repo (`common/`, `habitat_embodied_sl/`, `tests/`) for an existing one that does the same or nearly the same thing. Call it, or generalize it with a parameter, instead of writing a new one.
- Never add a near-duplicate of an existing function (a second variant beside it, or a split of it into variants that each repeat part of its body, e.g. a `save_combined_mosaic` next to `save_mosaics`). Edit the existing function, or how its callers call it, instead.
- Never duplicate logic across files; move shared lines into the most specific common module (e.g. `common/utils/`, `common/env_utils/`). Utils belong in `common/`, rarely in `tests/`.
- Prefer what detectron2, habitat-sim, numpy and torch already provide over hand-written versions.

**Short, single-purpose functions.**
- Each function does one thing. Aim for ≤ 20 lines, 40 as a hard limit. Split anything longer into well-named helpers.
- Keep nesting to 2 levels at most; use early returns, guard clauses and comprehensions instead of deep `if`/`for` blocks.
- Keep signatures to ≤ 4–5 parameters; group related ones into a config/dataclass instead.
- Avoid boolean flag parameters that switch between two behaviors — write two functions instead.
- Don't write a function whose body is 1–2 lines with a single caller — inline it at that call site. This applies even if the same one-liner body recurs at several single-caller sites; each one still gets inlined, not consolidated into a shared one-line helper.

**Readable without comments.**
- Use descriptive names so the code explains itself; no single-letter names outside short comprehensions or math.
- New code MUST NOT add comments, except a genuinely non-obvious WHY (hidden constraint, workaround, subtle invariant) in one short line.
- Docstrings are optional; when used, one line, no `Args:`/`Returns:` blocks.
- Don't restate the code in prose, and don't leave commented-out code, TODOs or print/debug leftovers.

**No dead code.** Remove unused parameters, flags, imports, variables and functions right away, including ones your change makes obsolete — update every call site. Don't add speculative options, fallbacks or abstractions for cases that don't exist yet.

**Match the surrounding code.** Follow the existing naming, structure and idioms of the file you edit. Keep diffs minimal and focused on the task.

**Keep `habitat_embodied_sl/README.md` up to date.** It is the algorithm outline of `habitat_embodied_sl/collect_train.py`'s mapping pipeline: its processing and filtering steps, their thresholds, outputs and files. Any change to a step it describes must update the README in the same change. That covers `habitat_embodied_sl/`, `common/vision/detector.py`, `common/utils/concept_graph.py`, `projection_utils.py`, `image_memory.py`, `similarity_utils.py`, `retrieval.py`, `eval_utils.py` and `common/hybrid_exploration/`. Add, remove or reorder steps to match the code, change any threshold or default that moved, and drop anything the code no longer does.


## Environment setup

Heavy, order-dependent native build (habitat-sim, detectron2, Detic, CenterNet2) — see `INSTALL.MD` for the full sequence. When debugging environment issues rather than re-deriving them, know that:

- Conda env `habitat_od` from `environment.yml` (Python 3.9, PyTorch 1.13.1, CUDA 11.7, `habitat-sim=0.3.2`). habitat-lab and habitat-sim are both pinned to `v0.3.2`: upstream habitat-sim removed the `datatool` C++ utility (`create_gibson_semantic_mesh`) in the tag right after, which `scripts/gen_gibson_semantics.sh` needs to bake 3DSceneGraph annotations onto raw Gibson meshes.
- Required env vars at runtime: `BASE_DIR` (repo root), `PYTHONPATH=.`, `HABITAT_DATA` (Habitat data root containing `scene_datasets/hssd-hab` and `datasets/objectnav/hssd-hab`), `PYTHONNOUSERSITE=1`.
- `third_party/habitat-lab` and `third_party/habitat-sim` (both pinned `v0.3.2`; habitat-sim's submodules included -- source of `scripts/gen_gibson_semantics.sh`'s `datatool` build and `tools/npz2ids.py`/`npz2scn.py`), and `third_party/detectron2` are vendored git clones, not pip packages — imported/built directly by path. `third_party/Detic` (put on `sys.path` by `common/vision/detic.py`) backs `common/vision/detector.py`'s Detic inference, `evaluate.py`'s Detic evaluation, and `common/env_utils/vocab_constants.py::generate_mappings`'s CLIP text encoder.
- `default_structured_configs.py` at repo root must be copied over habitat-lab's own copy (`third_party/habitat-lab/habitat-lab/habitat/config/default_structured_configs.py`) to add habitat-od's Hydra structured configs (e.g. `ObjectDetectorGTSensorConfig`). If sensor/action config fields seem to be missing, check whether this copy is stale.
- `third_party/`, `data/`, `datasets/`, `raw/` (the raw collection records), `outputs/`, `datadump/` are gitignored — local/generated, not tracked source.
- `tests/` has a small pytest suite (sensor-filter/visibility/occlusion checks against the simulator); no linter or CI beyond that.

## Running things

Dataset collection (needs the simulator: `habitat_embodied_sl/collect_train.py`, one call per train scene, and `collect_test.py`, one call per evaluation scene, each recording raw under its collection config, every class kept) and building (`build_dataset.py`, one call per train scene listing its variants, one dataset per variant, and `build_eval.py`, one call per evaluation scene into its val or test split, each restricted to its config's `vocab_name` class set, e.g. `PROCTHOR_30C`; `scripts/procthor_datasets.sh` runs them all for the procthor_30c and procthor_100c datasets, `habitat_embodied_sl/run.sh` trains on them) and training (plain detectron2, no simulator) are separate steps, all launched from the repo root with `PYTHONPATH=.`, on the GPU the caller's `CUDA_VISIBLE_DEVICES` names (no script takes a GPU argument):

```bash
# HABITAT_DATA already exported, see INSTALL.MD
export BASE_DIR=$(pwd)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python habitat_embodied_sl/collect_train.py <train scene> habitat_embodied_sl/config/procthor_train20sc_collection.yaml
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python habitat_embodied_sl/build_dataset.py <train scene> habitat_embodied_sl/config/procthor_30c_build.yaml variant=[V1_pseudo,V2_drop_add,V3_cls_box_drop_add,V4_full]
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python habitat_embodied_sl/collect_test.py <eval scene> habitat_embodied_sl/config/procthor_val40sc_collection.yaml
PYTHONPATH=. python habitat_embodied_sl/build_eval.py <eval scene> raw/procthor_val40sc PROCTHOR_30C test  # or val
PYTHONPATH=. python pretrain.py --config-file coco_testbench/config/faster_rcnn_R_50_FPN_1x.yaml --num-gpus 2
```

Standalone Detic evaluation against a COCO test split written by `habitat_embodied_sl/build_eval.py` (Detic's own `train_net.py` `do_test`, zero-shot classifier reset to the split's categories):

```bash
PYTHONPATH=. python evaluate.py --test-dir datasets/smoke_sl/test \
    --config-file third_party/Detic/configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml \
    MODEL.WEIGHTS models/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth
```

Zero-shot Grounding DINO (`common/vision/grounding_dino.py`, Hugging Face `IDEA-Research/grounding-dino-base` by default, `--model` for another checkpoint) on the same splits, each prompted with its split's categories, scored by training's evaluator into `habitat_embodied_sl/logs/<model name>/`. Any saved COCO detections json (another detector's, e.g. one run in a torch 2 env, or an old run's) is scored the same way by `evaluate_predictions.py`:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python evaluate_grounding_dino.py --test-dirs datasets/procthor_30c_eval/test datasets/procthor_100c_eval/test
PYTHONPATH=. python evaluate_predictions.py --test-dir datasets/procthor_30c_eval/test --predictions <run>/eval/procthor_30c_eval_test/coco_instances_results.json --iteration 1000
```

Every evaluation (`common/utils/detectron_trainer.py::DetectionTasksEvaluator`, a thin `COCOEvaluator`) writes `coco_instances_results.json`, then scores it from the json alone (`eval_utils.score_predictions`: tasks `AP`, `class_AP`, `tide`, `AP_OCPP`, `class_AP_OCPP`, `tide_OCPP`) and saves its confusion matrix, TIDE plots, per-class failure-case mosaics (`failure_cases_iter<N>/<class>.jpg`: the class's top-scored false positives over its missed ground truth, each typed by its TIDE error, whole frames) and reports (`<class>_report.png`: every failure of the class counted by TIDE type, with its share, at the mosaics' 0.3 score threshold) and inference-sample mosaic next to it (tiles also to TensorBoard during training).

`pretrain.py` registers `coco_testbench`'s local COCO copy under fixed `coco_testbench_{train2017,val2017}` names and trains against it, to reproduce detectron2's own model-zoo baselines. `--config-file` selects the architecture/checkpoint (a small overlay on `Base-RCNN-FPN.yaml`); `OUTPUT_DIR` is derived from `--config-file`'s own stem, under `<config-file's-parent-dir>/logs/<stem>/`. `habitat_embodied_sl/main.py` instead fine-tunes `habitat_embodied_sl/meta_arch.py`'s `CustomFT_Detic` on the registered splits its config names in `DATASETS.TRAIN`/`DATASETS.TEST`.

## Architecture

**Vocabularies** (`HSSD_400C`, `HSSD_80C`, `NYU40`, `MPCAT40`, `COCO80`, `SCANNET200`, `ProcTHOR-native`) are built in `common/env_utils/vocab_constants.py` and registered into detectron2's `MetadataCatalog` on import. `HSSD_400C` is HSSD-HAB's condensed per-object category (`hssd_obj_semantics_condensed.csv`), `HSSD_80C` its own coarse `main_category` (`metadata/fpmodels-with-decomposed.csv`, `semantics/objects.csv` plus a row per decomposed object's `_part_N`, `object_annotations.py::_hssd_target_class`; whole objects without one fall back to their `HSSD_400C` class's mapping, parts without one and categories outside `HSSD_80C` are `unknown`). An `HSSD_400C` `unknown` stays `unknown` in every vocabulary but `HSSD_80C`, which takes its `main_category` when it has one. `PROCTHOR_30C` and `HSSD_30C` are the 30 `PROCTHOR_100C`/`HSSD_80C` classes at least 20 cm long and 10 cm thick most placed in a dataset's scenes (`common/env_utils/filter.py`, sized by `procthor_100c_sizes.csv`/`hssd_80c_sizes.csv`, `object_annotations.py::procthor_hab_sizes`/`hssd_hab_sizes`); `HSSD_80C` has no `animal`, which no HSSD-HAB scene places. Target vocabularies, `HSSD_80C` included, are nearest-neighbor mapped from `HSSD_400C` WordNet-synset labels via CLIP similarity, cached in `common/env_utils/hssd_400c_cross_vocab_mapping.csv`. `MPCAT40`/`COCO80` do double duty as MP3D's and Gibson-Semantic's own *native* vocabularies (see below), not just HSSD-HAB mapping targets.

**Data generation** (`common/env_utils`): `common/env_utils/env_base.py` registers a custom `ExplorationTask`/`ExplorationEnv`, and also holds `configure_scene`/`build_env`/`build_agent` — shared helpers to point a habitat config at a scene, wire up `ObjectDetectorGTSensor` from `object_params`, and build an `ExplorationEnv` + one of `RandomAgent`/`FrontierAgent`/`HybridFrontierAgent` from it. `common/env_utils/object_annotations.py::setup_semantic_labels(sim, env_name, vocab_name)` builds the `ObjectAnnotation` (classes + per-object `class_id`/dimensions + decode) for whichever of the 4 supported `env_name`s (`HSSD-HAB`, `MP3D`, `Gibson-Semantic`, `ProcTHOR-hab`) is loaded — HSSD-HAB/ProcTHOR-hab bake `node.semantic_id = object_id * 1000 + class_id` onto each placed rigid/articulated object's scene nodes (`_load_hssd_vocab` reads HSSD-HAB's own object-handle → target-vocab CSV mapping; ProcTHOR-hab maps its native per-category id through `object_semantic_id_mapping.json` onto `CLASS_LABELS_PROCTHOR_100C` (`vocab_constants.py`: `PROCTHOR_NATIVE_TO_CLASS` spaces each native CamelCase name into lowercase words, `GarbageCan` → `garbage can`, state/size variants like `AppleSliced` folded into their base class; restricted to the ~95 categories ProcTHOR's own procedural generator actually places, excluding ones only placed by iTHOR/RoboTHOR/ArchitecTHOR's hand-authored scenes, and `Doorframe` (a doorway's frame without its door), whose objects get `semantic_id` 0 like walls) as `class_id`, restoring per-instance separation it doesn't have out of the box); MP3D/Gibson-Semantic have no writable per-object scene node, so their already-unique native `semantic_id` (from `sim.semantic_scene.objects`) is read as-is instead. Vocab resolution (HSSD-HAB's CSV read, ProcTHOR-hab's `object_semantic_id_mapping.json` parse) is cached per `(env_name, vocab_name)` since `setup_semantic_labels` reruns on every scene change. `common/env_utils/object_detector_sensors.py` registers `ObjectDetectorGTSensor` (`uuid = "bbsgt"`) as a thin wrapper around this: it calls `setup_semantic_labels` whenever the scene changes, then `decompose_frame` reads the simulator's rendered semantic buffer, decodes each pixel value via `ObjectAnnotation.semantic_id_to_classid_obj_id`, filters by area/occlusion/`filter_classes` (an allow-list of kept classes; `None`/empty keeps everything), and returns a detectron2 `Instances` — the ground truth used everywhere downstream, including `habitat_embodied_sl/collect_train.py`'s own mapping pipeline (see `habitat_embodied_sl/README.md`). `common/env_utils/dataset_registry.py::register_datasets` registers every built split under `datasets/` (`<dataset>/<split>/<split>.json`, images in `<dataset>/images/`) into detectron2's catalogs, lazily, as `<dataset>_<split>` (e.g. `procthor_16sc_V2_drop_add_object_ds`, `procthor_30c_eval_test`, `nyu_common_frequent_test`): COCO frames, or object views (an `object_ds` split), whose records, like a K-shot dataset's `train` frames, say which object each is a view of (`shot`); `load_dataset` loads one, setting its classes, for `habitat_embodied_sl/main.py`/`evaluate.py`.

**Training** (`pretrain.py`): a thin wrapper around detectron2's own `train_net.py` shape (`setup`/`Trainer`/`main`) — plain `DefaultTrainer` + `COCOEvaluator`, no custom model, so whichever architecture `--config-file` names runs unmodified. `habitat_embodied_sl/main.py` instead sets `MODEL.ROI_HEADS.NUM_CLASSES` at runtime from the run's test-set categories, and fine-tunes `CustomFT_Detic` (`habitat_embodied_sl/meta_arch.py`) on an `ObjectViewsDataset` train variant. Both share dataset registration, the evaluator-wired `Trainer`, periodic TensorBoard image logging, and final-checkpoint reporting via `common/utils/detectron_trainer.py`.
