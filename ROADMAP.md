# Roadmap

**Objective.** An agent that explores a medium number of indoor scenes (16 to 20 houses) on its own, collects its own
training data, and labels it with little or no human supervision. The main focus is fine-tuning: improving an
open-vocabulary detector (Detic) on the indoor classes it finds hard to detect or classify, from as few oracle labels
as possible. The main measure of success is detection AP on held-out houses, without forgetting on real images. Object
search, the downstream use, is an optional test (D).

**Questions.**
1. **Weak supervision:** how much of a fully annotated fine-tune do the agent's own pseudo-labels recover? This comes
   from 3D-fused concept-graph objects and their retrieved views. Which error costs most: missed objects, wrong
   classes, or missing negatives?
2. **Autonomous collection:** given a fixed oracle budget, which objects should the agent label? Is it worth
   exploring towards them, and are its own views worth more than teleported ones?
3. **Hard classes:** do the gains land on the classes that zero-shot Detic gets wrong? "Hard" here means the lower
   half of zero-shot `class_AP` on val, or HSSD-rare's `hard` tier for search. Do the gains last without forgetting
   the classes outside the trained vocabulary?
4. **Search (optional):** does a better detector, or a better query (text, simulator views), turn into higher search
   success and SPL?

**Evaluation.** Detection on the ProcTHOR and HSSD eval splits: AP, AP50, AP50_OCPP, per-class AP50 and TIDE dAP.
Forgetting on real images, each dataset in its own vocabulary and split into classes in and out of the trained
vocabulary: NYU, SUN RGB-D, LVIS and Objects365 (`*_common_frequent`). Each run is reported at its calibrated score
threshold. Optionally, search on HSSD-rare: success, SPL and failure category per rarity tier (`habitat_od_search`).
Results, questions and next runs are recorded in `habitat_embodied_sl/experiment_readme.md`, and how the K-shot sets
are made in `habitat_embodied_sl/kshot_pipeline.md`. Both share one naming of experiments, datasets and runs, which this
roadmap follows.

## Done

- **Search baseline:** HSSD-rare with vanilla Detic (ground-truth detections, `text_cat`, `text_full`), failure
  categories, planner and stop fixes, the confidence threshold wired to the agent, and simulator-view queries with a
  threshold tuned per query on episodes 200–299 (`compare_runs.py`). *Results still to be written down.*
- **Control design:** 16 ProcTHOR train and 16 test houses, 1,000 steps per scene, `k_retrieval` = 10, raw recording
  split from the offline build. V3's maps: 61.7% recall (43.1% small objects), 90.7% precision, 30.1 AP25, errors
  mostly missed objects.
- **Evaluation toolkit:** TIDE dAP, OCPP, confusion matrices, per-class failure mosaics and reports, scoring from a
  saved detections json (`evaluate_predictions.py`).
- **Zero-shot references (old splits):** Detic R50 27.6 AP / 33.6 AP50 on ProcTHOR test, 28.2 AP50 on NYU-47; Grounding
  DINO base on every static set.
- **V, the supervision ladder** (test AP50): source 33.6, `V1` pseudo 34.7, `V2` 37.5, `V3` 46.5 (labels fixed, the
  largest step), `V4` 50.0, `V4_bgneg` 57.0. Wrong classes are the pseudo-labels' main loss.
- **S, static real datasets (first pass):** every fine-tune forgets, 1.4 to 4.7 AP50 below source, mostly on the
  trained classes.
- **Dropped 2026-12-02:** NORM (−0.2 AP) and Mean-Teacher (+1.1 AP, below source under OCPP) baselines.
- **HSSD eval splits:** `hssd_30c_eval`, `hssd_80c_eval` from `raw/hssd_val43sc` (`build_eval.py`).
- **K-shot pipeline** (2026-12-01/02, details in `kshot_pipeline.md`):
  - collection (`collect_shots.py`): `procthor_20shot` 1,725 of 1,880 shots, `hssd_20shot` 1,209 of 1,442, up to 4
    views each by greedy surface coverage, every view a whole-frame ground-truth record; failed shots of classes under
    20 retried (`retry_shots.py`); `tests/test_collect_shot.py` after any collection change;
  - build (`build_shots.py`): `object_ds` (the shot's region) and `train` (every instance) of the same frames, each
    with its shot and federated fields;
  - loading (`object_views_dataset.py`): K, N and the draw picked at load time, object-wise sampling, a fresh draw
    each epoch;
  - training (`meta_arch.py`): `ffsod` (freezing by parameter name, box regression on) and `fed`
    (`FederatedDeticCascadeROIHeads`); `bgneg` is Detic's own `DeticCascadeROIHeads`.
- **Proposal fix (2026-12-03):** `CustomFT_Detic`'s teacher generator follows the model's mode, so training uses
  CenterNet2's training top-k (2,000 proposals, 512 sampled), as Foundational FSOD does, instead of its test top-k
  (256). Inference is unchanged. Runs before this date trained on 256.

## Next: K-shot training, in Foundational FSOD's design

One recipe, `ffsod` (`config/r50_procthor_30c_ffsod.yaml`, Foundational FSOD's detfedloss settings on R50, arXiv
2312.14494): backbone and proposals frozen, every ROI head trained, box regression on, AdamW at 3.75e-6, batch 8,
8,000 iterations. Runs vary which unlabelled proposals are negatives (`bgneg`, `fed`) and the labels the simulator
gives beyond K boxes (one box, full frame). The source model, every run's iteration-0 evaluation, is the floor. Each
run is scored on val at every evaluation (selecting the iteration), and at the last on test and its own drawn frames,
every box labelled; static sets later, from `model_final.pth` (`score_source.py`).

1. [ ] **Block 1:** PROCTHOR_30C, K = 10, N = 1, seed 0. Test AP before the proposal fix (`logs/tfa/`, source 39.6):

   | negatives | one box | full frame |
   |---|---|---|
   | `bgneg` | 43.6 | 58.8 |
   | `fed` | 48.8 | 59.1 |

   - The one-box pair is rerun with the fix into `logs/tfa_3_12_fix/` (`outputs/tfa_3_12_fix/run_worker.sh`, started
     2026-12-03). If it moves, rerun the full-frame pair too.
   - PROCTHOR_100C (`r50_procthor_100c_ffsod.yaml`, 94 classes, 935 frames): postponed 2026-12-03, two runs stopped
     part-way under the old recipe. Rerun all four under the fix (`outputs/ffsod_k10_100c/run_worker.sh`, its claims
     cleared first).
2. [ ] **Zero-shot references:** `r50_<set>_source` (`score_source.py`) and Grounding DINO
   (`evaluate_grounding_dino.py`) on the val and test splits of `procthor_30c_eval`, `procthor_100c_eval`,
   `hssd_30c_eval` and `hssd_80c_eval`, where not yet scored.
3. [ ] **Hard and easy classes:** rank each class set's classes with at least 10 val instances by
   `r50_<set>_source`'s val AP50, the lower half `hard`, saved beside its split
   (`datasets/<set>_eval/val/class_groups.json`); `eval_utils.score_predictions` then reports AP50 and TIDE's Miss and
   Cls per group.
4. [ ] **`sim_pseudo`:** Grounding DINO's presence fields on the sim shots against the exact ones, its false-negative
   rate, and `ffsod_sim_k10n1_fed` trained with them: the cost of detector-made negatives, which an agent without
   ground truth would have.
5. [ ] **Block 2:** the better negatives at K ∈ {1, 5, 10} (N = 1) and at N = 4 (K = 10); then seeds 1 and 2. Schedule
   scaled with K: 500 × K iterations, evaluated every 125 × K (`DATASETS.BASE_SCHEDULE 500 DATASETS.BASE_EVAL_PERIOD
   125`), about 130 epochs at any K. AP50 also plotted against labelled boxes, to tell more labels from full-frame
   context.
6. [ ] **T:** the embodied variants (`V1_pseudo`, `V3_cls_box_drop_add`) trained with `ffsod`, `bgneg` and `fed` (the
   house's map gives each frame's absent classes), against their `embodied_sl` runs and the full fine-tunes, and
   their forgetting on S.
7. [ ] **Near-synonym classes:** an `AP_grouped` evaluation task (desk/floor lamp, chair/arm chair, HSSD's lamps and
   storage furniture scored as groups); new class sets (e.g. `PROCTHOR_27C`) only if block 1's confusions inside
   these groups dominate.

## Later: autonomous collection (C)

- [ ] **O, online annotation (`V5_annotate`):** pseudo-label every mapped object, the oracle labelling a fraction
  ρ ∈ {0.05, 0.1, 0.2} selected by `random`, `uncertainty`, `novelty` or view `disagreement`, compared with the
  K-shot sets at equal oracle labels. Then online: selection on the agent's live map, `HybridFrontierAgent` steering
  towards the objects it would select, the budget also in agent steps, and hybrid against frontier exploration.

## Optional

**Weak supervision (B)**
- [ ] **R, seed repeats:** `V1`, `V4_full` and the best T run, seeds 1 and 2, before any per-class claim; also
  `V3_cls_box_drop_add` with object-wise sampling, against the recorded V ladder.
- [ ] **Fewer classes:** `core33`/`core16`, the classes with at least 3 (or 5) train objects and test boxes.
- [ ] **Background drift fixes, if T leaves forgetting:** WiSE-FT weight averaging, embedding distillation, then
  map-complement negatives or full-frame pseudo-labels.

**Transfer to HSSD-HAB and search (D)**
- [ ] **ProcTHOR → HSSD transfer:** score the `r50_procthor_30c_*` and `r50_procthor_100c_*` checkpoints (source,
  `V1_pseudo` to `V4_full_bgneg`) on `hssd_30c_eval_test` and `hssd_80c_eval_test`, each in its own vocabulary
  (`score_source.py`, `MODEL.WEIGHTS` the final checkpoint), as `<run>_hssd`; Detic Swin-B, search's detector
  (`evaluate.py`), on the HSSD splits.
- [ ] **HSSD train-scene collections**, for HSSD training.
- [ ] **Hard-class report:** each recipe's gain on the `hard` and `easy` halves, reported on test.
- [ ] **Search with fine-tuned detectors:** HSSD-rare with the best checkpoints, per rarity tier, against vanilla
  Detic and the simulator-view queries. Fine-tuning is R50 and search Swin-B: fine-tune Swin-B or search with R50.
- [ ] **Queries for fine-tuned detectors:** text, simulator views and both, with mean or max ensembles
  (`enhanced_detector.py`, `query_bank.py`).

**Ablations (E)**
- [ ] Per-frame labels against concept-graph fusion; one mapping filter removed at a time; SAM (`vit_b`) against
  Detic's mask head; objectness threshold sweep (0.4); closed-set Mask R-CNN; contrastive learning over one object's
  views.

## Open questions

- Why does `V1`'s +14.0 top-1 classification barely move its AP? And why do about 15 classes lose 10+ AP under `V1`?
- Why do some classes still lose with perfect labels (`V4`)? (R first: classes with 1–6 test boxes are noisy.)
- What explains the V2 → V3 gap, beyond wrong classes?
- Why does every fine-tune forget NYU-47 except `V4_bgneg`, and why does that exception not carry over to the static
  `*_common_frequent` sets?
- Are views worth less than objects? N views of one object share its room and background.
- Why does one box trail full frame by 10 AP at equal frames: the 4.3× labelled boxes, or exhaustive frames?
- Do the gains on ProcTHOR transfer to HSSD-HAB, and do they show up on search's hard tier?
