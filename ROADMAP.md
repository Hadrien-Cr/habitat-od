# Roadmap

**Objective.** An agent that explores a medium number of indoor scenes (16 to 20 houses) on its own, collects its own
training data, and labels it with little or no human supervision. The aim is to improve an open-vocabulary detector
(Detic) on the indoor classes it finds hard to detect or classify. The main measure of success is object search: how
often the agent finds a target object, and how efficiently. Detection AP serves as the control metric along the way.

**Questions.**
1. **Weak supervision:** how much of a fully annotated fine-tune do the agent's own pseudo-labels recover? This comes
   from 3D-fused concept-graph objects and their retrieved views. Which error costs most: missed objects, wrong
   classes, or missing negatives?
2. **Autonomous collection:** given a fixed oracle budget, which objects should the agent label? Is it worth
   exploring towards them, and are its own views worth more than teleported or web views?
3. **Hard classes:** do the gains land on the classes that zero-shot Detic gets wrong? "Hard" here means the lower
   half of zero-shot `class_AP` on val, or HSSD-rare's `hard` tier for search. Do the gains last without forgetting
   the classes outside the trained vocabulary?
4. **Search:** does a better detector, or a better query (text, simulator views, web images), turn into higher
   search success and SPL?

**Evaluation.** Search on HSSD-rare: success, SPL and failure category per rarity tier (`habitat_od_search`). Detection
on the ProcTHOR and HSSD eval splits: AP50, AP50_OCPP, per-class AP50 and TIDE dAP. Forgetting on real images, each
dataset in its own vocabulary and split into classes in and out of the trained vocabulary: NYU, SUN RGB-D, LVIS and
Objects365 (`*_common_frequent`). Each run is reported at its calibrated score threshold. Results are recorded in
`habitat_embodied_sl/experiment_readme.md`, and the K-shot protocol in `habitat_fewshot_od/experiment_readme.md`. Both files
share one format, and one naming of experiments, datasets and runs, which this roadmap follows.

## Next: TFA collection and training

T and K share one recipe and one data path (`habitat_fewshot_od/experiment_readme.md`, Appendix). These steps come first, in
order. Once they are all checked, commit, then launch T's and K's runs.

**Collection (K)**
1. [x] **N views per object:** `view_proposal.py::visible_points` returns the visible surface points' indices.
   `collect_shots.py` keeps every verified view up to `top_m`, instead of `first_verified_view`, and selects N of
   them with `retrieval.py::greedy_coverage`:
   - elements: the visible points paired with their `projection_utils.viewing_angles`;
   - weights: the proposal scores;
   - views with no other instance of the class come first.

2. [x] **Records with whole-frame ground truth:** each view is saved as `collect_test.py` saves an evaluation frame
   (`frames/<id>.png`, `ground_truth_views.json`), and `scene.json` lists the shots. One record then builds K regions
   only and all regions, on the same frames. Each view also lists the classes the filters dropped an instance of
   (`unlabelled_classes`), which aren't exhaustively labelled. `scrape_shots.py` writes the same record from its pseudo-labels, with one
   view. Mosaics have one tile per object, its first view.
3. [x] **Test:** run `tests/test_collect_shot.py` (hard shots of small objects, N = 4) after any change to collection:
   `CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python -m pytest tests/test_collect_shot.py`.
4. [x] **Collect the pools** (vocabulary-agnostic, every PROCTHOR100 or HSSD80 class, which each build restricts to
   its class set; `outputs/shots/launch.sh` and `web.sh`, done 2026-12-01). Successful shots:

   | Pool | Shots | Views per shot |
   |---|---|---|
   | `procthor_20shot` | 1,725 of 1,880 | 4 for 1,602 |
   | `hssd_20shot` | 1,209 of 1,442 | 4 for 1,013 |
   | `procthor_web` | 2,256 of 2,306 | 1 |
   | `hssd_web` | 1,952 of 2,036 | 1 |

   Per-class failures:
   - **Small objects (egg, lettuce, apple, tomato, potato, pen):** 57 of their 59 failed shots are out of every
     navmesh viewpoint's line of sight (inside a fridge or container, `eval_utils._in_line_of_sight`). Correct, no fix.
   - **Flat and large objects (carpet, shower, car, curtain):** rejected before any render, by the floor-island rule
     (a rug's top lies below the navmesh) and by poses too far to frame them whole. Fixed in `view_proposal.py`
     (`_FLOOR_ABOVE_TOP_M` 0.2, `max_fill` 0.5 → 0.8): 6 of 12 failed shots retried now succeed. Only the failed shots of
     classes under 20 successful ones are retried with them (`habitat_fewshot_od/retry_shots.py`, merged into their
     scenes' records, running since 2026-12-02 on GPU 3); every successful shot keeps its `max_fill` 0.5 views, and
     each retried one records the `view_proposal` it was collected with. On one HSSD scene, 13 of 18 failed shots
     succeeded (4 carpets, 3 cabinets, 3 pictures).
   - **Web, ambiguous queries** (apple, pot, pan, ottoman, blender, picture, stool, soap bottle) and **cabinet**, which
     Grounding DINO hardly detects (top scores 0.05 to 0.19): see 4b.
4b. [ ] **Clean web labels:**
   - **Done:** per-class `queries` in the web configs (cabinet → cupboard, apple → apple fruit, …), used to download,
     prompt the shot and prompt the class in the joint prompt; and SigLIP's crop check (`scrape_shots.py`'s
     `CropClassifier`), keeping a shot only if its crop is classified as its query, among every class's query and junk
     prompts. On the 2026-12-01 pools it keeps 94% of the good classes' shots and rejects almost all known junk (0 of 15
     Apple products, 0 of 8 Blender screenshots). No Grounding DINO threshold could: junk scores as high as good shots.
   - **To do:** relabel both web pools with them, then rebuild `procthor30_web` and `procthor100_web`. Bing has
     returned off-topic or no results for most multi-word queries since 2026-12-02, so the classes with new queries
     wait until it recovers: check each one's contact sheet before relabelling. `stool` needs a query too (its
     downloads hold cartoons and logos).
5. [x] **H, `hssd30_eval` and `hssd80_eval`:** build them from the recorded `raw/hssd_val43` (`build_eval.py`,
   `hssd30_eval_build.yaml` and `hssd80_eval_build.yaml`, the scenes split in half into val and test), then merge
   (`outputs/hssd30_eval/launch.sh`, running since 2026-12-01).

**Evaluation (references on the new splits)**

6. [ ] **Zero-shot references:** score `r50_<set>_source` (`habitat_embodied_sl/adapt.py --method source`) and
   Grounding DINO (`evaluate_grounding_dino.py`) on the val and test splits of `procthor30_eval`, `procthor100_eval`,
   `hssd30_eval` and `hssd80_eval`, where not yet scored. Add Detic Swin-B, search's detector (`evaluate.py`), on the
   HSSD splits. These are every T and K run's floor.
7. [ ] **Hard and easy classes:** rank each class set's classes with at least 10 val instances by `r50_<set>_source`'s
   val AP50. The lower half is `hard`, saved beside its split (e.g. `datasets/<set>_eval/val/class_groups.json`).
   `eval_utils.score_predictions` then reports AP50 and TIDE's Miss and Cls per group, for every run.
8. [ ] **ProcTHOR → HSSD transfer:** score the existing `r50_procthor30_*` and `r50_procthor100_*` checkpoints
   (source, NORM, Mean-Teacher, `V1_pseudo` to `V4_full_bgneg`) on `hssd30_eval_test` and `hssd80_eval_test`, each in
   its own vocabulary. They run as the `_static` runs did (`adapt.py --method source`, `MODEL.WEIGHTS` the run's
   final checkpoint), as `<run>_hssd`. This shows whether ProcTHOR fine-tuning helps, or forgets, on HSSD before any
   HSSD training.
9. [ ] **S leftovers:** NORM and Mean-Teacher on the static `*_common_frequent` sets.

The shot collection runs first; these runs take whichever GPU frees up.

**Build**

10. [x] **`build_shots.py`:** writes a sim or web pool to `datasets/<set>_sim/` or `datasets/<set>_web/`, as two splits
   of the same frames, with `dataset_writers.py`'s writers:
   - `object_ds` (K regions only): the shot's own instance, by the object-view writer;
   - `train` (all regions): every instance of the class set, by the COCO frames writer, as `V4_full`.

   Every frame of both has its shot's key, class and rank, its view's rank, and its federated fields. Tested by
   `tests/test_build_shots.py`. Built: `procthor30_web` and `procthor100_web`. **Still to run, once their pools are
   recorded:** the other 6, one call per `habitat_fewshot_od/config/<set>_<source>_build.yaml`.
11. [x] **K-shot loading** (`common/utils/object_views_dataset.py`, tests `tests/test_shot_draw.py`):
    - **Draw:** `DATASETS.SHOTS`, `VIEWS` and `SHOT_SEED` pick K, N and the draw at load time, for the shot pools and
      the embodied object-view variants alike, and the same frames of a pool's `object_ds` and `train` splits.
    - **Fields:** both splits' records carry their shot and federated fields, as class indices. Step 16's loss will read them.
    - **Sampling:** object-wise, N_c^−0.5 / V_o, for both splits (`train`'s frames by their shot). Earlier runs used
      view-wise weights (dated note in `habitat_embodied_sl/experiment_readme.md`).
    - **Loader:** each epoch is drawn afresh. `itertools.cycle` replayed the first, so a small set's missed shots were
      never seen. No recorded run reached a second epoch.

**K = 10 comparisons, with the existing fine-tune** (`embodied_sl`, before steps 15 to 17's TFA)

12. [ ] **Build `procthor30_sim`** (once the retry is done, step 4), and the web datasets again after 4b.
13. [ ] **One box vs full frame** on PROCTHOR30, K = 10, N = 1, sim and web, seed 0 first. The two splits share frames,
    draws and sampling, so only the labels and how unlabelled proposals are trained differ:

    | | positive-only | `bgneg` | `fed` (step 16) |
    |---|---|---|---|
    | one box (`object_ds`) | A | B (TFA's, wrong negatives) | C |
    | full frame (`train`) | D | E (as `V4_full_bgneg`) | F |

    D − A is what the extra labels add, E − D what background adds, B against E what wrong negatives cost, C against F
    whether one box with sound negatives matches full frame. AP50 is also plotted against labelled boxes (one box at
    K = 1, 5, 10, 20; full frame at K = 1, 5, 10), to tell more labels from full-frame context. Per-class AP50 is
    grouped into classes labelled mostly as context and mostly as shots. Then seeds 1 and 2, as R requires.
14. [ ] **`web_paste`**, if plain web trails sim: web shots cut out (SAM on the shot's box) and pasted into the train
    houses' sim frames, at a plausible depth and scale (the frame's depth, intrinsics and the class's size,
    `procthor100_sizes.csv`), on a floor or surface. The background keeps its exact ground truth (masks the paste
    hides trimmed, objects mostly hidden dropped), so the full-frame labels and `fed`'s negatives stay exact. Run at
    the same K as `sim` and `web`: it tells the web shots' appearance from their missing context.

**Training (T, K)**

15. [ ] **`CustomFT_Detic`:** move it to `common/vision/`. The run's method picks the trained parameters by name
   (`tfa_rows`, `tfa`, `ffsod`). There is no teacher copy when the backbone and proposals are frozen.
16. [ ] **Negatives:** a box predictor subclassing `DeticFastRCNNOutputLayers`, with each image's class weight taken
   from its record fields:
   - `bgneg`;
   - `fed`, whose absent classes come from the simulator (`sim`), the house's map (embodied) or Grounding DINO (`web`);
   - positive-only, which stays `PositiveOnlyDeticCascadeROIHeads`.
17. [ ] **Entry point:** train through `habitat_embodied_sl/main.py`, with one config per run and no second entry
   point. Each run is scored on its class set's eval split, the static sets and the hard and easy groups (step 7).
18. [ ] **Checks before the runs:**
    - negative purity of `bgneg` on `V1_pseudo` (T);
    - Grounding DINO's presence fields on the sim shots against the exact ones (`sim_pseudo`'s false-negative rate);
    - the learning rate on val.
19. [ ] **Smoke runs:** `r50_procthor30_tfa_rows_V1_pseudo` and `r50_procthor30_tfa_sim_k5n1_fed`, 500 iterations each.

`tfa_imprint` and O come after the first K runs.

## A. Setup and baselines (done)

- [x] **Search baseline:** HSSD-rare rerun with vanilla Detic in three configs: ground-truth detections, `text_cat`
  and `text_full`. Includes failure categories, planner and stop fixes, and the confidence threshold wired to the
  agent. Image queries from simulator views (`gt_views`, oracle) and web images (`web`, `web+text_cat`), with a
  threshold tuned per query on held-out episodes 200–299 and paired tests (`compare_runs.py`). *Results still to be
  written down.*
- [x] **Fine-tuning control design:** 16 ProcTHOR train houses and 16 test houses (ProcTHOR-Val-0 to -15), with
  1,000 steps per scene and `k_retrieval` = 10. Raw recording is split from the offline build, one job per scene. V3's
  maps reach 61.7% recall (43.1% on small objects), 90.7% precision and 30.1 AP25. Their errors are mostly missed
  objects (dAP25/FN 62.0 against FP 2.3).
- [x] **Evaluation toolkit:** TIDE dAP, one class per proposal (OCPP), confusion matrices, per-class failure mosaics,
  and scoring from a saved detections json (`evaluate_predictions.py`).
- [x] **Zero-shot references:** Detic R50 scores 27.6 AP / 33.6 AP50 on ProcTHOR test and 28.2 AP50 on NYU-47. Grounding
  DINO base is scored on every static set.
- [x] **Unsupervised baselines:** NORM (AdaBN) gives −0.2 AP. Mean-Teacher gives +1.1 AP, but its gain is in
  lower-ranked class copies, and it falls below source under OCPP. Neither helps.

## B. Weak supervision on ProcTHOR

- [x] **V, the supervision ladder** (R50, ROI heads on a frozen teacher's proposals, 1,000 iterations), in test AP50:

  | Step | Variant | Test AP50 | What changes |
  |---|---|---|---|
  | 0 | source | 33.6 | none (zero-shot) |
  | 1 | `V1` pseudo | 34.7 | the agent's own labels |
  | 2 | `V2` | 37.5 | objects fixed |
  | 3 | `V3` | 46.5 | labels fixed (+9.0, the largest step) |
  | 4 | `V4` | 50.0 | full annotation |
  | 5 | `V4_bgneg` | 57.0 | background negatives (+7.0, through objectness) |

  The pseudo-labels' wrong classes are the main loss. Positive-only training lifts background boxes (Appendix A of
  the experiment readme).
- [x] **S, static real datasets (first pass):** every fine-tune forgets on real images, 1.4 to 4.7 AP50 below source,
  mostly on the trained classes. Cleaner labels forget more. procthor30 and procthor100 are within 1.5 AP50 of each
  other. *Still to run:* NORM and Mean-Teacher on the same sets.
- [ ] **T, last-layer fine-tuning (TFA), next:** `tfa_rows` trains only the CLIP-initialized class rows, then `tfa`
  also trains the projection and the box regressor. This tests
  whether it matches the full fine-tunes on ProcTHOR without forgetting on S. The runs cover positive-only,
  background-negative (`_bgneg`) and federated negatives (`_fed`, background only for classes absent from the house's
  map). Negative purity is measured before the `_bgneg` runs.
- [ ] **R, seed repeats:** `V1`, `V4_full` and the best T run, seeds 1 and 2. Required before any per-class claim.
  Also `V3_cls_box_drop_add` with object-wise sampling (step 11), to measure its shift from the recorded V ladder.
- [ ] **B, fewer classes:** `core33`/`core16`, the classes with at least 3 (or 5) train objects and test boxes.
- [ ] **Background drift fixes, if T leaves forgetting:** WiSE-FT weight averaging, embedding distillation, then
  map-complement negatives or full-frame pseudo-labels (frame-level build variant).

## C. Autonomous data collection

- [ ] **K, K-shot sets:** K ∈ {1, 5, 10, 20} labelled objects per class, N ∈ {1, 4} views each, with 3 draws per K.
  They come from three sources: the embodied variants' mapped objects, teleported simulator shots (`sim`) and
  Grounding-DINO-labelled web images (`web`). Each is trained with T's recipe, then `ffsod`. This replaces the
  earlier data-volume sweep over house count and explored fraction, which runs only if K leaves a question open.
  Done: one teleported view per object (`raw/*_20shot`) and the web shots (`raw/*_web`). Everything else is in Next.
- [ ] **O, online annotation (`V5_annotate`):** pseudo-label every mapped object, and let the oracle label a fraction
  ρ ∈ {0.05, 0.1, 0.2} of them, selected by `random`, `uncertainty`, `novelty` or view `disagreement`. Results are
  compared with the K-shot sets at an equal number of oracle labels.
- [ ] **Online selection:** selection runs on the agent's live map, and `HybridFrontierAgent` steers towards the
  objects it would select. The budget is then also measured in agent steps.
- [ ] **Exploration policy ablation:** hybrid (train) against frontier (test) exploration, and the explored fraction
  per house.

## D. Transfer to HSSD-HAB and downstream search

- [ ] **H, HSSD collection:** an HSSD30/HSSD80 eval split (`hssd_val43_collection.yaml`, `hssd30_eval_build.yaml`;
  raw `hssd_val43` recorded) and HSSD train-scene collections. These are needed because search runs on HSSD.
- [ ] **Hard-class report:** for each recipe, the gain on the `hard` and `easy` halves of the vocabulary, ranked by
  zero-shot val `class_AP` and reported on test.
- [ ] **Search with fine-tuned detectors:** HSSD-rare with the best weak-supervision and active-labelling checkpoints,
  per rarity tier, against vanilla Detic and the image-query baselines. The model must match: fine-tuning has been R50
  and search Swin-B, so either fine-tune Swin-B or search with R50.
- [ ] **Queries for fine-tuned detectors:** text, simulator views, web images, text + web, with mean or max
  ensembles (`enhanced_detector.py`, `query_bank.py`).

## E. Ablations (after D)

- [ ] Per-frame labels without 3D fusion, against concept-graph fusion.
- [ ] One mapping filter removed at a time (each filter already has a config switch).
- [ ] SAM (`vit_b`, the default) against Detic's mask head.
- [ ] Objectness threshold sweep (currently 0.4).
- [ ] Closed-set Mask R-CNN on the same data.
- [ ] Contrastive learning over one object's views (secondary, see the experiment readme's Appendix A).

## Open questions

- Why does `V1`'s +14.0 top-1 classification barely move its AP? And why do about 15 classes lose 10+ AP under `V1`?
- Why do some classes still lose with perfect labels (`V4`)? (R first: classes with 1–6 test boxes are noisy.)
- What explains the V2 → V3 gap, beyond wrong classes?
- Why does every fine-tune forget NYU-47 except `V4_bgneg`, and why does that exception not carry over to the static
  `*_common_frequent` sets?
- Are views worth less than objects? N views of one object share its room and background.
- Is the web images' domain gap larger than their label noise?
- Do the gains on ProcTHOR transfer to HSSD-HAB, and do they show up on search's hard tier?
