# Experiments (R50, ProcTHOR)

Results, questions and next runs of the fine-tuning experiments: the embodied SL variants (V) and their forgetting on
real images (S), on `procthor_16sc`, then the K-shot sets (K), Foundational FSOD's fine-tune on the variants (T) and
online annotation (O). `procthor_16sc` is the run name of `procthor_16sc_collection.yaml` and `procthor_16sc_test.yaml`
(configs and datasets removed on 2026-12-02), which cover 16 train and 16 test houses (named `procthor8` before
2026-12-02); `unsup` marks methods that use no label. A run's previous logs are deleted before it is rerun. How the
K-shot sets are made is in `habitat_embodied_sl/kshot_pipeline.md`, and the overall plan in `ROADMAP.md`.

**Naming**, shared by this file, `habitat_embodied_sl/kshot_pipeline.md` and `ROADMAP.md`:
- **Experiments** have one letter each: V train variants, S static real datasets, T `ffsod` on the variants, K K-shot
  sets, O map-guided annotation, R seed repeats, B fewer classes, H HSSD-HAB.
- **Data, by who chose the viewpoints × who gave the labels.** Viewpoints are *placed* (the camera teleported to
  viewpoints computed from ground-truth object poses, privileged: `place_shots.py`, the `*_placed20shot` runs, the
  `placed` source) or *explored* (the agent's own trajectory: `explore_train.py`, `explore_test.py`, the `*sc` runs, the V
  variants). Labels are *gt* (the simulator's), *pseudo* (the map's own classification) or *annotated* (an oracle
  labelling a budgeted subset). K is placed × gt, V1 explored × pseudo, V3 and V4 explored × gt, O explored ×
  annotated. "Oracle" only means budgeted labels, never privileged placement; "online" only means decided while
  exploring (selection or steering on the live map), the same decision after recording being offline; nothing is
  named "sim", as everything is simulated. Renamed on 2026-12-04 from `sim`, `*_20shot`, `collect_shots.py`,
  `retry_shots.py`, `collect_train.py` and `collect_test.py`.
- **Symbols:** C is the class set (`vocab_name`, e.g. `PROCTHOR_30C`, written `procthor_30c` in names), K the labelled
  objects per class, N the views per object.
- **Counts in names** say what they count: `<n>c` classes (`procthor_30c`, `HSSD_80C`), `<n>sc` scenes (`hssd_val43sc`,
  `procthor_16sc`), `<n>shot` objects per class (`procthor_placed20shot`), `k<K>n<N>` a run's draw. Renamed on 2026-12-02 from
  `procthor30`, `hssd_val43`, `procthor8` and so on.
- **Datasets** are `datasets/<set>_<source>/`. The sources are the embodied variants `V1_pseudo`, `V2_drop_add`,
  `V3_cls_box_drop_add`, `V4_full` and `V5_annotate` (`build_dataset.py`), the shot pools `placed` and `web`
  (`build_shots.py`), and `eval`, the val and test splits (`build_eval.py`). K-shot subsets are drawn when a split is
  loaded (`ObjectViewsDataset`'s `shots`, `views` and `shot_seed`), not built.
- **Runs** are `<backbone>_<set>_<method>[_<source>][_k<K>[n<N>]][_<negatives>][_s<seed>]`, after their config
  (`config/<run>.yaml`, or for K-shot runs their recipe's config with the split, draw and negatives on the command
  line), and log to `logs/<run>/` (K-shot runs: `logs/tfa/<run>/`; those trained before the proposal fix in `logs/old/tfa_pre_fix/<run>/`).
  For example: `r50_procthor_16sc_embodied_sl_V3_cls_box_drop_add`, `r50_procthor_30c_ffsod_placed_k10n1_fed`.
  - **Methods:** `source` (no training, `score_source.py`); `embodied_sl` (V's recipe: the ROI heads and the backbone at
    0.1× on a frozen teacher's proposals, box regression off); `ffsod` (Foundational FSOD's: every ROI head, box
    regression on, backbone and proposals frozen). `unsup_norm` and `unsup_mean_teacher` (no labels) and the TFA
    variants `tfa_rows`, `tfa` and `tfa_imprint` were dropped on 2026-12-02.
  - **Negatives** say what a proposal matched to no labelled box is trained as. No suffix means positive-only: it is
    never a negative. `bgneg` makes it background for every class. `fed` makes it background only for the classes
    known to be absent from its frame: from the house's map (embodied), the simulator (`placed`) or Grounding DINO
    (`web`).
  - **Seeds:** seed 0 has no suffix.

## Experiments done

### V, train variants (`procthor_16sc`)

**Variants** (2026-11-20): `r50_procthor_16sc_embodied_sl_<variant>`, one config each, named `V<i>_` and the fixes applied to
the pseudo-labels, following the pipeline's two stages: which objects the map finds (`drop_add`: false positives
dropped, missed objects added), then how it labels them (`cls_box`: class and mask). One step at a time:
| variant | train data | step from the previous isolates |
|---|---|---|
| `V1_pseudo` | object views, as classified | |
| `V2_drop_add` | matched objects' views as classified, plus missed objects' views classified as the map's objects are | the objects (a perfect mapper) |
| `V3_cls_box_drop_add` | the same objects with their ground truth's class and mask | their labels (a perfect labeler) |
| `V4_full` | the train set's frames, every ground-truth object annotated | object views vs full annotation |
| `V4_full_bgneg` | `V4_full`, background proposals trained on too (Detic's own ROI heads) | positive-only training |
`V2_drop_add` keeps the labels pseudo: missed objects are classified by `pseudo_classes` as `classify` does the map's,
from their ground-truth masks and box extent; they keep ground-truth masks, having no pseudo one. `V4_full_bgneg` is a
training setting, not data: background negatives are sound only where every object is labelled. On the 16-house
collection the pseudo boxes of `V3`'s matched views had a median IoU of 0.94 with the ground truth's (64% ≥ 0.9, 12%
< 0.7), so the box fix is folded into `cls_box`.

**Sampling changed on 2026-12-01:** object views are now drawn object-wise, each with weight N_c^−0.5 / V_o (N_c its
class's objects, V_o its object's views), so every object of a class is as likely. Every run below was trained before,
with view-wise weights N_c^−0.5, which drew an object in proportion to its views: compare a new run with them only
through R's rerun of `V3_cls_box_drop_add`. `V4_full`, shuffled frames, is unaffected. The loader also draws each epoch
afresh instead of replaying the first, which changes none of these runs: each drew 4,000 samples from 4,983 or more.

**Data (recollected 2026-11-19, 94 classes):** recorded in `raw/procthor_16sc/`, built into one dataset per variant,
`datasets/procthor_16sc_<variant>/`, and tested on `datasets/procthor_16sc_test/`, named in the training configs' `DATASETS` as
registered splits (`procthor_16sc_V2_drop_add_object_ds`, `procthor_16sc_V4_full_train`, `procthor_16sc_test_test`). Test set
ProcTHOR-Val-0 to -15, 724 frames, 4,467 boxes, 82 of the 94 classes present. Train houses ProcTHOR-Train-5, -6, -9,
-11, -14, -26, -30, -32, -33, -36, -38, -40, -41, -44, -45, -47: `V1_pseudo` 504 objects, 4,983 views; `V2_drop_add`
712 objects, 6,925 views; `V3_cls_box_drop_add` 712 objects, 6,859 views; `V4_full` 4,461 frames, 28,057 boxes, 81
classes. V3's maps (`evaluate_maps.py`, 3D box IoU ≥ 0.25): AP25 30.1; TIDE dAP25/FN 62.0 and FP 2.3, the maps
missing objects far more than inventing them; Cls 28.9, Miss 19.0, Loc 0.8, Both 0.2, Bkg 0.1, Dupe 0.0.
 
Run 2026-11-20 (`run.sh`, 1,000 iterations, evaluated at 0, 500 and 1,000), last evaluation, the best for every run but
`V1_pseudo` (29.0 AP at 500). Test cls is the test set's ground-truth boxes classified alone, given to the ROI heads as
proposals (each box's rank in `coco_gt_box_classifications.json`; no longer computed since 2026-11-24). NYU-47 is NYU Depth V2's 47-class test set
(`nyu_depth_v2_test`).
 
TIDE (arXiv 2008.08115, `eval_utils.tide_daps`), recomputed 2026-11-23 from each run's saved last-evaluation detections:
dAP50/<error> is the AP50 gained once an oracle fixes every error of a type, lower is better. `Cls` wrong class (IoU ≥ 0.5),
`Loc` right class (IoU 0.1 to 0.5), `Both` neither, `Dupe` duplicate, `Bkg` background (IoU < 1.1 with everything),
`Miss` ground truth no detection comes near; `FP`/`FN` every false positive/negative at once. Lowest in bold, `Dupe`
aside (0.0 to 0.1 everywhere: per-class NMS).
 
| run | test AP50 | dAP50/Cls | dAP50/Loc | dAP50/Both | dAP50/Bkg | dAP50/Miss | dAP50/FP | dAP50/FN | NYU-47 AP50 | dAP50/Cls | dAP50/Loc | dAP50/Both | dAP50/Bkg | dAP50/Miss | dAP50/FP | dAP50/FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `r50_procthor_16sc_source` | 33.6 | 16.4 | 1.6 | 1.2 | 3.9 | 1.2 | 50.7 | 4.5 | **28.2** | **9.5** | 5.7 | **1.8** | 6.2 | 1.9 | 40.9 | **8.4** |
| `r50_procthor_16sc_unsup_norm` | 33.3 | 15.6 | 1.6 | 1.3 | 3.8 | 1.1 | 52.4 | **3.3** | 27.1 | 9.6 | 5.4 | **1.8** | 5.8 | 2.1 | 40.7 | 8.8 |
| `r50_procthor_16sc_unsup_mean_teacher` | 35.4 | 18.3 | 2.1 | 1.4 | 4.1 | 0.8 | 46.8 | 4.8 | 27.5 | 10.1 | 6.4 | **1.8** | 6.7 | **1.8** | 39.3 | 8.8 |
| `r50_procthor_16sc_embodied_sl_V1_pseudo` | 34.7 | 15.8 | 2.7 | 1.3 | 5.2 | **0.4** | 44.9 | 5.3 | 25.3 | 11.1 | 6.1 | 1.9 | 6.1 | 1.9 | 39.4 | 9.2 |
| `r50_procthor_16sc_embodied_sl_V2_drop_add` | 37.5 | 16.8 | 2.5 | 1.7 | 4.4 | 0.5 | 44.1 | 4.8 | 25.6 | 10.5 | 6.2 | 2.0 | 6.0 | **1.8** | 40.1 | 9.1 |
| `r50_procthor_16sc_embodied_sl_V3_cls_box_drop_add` | 46.5 | 9.8 | 2.4 | 1.4 | 4.8 | 0.5 | 40.7 | 4.7 | 25.7 | 10.4 | 6.1 | 2.1 | 5.7 | 1.9 | 39.8 | 9.2 |
| `r50_procthor_16sc_embodied_sl_V4_full` | 50.0 | **7.0** | 2.9 | 1.6 | 6.6 | 0.5 | 38.9 | 4.2 | 24.0 | 10.3 | 5.9 | 2.1 | 5.8 | 1.9 | **39.1** | 9.0 |
| `r50_procthor_16sc_embodied_sl_V4_full_bgneg` | **57.0** | 12.2 | **1.4** | **0.9** | **1.8** | 0.7 | **35.0** | 3.5 | 27.6 | 10.4 | **5.2** | 1.9 | **5.2** | 2.6 | 39.4 | 9.9 |
 
The same with one class per proposal (OCPP, `eval_utils.one_class_per_proposal`): Detic's box regression is
class-agnostic, so per-class NMS at score 0.02 emits each box once per class (source's 200,702 test detections are
35,653 boxes); OCPP keeps each box once, under its top-scored class, as an agent acting on one label per object would.
 
| run | test AP50_OCPP | dAP50_OCPP/Cls | dAP50_OCPP/Loc | dAP50_OCPP/Both | dAP50_OCPP/Bkg | dAP50_OCPP/Miss | dAP50_OCPP/FP | dAP50_OCPP/FN | NYU-47 AP50_OCPP | dAP50_OCPP/Cls | dAP50_OCPP/Loc | dAP50_OCPP/Both | dAP50_OCPP/Bkg | dAP50_OCPP/Miss | dAP50_OCPP/FP | dAP50_OCPP/FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `r50_procthor_16sc_source` | 25.7 | 51.2 | 2.4 | 0.7 | **1.5** | 1.4 | 12.7 | 36.7 | **25.4** | 22.8 | 5.7 | 1.5 | 4.9 | 2.1 | 24.0 | 18.2 |
| `r50_procthor_16sc_unsup_norm` | 25.8 | 48.9 | 2.2 | 0.9 | 1.6 | 1.2 | 14.0 | 34.5 | 24.1 | 22.9 | 5.5 | **1.4** | 4.7 | 2.3 | 23.6 | 18.6 |
| `r50_procthor_16sc_unsup_mean_teacher` | 24.0 | 54.6 | 3.0 | **0.6** | 1.7 | **0.4** | 14.5 | 33.9 | 24.7 | 22.2 | 6.1 | 1.5 | 4.9 | **1.9** | 24.1 | 16.5 |
| `r50_procthor_16sc_embodied_sl_V1_pseudo` | 28.7 | 44.7 | 3.6 | 0.7 | 2.3 | 0.9 | 14.5 | 30.1 | 22.8 | 22.6 | 6.0 | 1.5 | 4.8 | 2.1 | 25.0 | **16.3** |
| `r50_procthor_16sc_embodied_sl_V2_drop_add` | 31.0 | 41.2 | 3.4 | 1.0 | 2.6 | 0.6 | 17.2 | 28.8 | 22.9 | 21.7 | 6.2 | 1.6 | 4.7 | 2.0 | 25.0 | 17.2 |
| `r50_procthor_16sc_embodied_sl_V3_cls_box_drop_add` | 42.9 | 24.8 | 3.3 | 1.1 | 4.6 | 0.9 | 17.4 | 24.0 | 22.9 | 21.8 | 6.1 | 1.7 | 4.6 | 2.2 | 24.8 | 17.9 |
| `r50_procthor_16sc_embodied_sl_V4_full` | 46.9 | **22.2** | 3.5 | 1.3 | 5.6 | 1.1 | 18.9 | **18.9** | 22.0 | **20.8** | 5.9 | 1.8 | 4.6 | 2.2 | 25.2 | 16.6 |
| `r50_procthor_16sc_embodied_sl_V4_full_bgneg` | **52.8** | 29.3 | **1.7** | 0.9 | 1.7 | 2.0 | **10.9** | 26.2 | 24.2 | 24.5 | **5.1** | 1.6 | **4.2** | 3.0 | **22.4** | 21.3 |
 
- **V, one step at a time:** the objects (`V1` → `V2`, a perfect mapper) +2.2 AP; their labels (`V2` → `V3`, a
  perfect labeler) +7.6, the largest step, dAP50/Cls 16.8 → 9.8 with every other error type within 0.4: the pseudo-labels'
  wrong classes are what V2 loses; full annotation over object views (`V3` → `V4_full`) +2.2; background
  negatives (`V4_full` → `V4_full_bgneg`) +7.0, dAP50/Bkg 6.6 → 1.8, the lowest of every run: positive-only training
  never learns what is not an object, every other embodied SL variant above source in Bkg (4.4 to 6.6, `V4_full` the
  highest). The pseudo-labels as classified (`V1`) gain +0.3 AP over source (+1.4 at 500
  iterations, then falling) and lose 3.4 APs, no better than the unsupervised baselines.
- **One class per proposal:** the lower-scored class copies of each box are worth 3.1 (`V4_full`) to 11.4
  (Mean-Teacher) AP50: a box whose top class is wrong is still a true positive under its right one. Without them,
  embodied SL's lead over source grows (`V1` +1.1 → +3.0 AP50, `V3` +12.9 → +17.2, `V4_full_bgneg` +23.4 → +27.1) and
  Mean-Teacher falls below source (+1.8 → −1.7): its AP gain is in the copies, its top-1 label worse (top-1 51.1).
- **Classification alone:** every embodied SL variant classifies ground-truth boxes better, top-1 53.2 → 67.2 (`V1`),
  69.4, 75.9 and 82.0 (`V4_full`). `V1`'s +14.0 top-1 barely moves its AP (+0.3) nor its dAP50/Cls (16.4 → 15.8),
  while its Bkg rises 3.9 → 5.2 and Loc 1.6 → 2.7: a box whose top class is wrong still scores under its right one,
  so top-1 shows only one class per proposal (+3.0 AP50_OCPP over source, dAP50_OCPP/Cls 51.2 → 44.7). dAP50/Cls only
  falls with true labels, `V3` 9.8 and `V4_full` 7.0. `V4_full_bgneg` classifies no better than `V4_full` (81.3): its
  +7.0 AP is objectness (Bkg 6.6 → 1.8), and with background gone, more of its remaining loss is classification (Cls
  7.0 → 12.2). Mean-Teacher lowers top-1 (51.1).
- **The unsupervised baselines do nothing:** NORM −0.2 AP; Mean-Teacher +1.1 AP but the most lost to classification of
  every run, dAP50/Cls 16.4 → 18.3.
- **Per class:** 77 of the 82 test classes have V3 training objects. Their AP50 goes from 34.2 (source) to 35.8 (`V1`),
  48.3 (`V3`), 51.7 (`V4_full`) and 58.8 (`V4_full_bgneg`); the 5 without any go from 25.6 to 17.8, 18.8, 24.3 and 29.3.
- **NYU-47:** every embodied SL fine-tune but `V4_full_bgneg` forgets, AP50 28.2 → 24.0 to 25.7 (NORM 27.1,
  Mean-Teacher 27.5), as classification: dAP50/Cls 9.5 → 10.3 to 11.1, FN 8.4 → 9.0 to 9.2, while Loc and Bkg stay
  within 0.5 of source. `V4_full_bgneg` is 0.6 below source in AP50, with the lowest Loc and Bkg (5.2 each) but the
  highest Miss (2.6) and FN (9.9).
  Split into classes in and out of `CLASS_LABELS_PROCTHOR_100C` in Questions below: the trained classes forget most.
- **Reading AP:** box regression is not trained and proposals come from the frozen teacher, so AP75 and above measure
  the source's localization; AP50 and per-class AP50 (`class_ap.png`, `class_table.csv`) measure what is trained. A
  class with one test box detected at IoU 0.90 to 0.95 scores exactly 90 AP.

### S, static real datasets

- **First pass (2026-11-25):** score source, Grounding DINO and embodied SL
  on real images, each set in its own vocabulary: the classifier is the class names' CLIP embeddings, reset per
  dataset, so fine-tuned checkpoints stay open-vocabulary. Each source gets two test sets on the same 2,000 random images
  (seed 0; NYU keeps all 1,449 labeled frames), built by `habitat_embodied_sl/static_datasets/` (commands in
  `INSTALL.MD`, downloads in `data/`, sets in `datasets/`, each with its `test/test_card.yaml`): `<set>_vanilla`, every
  class, and `<set>_common_frequent`, the classes with more than 10 objects among those images (LVIS's rare/common
  boundary; plurals and spelling variants merged first). Stuff classes (wall, floor) are kept. LVIS and Objects365
  keep their ignore regions (LVIS: an image-wide crowd box per category not verified in the image, federated).
  | set | images | vanilla: classes / objects | common_frequent: classes / objects / ignore regions |
  |---|---|---|---|
  | `nyu` (NYU Depth V2 labeled, boxes from instance masks) | 1,449 | 877 / 35,064 | 200 / 33,425 / 0 |
  | `sunrgbd` (2D boxes, non-NYU frames) | 2,000 | 474 / 15,512 | 96 / 14,603 / 0 |
  | `lvis` (LVIS v1 val) | 2,000 | 670 / 25,108 | 312 / 23,808 / 612,788 |
  | `objects365` (v2 val, names fixed by Detic's map) | 2,000 | 357 / 26,079 | 303 / 25,807 / 4,325 |

  EgoObjects has install and build instructions only (not downloaded). Every run in `habitat_embodied_sl/logs/old/*_static/`
  (`outputs/static_eval/`'s queue) scores the four `*_common_frequent` sets only. Below: AP50, then (in parentheses) the mean per-class
  AP50 of the classes in / out of the run's training vocabulary (`CLASS_LABELS_PROCTHOR_30C`: 16, 13, 11, 10 of each set's
  classes; `CLASS_LABELS_PROCTHOR_100C`: 37, 29, 37, 36):
  | run | nyu | sunrgbd | lvis | objects365 |
  |---|---|---|---|---|
  | source, split on PROCTHOR_30C | 18.4 (40.2 / 16.5) | 19.4 (44.7 / 15.5) | **58.5** (68.1 / 58.1) | 28.3 (44.3 / 27.7) |
  | Grounding DINO base, split on PROCTHOR_30C | **20.3** (38.3 / 18.7) | **28.1** (55.3 / 23.8) | 39.2 (58.1 / 38.5) | **46.9** (58.9 / 46.5) |
  | `procthor_30c_V1_pseudo` | 16.9 (37.0 / 15.2) | 19.8 (44.3 / 15.9) | 56.3 (63.9 / 56.0) | 26.6 (41.3 / 26.1) |
  | `procthor_30c_V2_drop_add` | 16.9 (36.5 / 15.2) | 19.0 (43.2 / 15.2) | 55.9 (62.6 / 55.7) | 26.4 (41.1 / 25.9) |
  | `procthor_30c_V3_cls_box_drop_add` | 16.2 (35.3 / 14.5) | 18.8 (42.7 / 15.1) | 55.4 (59.7 / 55.3) | 25.8 (41.0 / 25.3) |
  | `procthor_30c_V4_full` | 15.7 (33.4 / 14.1) | 18.1 (40.9 / 14.5) | 55.3 (57.9 / 55.2) | 25.5 (39.9 / 25.0) |
  | `procthor_30c_V4_full_bgneg` | 16.0 (34.9 / 14.3) | 19.0 (40.3 / 15.7) | 55.7 (59.5 / 55.5) | 26.0 (33.8 / 25.7) |
  | source, split on PROCTHOR_100C | 18.4 (30.3 / 15.7) | 19.4 (31.0 / 14.4) | 58.5 (65.1 / 57.6) | 28.3 (40.1 / 26.7) |
  | Grounding DINO base, split on PROCTHOR_100C | 20.3 (28.7 / 18.3) | 28.1 (37.8 / 23.9) | 39.2 (50.0 / 37.7) | 46.9 (52.0 / 46.3) |
  | `procthor_100c_V1_pseudo` | 17.0 (27.4 / 14.6) | 18.4 (29.9 / 13.4) | 54.9 (60.3 / 54.2) | 26.5 (36.0 / 25.2) |
  | `procthor_100c_V2_drop_add` | 16.8 (27.1 / 14.5) | 18.8 (29.7 / 14.0) | 55.0 (61.0 / 54.2) | 26.6 (36.3 / 25.3) |
  | `procthor_100c_V3_cls_box_drop_add` | 16.4 (25.5 / 14.3) | 18.9 (29.3 / 14.4) | 54.9 (59.1 / 54.3) | 26.4 (35.2 / 25.2) |
  | `procthor_100c_V4_full` | 15.3 (24.1 / 13.3) | 17.5 (27.8 / 13.0) | 53.8 (56.7 / 53.4) | 25.7 (34.5 / 24.5) |
  | `procthor_100c_V4_full_bgneg` | 16.5 (26.1 / 14.3) | 19.0 (29.5 / 14.5) | 55.3 (60.1 / 54.6) | 25.8 (33.7 / 24.8) |

  COCO AP (0.5:0.95), nyu / sunrgbd / lvis / objects365: source 11.7 / 13.6 / 40.2 / 20.4, Grounding DINO 14.0 / 22.4 /
  30.5 / 36.6. Every set favors its own training data: Detic trains on LVIS (its val images are COCO val2017), Grounding
  DINO on Objects365. Reading:
  - Embodied SL forgets on real images. Every fine-tune scores below source on nyu, lvis and objects365 (1.4 to 4.7 AP50),
    `V4_full_bgneg` included (nyu 16.0 / 16.5 against 18.4): its NYU-47 exception (Questions) does not carry over to
    `nyu_common_frequent`, which keeps the stuff classes and every class above 10 objects.
    It loses most on the classes it trains on: on nyu, PROCTHOR_30C's in-vocabulary classes drop from 40.2 to 33.4–37.0,
    the others from 16.5 to 14.1–15.2. The only gain over source is `procthor_30c_V1_pseudo` on sunrgbd, +0.4.
  - Cleaner labels forget more: `V1_pseudo` ≥ `V2` ≥ `V3` ≥ `V4_full` on every procthor_30c set, and `V4_full` is the
    lowest on every procthor_100c set. That matches
    the ProcTHOR forgetting of the trained classes (Questions). `V4_full_bgneg` recovers most of `V4_full`'s loss,
    except on objects365's in-vocabulary classes (33.8, lowest).
  - procthor_30c and procthor_100c are within 1.5 AP50 of each other: 70 more trained classes neither help nor hurt
    the static sets.
  - TIDE: on lvis the Cls error is about 1.3 for every run, because the federated ignore regions drop most
    cross-class confusions. Elsewhere, Cls is the largest error (nyu 15–24, sunrgbd 12–26, objects365 10–15).
    `procthor_30c_V4_full_bgneg` is the only fine-tune under source's Cls on nyu (15.4 against 16.6).
  NORM and Mean-Teacher were not run on them: removed on 2026-12-02, within 1.5 AP50 of source on procthor_30c and
  procthor_100c (`unsup` rows here and in `logs/old/`, scored on the 2026-11-24 eval set).

### K, K-shot sets

- **Shot pools (pipeline step 1), vocabulary-agnostic:** one pool per environment over its largest class set, which every build
  restricts to its own (`procthor_30c` or `procthor_100c`, `hssd_30c` or `hssd_80c`), as `build_eval.py` restricts the
  evaluation records. Shots are selected per class, so a smaller set's shots are the same either way.
  `config/procthor_placed20shot.yaml`: 94 PROCTHOR_100C classes, 1,880 shots, 306 scenes. `config/hssd_placed20shot.yaml`: 82 HSSD_80C
  classes, 1,442 shots, 109 scenes (`colander` and `mixing_bowl` are never placed in the train split).
- **Sim shots (pipeline step 2), N = 4, whole-frame ground truth:** `raw/procthor_placed20shot/` (1,725 of 1,880 shots) and
  `raw/hssd_placed20shot/` (1,209 of 1,442), recorded 2026-12-01 (`top_m` 12, `max_renders` 48). Failures: small objects
  hidden in fridges and containers (57 of 59 failed egg, lettuce, apple, tomato, potato and pen shots out of every
  navmesh viewpoint's line of sight); rugs, which the floor-island rule left no pose (their top lies below the
  navmesh); objects too large to frame whole from inside their room (shower, car, curtain). The last two are fixed in
  `view_proposal.py` (`_FLOOR_ABOVE_TOP_M`, `max_fill` 0.5 → 0.8) and the failed shots of every class under 20
  successful ones retried with them (`retry_placed_shots.py`, 2026-12-02), each retried shot recording its `view_proposal`. For varied views within the eval ground truth's own filters (occlusion ≤ 0.5, mesh
  visibility ≥ 0.2), visibility and framing are looser than the defaults: `min_visible_share` 0.4, `fill_sigma` 0.3,
  `n_distances` 4. The first view, the one N = 1 keeps, stays the best-scored. `raw/` is a symlink to
  `/media/datas1/hcrassou/habitat-od-raw` (the repo's disk was 98% full). The former one-view PROCTHOR_30C and HSSD_30C runs (564 and 471 of 600 verified) are
  deleted.
- **Web shots (pipeline step 2'):** `raw/procthor_web/` and `raw/hssd_web/`, relabelling since 2026-12-01 16:49 with every PROCTHOR_100C
  or HSSD_80C class in the joint prompt, from the former PROCTHOR_30C and HSSD_30C runs' downloads (735 of 743 and 648 of
  682 labelled then), the other classes downloaded afresh.
- **N = 4 smoke test** (`small_k_shots.yaml` with `views_per_object` 4, `top_m` 8, `max_renders` 48): all 5 shots got 4
  views. The alarm clock's, apple's and chair's span 110° or more of bearing; the television's and the sofa's, against
  its wall, about 45°, two bearings at two distances.
- **Smoke tests:** placed, 5 of 5 shots verified (`kshot_pipeline.md`, Smoke test); web, 87 of 90 images labelled (`kshot_pipeline.md`, Web
  shots).
- **Build (pipeline step 3):** `build_shots.py` writes both splits. `procthor_30c_web` (735 frames: 735 K-region boxes, 2,583 in all)
  and `procthor_100c_web` are built, the other 6 datasets once their pools are recorded. `main.py` picks K, N and the
  draw, and trains on either split of `procthor_30c_web` at K = 5 (60-step check, no evaluation). On those 150 frames,
  K regions has 150 boxes and all regions 500.
- **Train (pipeline step 4), `ffsod` and `fed` only (2026-12-02):** `config/r50_procthor_30c_ffsod.yaml` is Foundational FSOD's
  detfedloss run (`~/fta-coco-fsod/foundational_fsod`) on R50: backbone and proposals frozen, the parameters named
  `roi_heads` trained (`SOLVER.FINETUNE_MODEL_KEYWORDS`), box regression on, AdamW at 3.75e-6, batch 8, 8,000
  iterations, and `FederatedDeticCascadeROIHeads`' loss (`meta_arch.py::federated_class_weights`): a proposal matched to
  no box is a negative for its frame's absent classes and its labelled ones, those with an unlabelled instance there
  excepted. Checked on CPU on two frames of each `procthor_30c_placed` split.
- **Not implemented:** `placed_pseudo`'s fields and O. `tfa_rows`, `tfa` and `tfa_imprint`
  were dropped.
- **Block 1 (2026-12-02/03, K = 10, N = 1, seed 0, before the proposal fix, `logs/old/tfa_pre_fix/`):** test AP, the source at 39.6 (PROCTHOR_30C):

  | negatives | placed, one box | placed, full frame | web, one box | web, full frame |
  |---|---|---|---|---|
  | `bgneg` | 43.6 | 58.8 | 38.6 | 38.8 |
  | `fed` | 48.8 | 59.1 | 37.4 | 36.9 |

  `fed` beats `bgneg` by 5.2 with one box and ties with full frames, where no box is unlabelled. Full frame beats one
  box by 10 on the same 299 frames (1,276 boxes against 299): Miss 6.6 → 1.3, Cls 8.9 → 5.2, the gain on the classes
  one box left weakest (pillow +52 AP50, counter top +29, vase, soap bottle, bowl +22). One-box runs peak on val at
  2,000 iterations and then fall; full-frame runs gain to 8,000. Web shots stay at or under source on test. PROCTHOR_100C:
  one box `bgneg` 33.9 val (source 30.1), 32.5 test; the other three runs were stopped on 2026-12-03 (proposal fix).
- **Proposal fix (2026-12-03):** every run above trained on the frozen teacher's eval-mode proposals, CenterNet2's
  test top-k (256 per frame), where Foundational FSOD trains on its frozen generator's training top-k (2,000, of which
  the ROI heads sample 512). `CustomFT_Detic`'s teacher generator now follows the model's mode; inference is unchanged.
  Reruns in `logs/tfa/`: one box `fed` 51.1 test AP at 8,000 iterations against 48.8 before (val 52.9, 53.4 at
  2,000), `bgneg` 51.2 val AP at 2,000 iterations against 49.1 before; Miss 6.6 → 2.6 and 7.1 → 2.0, Bkg 3.4 → 5.0 and
  3.7 → 6.0.

## Questions

Per-class numbers from each run's `class_table.csv`, AP50 at the last evaluation against iteration 0.
 
- **Why do more than 10 classes lose 10+ AP in `V1`?** 
- **Why do some classes still lose with a perfect labeler V4?**
- **Why does every fine-tune forget NYU-47, and why does `V4_full_bgneg` not?** 
- **What explains the gap between V2 and V3 ?** 
- **Shot views vs test views:** test frames come from frontier exploration at a fixed camera tilt. Pitched,
  canonical teleport views are a distribution shift. An ablation could restrict proposals to the agent's own tilt.
- **R50 vs Swin-B:** the schedule comes from Swin-B. `procthor_train20sc_collection.yaml`'s detector is Swin-B.
  Hardness ranking and fine-tuning must use the same model.
- **Classes with fewer than K distinct assets** (PROCTHOR_30C's basket ball and toilet have 2) repeat an asset from
  another scene (`kshot_pipeline.md`, step 1); TFA's novel classes have no such duplicates.
- **Objects vs views:** views of one object share its room, background and neighbours, so N views are worth less than
  N objects. `views` and (5, 4) vs (20, 1) measure by how much. Multi-view instance captures exist for instance
  detection (HR-InsDet, Shen et al. NeurIPS 2023: 24 views per instance), but no category-level few-shot detection
  protocol with K objects × N views was found.
- **Heights in Select views:** the N views come from one sensor height (`kshot_pipeline.md`, view proposal step 8). Pooling every height's verified views
  would add vertical diversity, at up to 3× the renders.
- **Online vs K-shot labels:** the online oracle annotates mapped objects with their ground truth's masks, but its
  views are the map's retrieved views, from the agent's trajectory. The K-shot views are teleported. `V5_annotate` at
  ρ = 1 vs the K-shot set of equal labels separates where the objects come from and where their views come from.

## Next experiments

Priority: K, then T, then O.

- **K, K-shot sets (priority 1), in Foundational FSOD's design (decided 2026-12-02):** one recipe, `ffsod`
  (`config/r50_procthor_30c_ffsod.yaml`), varied only along the negatives and the labels beyond the K boxes; the
  zero-shot source model, every run's iteration 0, is the floor. Foundational FSOD found the negatives, not the trained
  layers, decide few-shot fine-tuning of an open-vocabulary detector, so the other trained-parameter choices and
  positive-only runs are dropped. Web shots are left out of the plan since 2026-12-03 (block 1: at or under source);
  their code and datasets stay. Runs `r50_<set>_ffsod_placed[_full]_k<K>n<N>_<negatives>[_s<seed>]`, PROCTHOR_30C first:

  | block | runs | measures |
  |---|---|---|
  | 1 (K = 10, N = 1, seed 0) | {one box, `_full`} × {`bgneg`, `fed`}, rerun with the proposal fix; PROCTHOR_100C's four | `fed` − `bgneg`: Foundational FSOD's result, `fed` its oracle; `_full` − one box: what labelling every region of the same frames adds |
  | `placed_pseudo` | `ffsod_placed_pseudo_k10n1_fed`: the placed frames with Grounding DINO's presence fields | the cost of detector-made negatives, which an agent without ground truth would have |
  | 2 | the better negatives at K ∈ {1, 5, 10} (N = 1) and at N = 4 (K = 10), 500 × K iterations | the K curve; more views of the same objects for the same oracle labels |
  | R | the block 1 and 2 runs read for per-class claims, seeds 1 and 2 | seed variance |

  The `embodied_sl` K = 10 runs (positive-only, one box and full frame, `logs/old/*_k10n1_eval_2026-11-24`) link K to
  V's recipe.
- **T, `ffsod` on the embodied variants (priority 2):** `V1_pseudo` and `V3_cls_box_drop_add` trained with K's recipe,
  with `bgneg` and `fed` negatives, against their `embodied_sl` runs and the full fine-tunes, and their forgetting on S.
  T matching the full fine-tunes on ProcTHOR without forgetting on S makes it the reference recipe. `fed` takes a
  frame's absent classes from its house's map (`<scene>/predictions.json`): a proposal matched to no box is a negative
  only for the classes the map has no object of. Its wrong negatives are the map's missed classes, scored against the
  ground-truth map's absent classes as the oracle. Needs the variants' federated fields, from the map, in
  `build_dataset.py`. **Negative purity, before the `bgneg` runs:** the share of the sampled negatives (512 proposals
  per frame, at most 25% positive) at IoU ≥ 0.5 with a `V4_full` ground-truth box, on `V1_pseudo`'s frames: a few
  percent, usable; 20% or more, only `fed` stands. Replaces the 2026-11 plan of TFA's `tfa_rows` and `tfa`.
- **O, online annotation (`V5_annotate`, priority 3):**
  The K-shot sets assume an oracle that knows where every object of every class is. In the online setting, the agent
  only knows what it mapped: it explores, pseudo-labels every object of its map, and asks the oracle about a fraction of
  them. It is the same unit as the K-shot sets (one object, its views, one oracle label), so the two compare at an equal
  number of oracle labels.

  **Source:** the embodied SL train records (`habitat_embodied_sl/explore_train.py`, `procthor_train20sc`). The same
  exploration, concept-graph objects, classification and retrieved views (steps 1 to 5.1 of
  `habitat_embodied_sl/README.md`) are reused, so this needs no new simulation. An object's views are its retrieved
  views (`retrieval.k`, 10), selected by the same `greedy_coverage` as the shots' N views.

  **Steps,** one more object-view variant of `habitat_embodied_sl/build_dataset.py` (5.4), `V5_annotate`:
  1. **Pseudo-label everything.** Every kept object takes its classified class (4, as `V1_pseudo`).
  2. **Select.** Per scene, the ⌈ρ · n⌉ highest-ranked of its n objects go to the oracle, with ρ = `annotate_fraction`
     (0.1). The ranking is the variant's `selection`:
     - `random`;
     - `uncertainty`: entropy of the object's class probabilities (4.4's mean view probabilities, size-masked);
     - `novelty`: 1 − the largest cosine between its region embedding and the vocabulary's text embeddings, so objects
       unlike every known class (a class outside the prompt, or a poorly recognized one) come first;
     - `disagreement`: spread of its views' class probabilities around their mean (ViewAL's viewpoint entropy, Siddiqui
       et al. CVPR 2020), so objects whose views disagree come first.
  3. **Annotate.** A selected object takes what the oracle can say about it, the recovery steps of 5.3 applied to it
     alone. An object matching no ground truth is dropped (5.3.1). A matching one takes its ground truth's class (5.3.2)
     and masks (5.3.4), as the placed shots' oracle boxes. Ground truth the agent never mapped (5.3.3) is not added: the
     agent can't ask about an object it doesn't know. The class-only oracle (5.3.2 without 5.3.4, the agent's own masks)
     is an ablation.
  4. Unselected objects keep their pseudo class and views.

  **Train** as the embodied SL variants (`main.py`, `balanced_loader`, `PositiveOnlyDeticCascadeROIHeads`): the agent
  has no exact negatives, since anything it didn't map or didn't ask about may be present. The K-shot comparison point
  is then positive-only at the K whose K · |C| oracle labels are closest to the variant's B = Σ_scenes ⌈ρ · n⌉.

  **Runs:** `V5_annotate` for each `selection` and ρ ∈ {0.05, 0.1, 0.2}, with `V1_pseudo` (ρ = 0) and
  `V3_cls_box_drop_add` (ρ = 1, without 5.3.3's added objects) at either end. Classes are no longer balanced: a class
  gets as many annotated objects as the selection picks among those mapped, possibly none. Results are reported per
  group of annotated objects per class (0, 1 to 4, 5 or more), alongside the number of classes with at least one.

  **Online proper,** later: selection runs during exploration on the agent's live map, and the exploration policy
  steers toward the objects it would select (`HybridFrontierAgent`), so the budget is also measured in agent steps.

**Optional** (`ROADMAP.md`):

- **R, seed repeats:** `V1_pseudo` and `V4_full` (and the best T run) rerun with seeds 1 and 2, every other setting the
  reference's. A class's AP50 change counts only beyond its spread over the three seeds: a class with 1 to 6 test boxes
  moves 10+ AP on one box. Needed before answering the per-class Questions.
- **B, fewer classes:** the reference and source restricted to the classes with ≥ 3 (or ≥ 5) training objects and test
  boxes (`core33`, `core16`), so classes with 1–2 test boxes stop adding noise (needs a `kept_classes` key).
- **H, hssd variant:** collect and test on HSSD scenes instead.

## Appendix
 
**A, background drift after fine-tuning (formerly N, unlabelled proposals; set aside 2026-11-24 for S and T).**
Measured 2026-11-24 on procthor_30c and procthor_100c `V1` against its iteration 0 (the source), one class per box, score ≥ 0.3. Positive-only training lifts the frozen teacher's proposals it never labels.
Background boxes (IoU < 0.1 with every ground truth) per frame go 1.92 → 11.73 (procthor_30c), 1.79 → 5.81
(procthor_100c) and 11.9 → 32.5 (NYU-47), Loc boxes 1.25 → 6.82 (procthor_30c), while true positives go 2.26 → 3.30. Of
procthor_30c's final background boxes, 85% scored < 0.3 at iteration 0 (the same proposal, IoU ≥ 0.9) and 17% lie on
an object outside its 30 classes (a procthor_100c box). The sigmoid BCE already pushes every other class down on a
matched box, but that push is ∝ σ ≈ 0.01 against the pull-up's 1 − σ, through shared weights, and no unmatched box
has a target. On ProcTHOR the lift is mostly a uniform shift; on NYU-47 the ranking falls (recall at the source's box
count 0.36 → 0.30).
Fixes considered:
| fix | what | status |
|---|---|---|
| calibration | each run's threshold fit on its train frames, label-free, to the source's boxes per frame at 0.3 (procthor_30c 0.54, procthor_100c 0.43): `V1` beats source, precision/recall 0.35/0.52 → 0.42/0.61 (procthor_30c), 0.32/0.42 → 0.41/0.56 (procthor_100c); AP unchanged, NYU-47 not fixed | measured; report every run at it |
| weight averaging (WiSE-FT) | α · fine-tuned + (1 − α) · source weights, α ∈ {0.25, 0.5, 0.75}, scored on the test set and NYU-47 | no training |
| map-complement negatives | per train frame, every resolved object projected (`keep_foreground`'s raytrace, before its filters) and every detection: proposals neither explains are background, those near an unexplained detection ignored, no structure geometry; negative purity against `V4_full`'s ground truth ≥ 0.95 before training | needs a frame-level build variant |
| full-frame pseudo labels | the same projected objects with their map classes, trained with Detic's own ROI heads (as `V4_full_bgneg`), a pseudo-labelled `V4_full_bgneg` (SEAL, arXiv 2112.01001) | same build variant |
| IoU objectness head | class-agnostic head on the teacher's frozen features regressing each proposal's IoU with the nearest projected object (OLN), multiplied into the score: background and Loc boxes, free of the map's class errors | same build variant |
| fewer trained parameters | backbone frozen, or prompt/LoRA tuning only: against NYU-47's ranking loss; its extreme, the class weights alone, is T | config change; T first |
| embedding distillation | unmatched proposals' box embeddings kept at the frozen source's (cosine), so every vocabulary keeps its ranking, not only the trained classes | needs a frozen ROI-head copy |
| contrastive | multi-positive InfoNCE over one map object's views, zero-IoU proposals as negatives (EDAOD, arXiv 2506.21860) | secondary |
| replay | LVIS batches (COCO train2017 images, `lvis_v1_train.json`, both on disk) mixed into training, as Detic co-trains | last resort for NYU-47; the baselines would need it too |
A frame-level variant combining map-complement negatives, full-frame pseudo labels and ignore regions
(`V1_pseudo_frames`) was built on 2026-11-24 and reverted before training, in favour of T, which keeps the object-view
format.
Dropped: class-presence negatives (classes no map object of the house has among its top-k: top-1 marks 15.1 of 30
classes absent per procthor_30c house, 35% of them present, 23% of the ground-truth boxes pushed down; top-5 3.4 of 30,
9%, 1%; and never the trained classes); ranking across proposals (unsafe on object views, another object of the class
likely unlabelled in the frame; made safe, it is map-complement negatives); Mean-Teacher self-training (its EMA
teacher inflates with the student, `unsup_mean_teacher` ≈ source); a frozen LVIS background gate, √(`V1` × the
source's top score on the same proposal) (AP50_OCPP 45.6 → 44.7 procthor_30c, 29.5 → 28.9 procthor_100c, NYU-47
+0.2 to +0.4: the source's background is weak there, and `MULT_PROPOSAL_SCORE` already gates by a frozen LVIS
proposal score); distilling class probabilities (pins the source's weak background, which calibration already
matches at the threshold).
