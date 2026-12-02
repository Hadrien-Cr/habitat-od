# Embodied SL experiments (R50, procthor8)
 
`procthor8` is the run name of `procthor8_collection.yaml` and `procthor8_test.yaml`, which since 2026-11-19 cover 16
train and 16 test houses (`outputs/procthor8/launch.sh`'s `TRAIN`/`TEST`), not 8; `unsup` marks methods that use no
label. A run's previous logs are deleted before it is rerun. The K-shot sets from simulator and web shots are planned in
`habitat_fewshot_od/experiment_readme.md`, in the same format, and the overall plan is `ROADMAP.md`.

**Naming**, shared by `habitat_embodied_sl/experiment_readme.md`, `habitat_fewshot_od/experiment_readme.md` and `ROADMAP.md`:
- **Experiments** have one letter each: V train variants, S static real datasets, T last-layer fine-tuning, K K-shot
  sets, O online annotation, R seed repeats, B fewer classes, H HSSD-HAB.
- **Symbols:** C is the class set (`vocab_name`, e.g. `PROCTHOR30`, written `procthor30` in names), K the labelled
  objects per class, N the views per object.
- **Datasets** are `datasets/<set>_<source>/`. The sources are the embodied variants `V1_pseudo`, `V2_drop_add`,
  `V3_cls_box_drop_add`, `V4_full` and `V5_annotate` (`build_dataset.py`), the shot pools `sim` and `web`
  (`build_shots.py`), and `eval`, the val and test splits (`build_eval.py`). K-shot subsets are drawn when a split is
  loaded (`ObjectViewsDataset`'s `shots`, `views` and `shot_seed`), not built.
- **Runs** are `<backbone>_<set>_<method>[_<source>][_k<K>[n<N>]][_<negatives>][_s<seed>]`, after their config
  `config/<run>.yaml`, and log to `logs/<run>/`. For example: `r50_procthor30_tfa_rows_V1_pseudo_fed`,
  `r50_hssd30_tfa_sim_k5n4_fed_s1`.
  - **Methods:** `source` (no training); `unsup_norm` and `unsup_mean_teacher` (no labels); `embodied_sl` (the ROI
    heads on a frozen teacher's proposals, V's recipe); `tfa_rows` (the class rows only); `tfa` (TFA's last layer:
    the box feature's projection into CLIP space and the box regressor); `tfa_imprint` (`tfa` from imprinted class
    rows); `ffsod` (every ROI head, as Foundational FSOD).
  - **Negatives** say what a proposal matched to no labelled box is trained as. No suffix means positive-only: it is
    never a negative. `bgneg` makes it background for every class. `fed` makes it background only for the classes
    known to be absent from its frame: from the house's map (embodied), the simulator (`sim`) or Grounding DINO
    (`web`).
  - **Seeds:** seed 0 has no suffix.
 
## Experiments done
 
**Sampling changed on 2026-12-01:** object views are now drawn object-wise, each with weight N_c^−0.5 / V_o (N_c its
class's objects, V_o its object's views), so every object of a class is as likely. Every run below was trained before,
with view-wise weights N_c^−0.5, which drew an object in proportion to its views: compare a new run with them only
through R's rerun of `V3_cls_box_drop_add`. `V4_full`, shuffled frames, is unaffected. The loader also draws each epoch
afresh instead of replaying the first, which changes none of these runs: each drew 4,000 samples from 4,983 or more.

**Data (recollected 2026-11-19, 94 classes):** recorded in `raw/procthor8/`, built into one dataset per variant,
`datasets/procthor8_<variant>/`, and tested on `datasets/procthor8_test/`, named in the training configs' `DATASETS` as
registered splits (`procthor8_V2_drop_add_object_ds`, `procthor8_V4_full_train`, `procthor8_test_test`). Test set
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
| `r50_procthor8_source` | 33.6 | 16.4 | 1.6 | 1.2 | 3.9 | 1.2 | 50.7 | 4.5 | **28.2** | **9.5** | 5.7 | **1.8** | 6.2 | 1.9 | 40.9 | **8.4** |
| `r50_procthor8_unsup_norm` | 33.3 | 15.6 | 1.6 | 1.3 | 3.8 | 1.1 | 52.4 | **3.3** | 27.1 | 9.6 | 5.4 | **1.8** | 5.8 | 2.1 | 40.7 | 8.8 |
| `r50_procthor8_unsup_mean_teacher` | 35.4 | 18.3 | 2.1 | 1.4 | 4.1 | 0.8 | 46.8 | 4.8 | 27.5 | 10.1 | 6.4 | **1.8** | 6.7 | **1.8** | 39.3 | 8.8 |
| `r50_procthor8_embodied_sl_V1_pseudo` | 34.7 | 15.8 | 2.7 | 1.3 | 5.2 | **0.4** | 44.9 | 5.3 | 25.3 | 11.1 | 6.1 | 1.9 | 6.1 | 1.9 | 39.4 | 9.2 |
| `r50_procthor8_embodied_sl_V2_drop_add` | 37.5 | 16.8 | 2.5 | 1.7 | 4.4 | 0.5 | 44.1 | 4.8 | 25.6 | 10.5 | 6.2 | 2.0 | 6.0 | **1.8** | 40.1 | 9.1 |
| `r50_procthor8_embodied_sl_V3_cls_box_drop_add` | 46.5 | 9.8 | 2.4 | 1.4 | 4.8 | 0.5 | 40.7 | 4.7 | 25.7 | 10.4 | 6.1 | 2.1 | 5.7 | 1.9 | 39.8 | 9.2 |
| `r50_procthor8_embodied_sl_V4_full` | 50.0 | **7.0** | 2.9 | 1.6 | 6.6 | 0.5 | 38.9 | 4.2 | 24.0 | 10.3 | 5.9 | 2.1 | 5.8 | 1.9 | **39.1** | 9.0 |
| `r50_procthor8_embodied_sl_V4_full_bgneg` | **57.0** | 12.2 | **1.4** | **0.9** | **1.8** | 0.7 | **35.0** | 3.5 | 27.6 | 10.4 | **5.2** | 1.9 | **5.2** | 2.6 | 39.4 | 9.9 |
 
The same with one class per proposal (OCPP, `eval_utils.one_class_per_proposal`): Detic's box regression is
class-agnostic, so per-class NMS at score 0.02 emits each box once per class (source's 200,702 test detections are
35,653 boxes); OCPP keeps each box once, under its top-scored class, as an agent acting on one label per object would.
 
| run | test AP50_OCPP | dAP50_OCPP/Cls | dAP50_OCPP/Loc | dAP50_OCPP/Both | dAP50_OCPP/Bkg | dAP50_OCPP/Miss | dAP50_OCPP/FP | dAP50_OCPP/FN | NYU-47 AP50_OCPP | dAP50_OCPP/Cls | dAP50_OCPP/Loc | dAP50_OCPP/Both | dAP50_OCPP/Bkg | dAP50_OCPP/Miss | dAP50_OCPP/FP | dAP50_OCPP/FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `r50_procthor8_source` | 25.7 | 51.2 | 2.4 | 0.7 | **1.5** | 1.4 | 12.7 | 36.7 | **25.4** | 22.8 | 5.7 | 1.5 | 4.9 | 2.1 | 24.0 | 18.2 |
| `r50_procthor8_unsup_norm` | 25.8 | 48.9 | 2.2 | 0.9 | 1.6 | 1.2 | 14.0 | 34.5 | 24.1 | 22.9 | 5.5 | **1.4** | 4.7 | 2.3 | 23.6 | 18.6 |
| `r50_procthor8_unsup_mean_teacher` | 24.0 | 54.6 | 3.0 | **0.6** | 1.7 | **0.4** | 14.5 | 33.9 | 24.7 | 22.2 | 6.1 | 1.5 | 4.9 | **1.9** | 24.1 | 16.5 |
| `r50_procthor8_embodied_sl_V1_pseudo` | 28.7 | 44.7 | 3.6 | 0.7 | 2.3 | 0.9 | 14.5 | 30.1 | 22.8 | 22.6 | 6.0 | 1.5 | 4.8 | 2.1 | 25.0 | **16.3** |
| `r50_procthor8_embodied_sl_V2_drop_add` | 31.0 | 41.2 | 3.4 | 1.0 | 2.6 | 0.6 | 17.2 | 28.8 | 22.9 | 21.7 | 6.2 | 1.6 | 4.7 | 2.0 | 25.0 | 17.2 |
| `r50_procthor8_embodied_sl_V3_cls_box_drop_add` | 42.9 | 24.8 | 3.3 | 1.1 | 4.6 | 0.9 | 17.4 | 24.0 | 22.9 | 21.8 | 6.1 | 1.7 | 4.6 | 2.2 | 24.8 | 17.9 |
| `r50_procthor8_embodied_sl_V4_full` | 46.9 | **22.2** | 3.5 | 1.3 | 5.6 | 1.1 | 18.9 | **18.9** | 22.0 | **20.8** | 5.9 | 1.8 | 4.6 | 2.2 | 25.2 | 16.6 |
| `r50_procthor8_embodied_sl_V4_full_bgneg` | **52.8** | 29.3 | **1.7** | 0.9 | 1.7 | 2.0 | **10.9** | 26.2 | 24.2 | 24.5 | **5.1** | 1.6 | **4.2** | 3.0 | **22.4** | 21.3 |
 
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
  Split into classes in and out of `CLASS_LABELS_PROCTHOR100` in Questions below: the trained classes forget most.
- **Reading AP:** box regression is not trained and proposals come from the frozen teacher, so AP75 and above measure
  the source's localization; AP50 and per-class AP50 (`class_ap.png`, `class_table.csv`) measure what is trained. A
  class with one test box detected at IoU 0.90 to 0.95 scores exactly 90 AP.
## Questions
 
Per-class numbers from each run's `class_table.csv`, AP50 at the last evaluation against iteration 0.
 
- **Why do more than 10 classes lose 10+ AP in `V1`?** 
- **Why do some classes still lose with a perfect labeler V4?**
- **Why does every fine-tune forget NYU-47, and why does `V4_full_bgneg` not?** 
- **What explains the gap between V2 and V3 ?** 
## Next experiments
 
Priority: S (finish the static real datasets' evaluation), then T. The rest after.
 
- **S, static real datasets (priority 1; first pass done 2026-11-25):** score source, Grounding DINO and embodied SL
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

  EgoObjects has install and build instructions only (not downloaded). Every run in `habitat_embodied_sl/logs/*_static/`
  (`outputs/static_eval/`'s queue) scores the four `*_common_frequent` sets only. Below: AP50, then (in parentheses) the mean per-class
  AP50 of the classes in / out of the run's training vocabulary (`CLASS_LABELS_PROCTHOR30`: 16, 13, 11, 10 of each set's
  classes; `CLASS_LABELS_PROCTHOR100`: 37, 29, 37, 36):
  | run | nyu | sunrgbd | lvis | objects365 |
  |---|---|---|---|---|
  | source, split on PROCTHOR30 | 18.4 (40.2 / 16.5) | 19.4 (44.7 / 15.5) | **58.5** (68.1 / 58.1) | 28.3 (44.3 / 27.7) |
  | Grounding DINO base, split on PROCTHOR30 | **20.3** (38.3 / 18.7) | **28.1** (55.3 / 23.8) | 39.2 (58.1 / 38.5) | **46.9** (58.9 / 46.5) |
  | `procthor30_V1_pseudo` | 16.9 (37.0 / 15.2) | 19.8 (44.3 / 15.9) | 56.3 (63.9 / 56.0) | 26.6 (41.3 / 26.1) |
  | `procthor30_V2_drop_add` | 16.9 (36.5 / 15.2) | 19.0 (43.2 / 15.2) | 55.9 (62.6 / 55.7) | 26.4 (41.1 / 25.9) |
  | `procthor30_V3_cls_box_drop_add` | 16.2 (35.3 / 14.5) | 18.8 (42.7 / 15.1) | 55.4 (59.7 / 55.3) | 25.8 (41.0 / 25.3) |
  | `procthor30_V4_full` | 15.7 (33.4 / 14.1) | 18.1 (40.9 / 14.5) | 55.3 (57.9 / 55.2) | 25.5 (39.9 / 25.0) |
  | `procthor30_V4_full_bgneg` | 16.0 (34.9 / 14.3) | 19.0 (40.3 / 15.7) | 55.7 (59.5 / 55.5) | 26.0 (33.8 / 25.7) |
  | source, split on PROCTHOR100 | 18.4 (30.3 / 15.7) | 19.4 (31.0 / 14.4) | 58.5 (65.1 / 57.6) | 28.3 (40.1 / 26.7) |
  | Grounding DINO base, split on PROCTHOR100 | 20.3 (28.7 / 18.3) | 28.1 (37.8 / 23.9) | 39.2 (50.0 / 37.7) | 46.9 (52.0 / 46.3) |
  | `procthor100_V1_pseudo` | 17.0 (27.4 / 14.6) | 18.4 (29.9 / 13.4) | 54.9 (60.3 / 54.2) | 26.5 (36.0 / 25.2) |
  | `procthor100_V2_drop_add` | 16.8 (27.1 / 14.5) | 18.8 (29.7 / 14.0) | 55.0 (61.0 / 54.2) | 26.6 (36.3 / 25.3) |
  | `procthor100_V3_cls_box_drop_add` | 16.4 (25.5 / 14.3) | 18.9 (29.3 / 14.4) | 54.9 (59.1 / 54.3) | 26.4 (35.2 / 25.2) |
  | `procthor100_V4_full` | 15.3 (24.1 / 13.3) | 17.5 (27.8 / 13.0) | 53.8 (56.7 / 53.4) | 25.7 (34.5 / 24.5) |
  | `procthor100_V4_full_bgneg` | 16.5 (26.1 / 14.3) | 19.0 (29.5 / 14.5) | 55.3 (60.1 / 54.6) | 25.8 (33.7 / 24.8) |

  COCO AP (0.5:0.95), nyu / sunrgbd / lvis / objects365: source 11.7 / 13.6 / 40.2 / 20.4, Grounding DINO 14.0 / 22.4 /
  30.5 / 36.6. Every set favors its own training data: Detic trains on LVIS (its val images are COCO val2017), Grounding
  DINO on Objects365. Reading:
  - Embodied SL forgets on real images. Every fine-tune scores below source on nyu, lvis and objects365 (1.4 to 4.7 AP50),
    `V4_full_bgneg` included (nyu 16.0 / 16.5 against 18.4): its NYU-47 exception (Questions) does not carry over to
    `nyu_common_frequent`, which keeps the stuff classes and every class above 10 objects.
    It loses most on the classes it trains on: on nyu, PROCTHOR30's in-vocabulary classes drop from 40.2 to 33.4–37.0,
    the others from 16.5 to 14.1–15.2. The only gain over source is `procthor30_V1_pseudo` on sunrgbd, +0.4.
  - Cleaner labels forget more: `V1_pseudo` ≥ `V2` ≥ `V3` ≥ `V4_full` on every procthor30 set, and `V4_full` is the
    lowest on every procthor100 set. That matches
    the ProcTHOR forgetting of the trained classes (Questions). `V4_full_bgneg` recovers most of `V4_full`'s loss,
    except on objects365's in-vocabulary classes (33.8, lowest).
  - procthor30 and procthor100 are within 1.5 AP50 of each other: 70 more trained classes neither help nor hurt
    the static sets.
  - TIDE: on lvis the Cls error is about 1.3 for every run, because the federated ignore regions drop most
    cross-class confusions. Elsewhere, Cls is the largest error (nyu 15–24, sunrgbd 12–26, objects365 10–15).
    `procthor30_V4_full_bgneg` is the only fine-tune under source's Cls on nyu (15.4 against 16.6).
  Still to run: NORM and Mean-Teacher (`adapt.py --method norm|mt`) on the same sets.
- **T, last-layer fine-tuning (TFA, arXiv 2003.06957; priority 2):** the embodied variants trained with TFA's recipe,
  which K's shots use too (`habitat_fewshot_od/experiment_readme.md`, Appendix, Train). `tfa_rows` freezes everything but the
  class rows. The backbone, proposal generator, box head and its projection into CLIP space stay the source's, so the
  student is the teacher and needs no copy; the class rows, initialized from the classes' CLIP text embeddings
  (94 × 512), are the only trained parameters. Classes outside the trained set keep the source's text embeddings and features, so a static set's classes out
  of `CLASS_LABELS_PROCTHOR30` score as the source does by construction. TFA fine-tunes at SGD lr 0.001, batch 16,
  for 40,000 (VOC 10-shot) to 160,000 (COCO 10-shot) iterations; here lr 0.001 for about 10,000 iterations, checked on val.
  `tfa`, TFA's own last layer, also trains the projection and the box regressor, so it can forget.
  The train data keeps its current format, one labelled object (region) per image, as TFA's few-shot images keep one
  class's boxes and leave the other objects unlabelled, and TFA trains well on them. No new build variant: the work is
  `CustomFT_Detic`, moved to `common/vision/` and training the parameters its method names, without the teacher copy.
  Runs `r50_<set>_tfa_rows_<variant>[_bgneg|_fed]`, then the best of them with `tfa`:
  | run | train data | trained | negatives |
  |---|---|---|---|
  | `tfa_rows_V1_pseudo` | `V1_pseudo` | `tfa_rows` | none (positive-only) |
  | `tfa_rows_V1_pseudo_bgneg` | `V1_pseudo` | `tfa_rows` | `bgneg`, as TFA |
  | `tfa_rows_V3_cls_box_drop_add` | `V3_cls_box_drop_add` | `tfa_rows` | none |
  | `tfa_rows_V3_cls_box_drop_add_bgneg` | `V3_cls_box_drop_add` | `tfa_rows` | `bgneg` |
  | `tfa_rows_V4_full` | `V4_full` | `tfa_rows` | none |
  | `tfa_rows_V4_full_bgneg` | `V4_full` | `tfa_rows` | `bgneg`, sound: every object labelled |
  | `tfa_rows_V1_pseudo_fed` | `V1_pseudo` | `tfa_rows` | `fed`: background for the classes absent from its house's map only |
  | `tfa_rows_V3_cls_box_drop_add_fed` | `V3_cls_box_drop_add` | `tfa_rows` | `fed` |
  | `tfa_<best>` | the best data above | `tfa` | the best negatives above |
  Scored as every run: test AP50 and AP50_OCPP, TIDE, the static `*_common_frequent` sets (S), at the calibrated threshold
  (Appendix A). T matching the full fine-tunes on ProcTHOR without forgetting on the static sets makes it the reference recipe and
  the full fine-tunes its ablation; T well below them (`tfa_rows_V3_cls_box_drop_add` under `V3`'s 46.5 AP50) means the box head's adaptation
  to ProcTHOR's renders carries the gain. `_bgneg` against positive-only on `V1` is what wrong negatives cost once the
  features are frozen.
  **Federated negatives (arXiv 2312.14494's federated fine-tuning):** an unmatched proposal is a negative only for the
  classes its house's map (`<scene>/predictions.json`) has no object of, and gets no gradient for the others: `_bgneg`'s
  objectness on views whose other objects are unlabelled. Wrong negatives are the map's missed classes; scored against
  the ground-truth map's absent classes as the oracle. `_fed` between positive-only and `_bgneg` on `V1`/`V3` is what
  sound negatives recover of `V4_full_bgneg`'s +7.0 AP.
  **Negative purity, before the `_bgneg` runs:** TFA's sampler (512 proposals per frame, at most 25% positive) on
  `V1_pseudo`'s frames; the share of its negatives at IoU ≥ 0.5 with a `V4_full` ground-truth box. A few percent: TFA's
  negatives are usable as they are; 20% or more: only the positive-only runs stand.
- **K, K-shot sets (replaces data volume D; with `habitat_fewshot_od/experiment_readme.md`'s K, which draws the same K from
  simulator and web shots):** the object-view variants cut to K objects per class, K ∈ {1, 5, 10, 20, all}, every
  retrieved view of a chosen object kept unless N is named. They are drawn as TFA draws its few-shot sets (arXiv
  2003.06957: each K extends the smaller K's draw), 3 draws per K (TFA: 10 on COCO, 30 on VOC): seed 0 keeps the
  pool's own order, seeds 1 and 2 shuffle it. TFA's K counts boxes, one per object; here an object brings its ~10
  views, so K counts objects. Trained with T's recipe, then with the best full fine-tune: AP50 and AP50_OCPP against
  K, on the test set and the static sets. Runs `r50_<set>_<method>_<variant>_k<K>[_<negatives>][_s<seed>]`, drawn at
  loading by `DATASETS.SHOTS`, `VIEWS` and `SHOT_SEED` (not `V4_full`, whose frames are views of no object). AP against the number of
  train houses (a `train_scenes` key) only if K leaves a question open.
- **R, seed repeats:** `V1_pseudo` and `V4_full` (and the best T run) rerun with seeds 1 and 2, every other setting the
  reference's. A class's AP50 change counts only beyond its spread over the three seeds: a class with 1 to 6 test boxes
  moves 10+ AP on one box. Needed before answering the per-class Questions.
- **B, fewer classes:** the reference and source restricted to the classes with ≥ 3 (or ≥ 5) training objects and test
  boxes (`core33`, `core16`), so classes with 1–2 test boxes stop adding noise (needs a `kept_classes` key).
- **H, hssd variant:** collect and test on HSSD scenes instead.
- **V, train variants (done 2026-11-20, above):** `r50_procthor8_embodied_sl_<variant>`, one config each, named `V<i>_` and the fixes applied to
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
 
## Appendix
 
**A, background drift after fine-tuning (formerly N, unlabelled proposals; set aside 2026-11-24 for S and T).**
Measured 2026-11-24 on procthor30 and procthor100 `V1` against its iteration 0 (the source), one class per box, score ≥ 0.3. Positive-only training lifts the frozen teacher's proposals it never labels.
Background boxes (IoU < 0.1 with every ground truth) per frame go 1.92 → 11.73 (procthor30), 1.79 → 5.81
(procthor100) and 11.9 → 32.5 (NYU-47), Loc boxes 1.25 → 6.82 (procthor30), while true positives go 2.26 → 3.30. Of
procthor30's final background boxes, 85% scored < 0.3 at iteration 0 (the same proposal, IoU ≥ 0.9) and 17% lie on
an object outside its 30 classes (a procthor100 box). The sigmoid BCE already pushes every other class down on a
matched box, but that push is ∝ σ ≈ 0.01 against the pull-up's 1 − σ, through shared weights, and no unmatched box
has a target. On ProcTHOR the lift is mostly a uniform shift; on NYU-47 the ranking falls (recall at the source's box
count 0.36 → 0.30).
Fixes considered:
| fix | what | status |
|---|---|---|
| calibration | each run's threshold fit on its train frames, label-free, to the source's boxes per frame at 0.3 (procthor30 0.54, procthor100 0.43): `V1` beats source, precision/recall 0.35/0.52 → 0.42/0.61 (procthor30), 0.32/0.42 → 0.41/0.56 (procthor100); AP unchanged, NYU-47 not fixed | measured; report every run at it |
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
classes absent per procthor30 house, 35% of them present, 23% of the ground-truth boxes pushed down; top-5 3.4 of 30,
9%, 1%; and never the trained classes); ranking across proposals (unsafe on object views, another object of the class
likely unlabelled in the frame; made safe, it is map-complement negatives); Mean-Teacher self-training (its EMA
teacher inflates with the student, `unsup_mean_teacher` ≈ source); a frozen LVIS background gate, √(`V1` × the
source's top score on the same proposal) (AP50_OCPP 45.6 → 44.7 procthor30, 29.5 → 28.9 procthor100, NYU-47
+0.2 to +0.4: the source's background is weak there, and `MULT_PROPOSAL_SCORE` already gates by a frozen LVIS
proposal score); distilling class probabilities (pins the source's weak background, which calibration already
matches at the threshold).
