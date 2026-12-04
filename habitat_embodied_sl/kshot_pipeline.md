# K-shot pipeline (R50, procthor_30c and hssd_30c)

How the K-shot sets are made, trained and scored. Their results, questions and next runs are in
`habitat_embodied_sl/experiment_readme.md` (K, O), which shares this file's naming, and the plan in `ROADMAP.md`.

Measures how far Detic improves on ProcTHOR-hab and HSSD-HAB when fine-tuned on K labelled objects of each class,
and whether their views must come from the simulator. Two shot sources are compared on the same classes and test sets:
- **placed shots:** oracle-labelled objects, N views each, rendered by teleporting to geometrically proposed viewpoints
  (`place_shots.py`);
- **web shots:** Bing Images results labelled by Grounding DINO (`scrape_shots.py`), one image per object.

The unit throughout is the object: one shot = one object = its N views = one oracle label = one mosaic entry. The
online extension (below) uses the same unit: every object an exploring agent maps is pseudo-labelled and keeps its
retrieved views, and a fraction of them is annotated by the oracle.

The method is TFA's second stage (Wang et al. 2020, "Frustratingly Simple Few-Shot Object Detection";
`third_party/tfa-coco-fsod/tfa_coco`) applied to Detic, as Foundational FSOD does
(`third_party/tfa-coco-fsod/foundational_fsod`, arXiv 2312.14494): a pretrained detector, frozen except its last
layers, fine-tuned once on a balanced K-shot set covering every class, then evaluated on a held-out test set. Which
proposals count as negatives for which classes (the federated loss, Train) is the part that differs between sources.

## Protocol

| | |
|---|---|
| Detector | Detic R50 (`models/Detic_LCOCOI21k_CLIP_R5021k_640b32_4x_ft4x_max-size.pth`, as `habitat_embodied_sl/config/r50_detic.yaml`), so results compare with the embodied SL runs |
| Class set C | `PROCTHOR_30C` or `HSSD_30C` (`vocab_constants.py`, chosen by `common/env_utils/filter.py`): every class of C gets shots |
| Shots | balanced: K shot objects per class. K counts objects, not views or boxes. Drawn at load time from one 20-shot pool per source: seed 0 takes a class's first K shots in the pool's order (sim: distinct assets first, in train-scene order, `select_shots.py`), seeds 1 and 2 a seeded shuffle, so each seed's sets nest, `1 ⊂ 5 ⊂ 10 ⊂ 20`, each shot with its first N views (`views_per_object`, Select views), so N's sets nest too. N = 1 is TFA's protocol (one image per annotated instance) and is the number compared with the literature. Web: its labelled images, in download order for seed 0, N = 1. K ∈ {1, 5, 10, 20}, N ∈ {1, 4} |
| Labels | placed: the simulator's ground truth (oracle class, box and every other instance of the frame). Web: Grounding DINO's boxes (pseudo) |
| Fine-tuning | Foundational FSOD's on Detic (`ffsod`): backbone and proposals frozen, every ROI head trained, with `bgneg` or `fed` negatives (Train) |
| Evaluation | `procthor_30c_eval` and an `hssd_30c_eval` test split; AP on C; NYU-47 for classes outside C |

Because the classifier stays CLIP text for every class, a class that was never fine-tuned (one outside C, or a test
vocabulary's own class) is still scored by its text embedding through the fine-tuned heads. No separate fallback
code is needed. What has to be measured is whether the fine-tuned heads hurt those classes (NYU-47, as in the
embodied SL runs).

Asset leakage between train and test houses (ProcTHOR's and HSSD-HAB's shared asset libraries) is ignored by design.

## Pipeline

All steps run from the repo root with `PYTHONPATH=.`, the simulator and model steps on the GPU `CUDA_VISIBLE_DEVICES` names.

| Step | Script | Simulator | Output |
|---|---|---|---|
| 0. Scene list | `habitat_embodied_sl/freeze_scenes.py <config>` | no | `config/scene_lists/<list>.txt`, the frozen train scenes the pool is selected in |
| 1. Shot pool | `habitat_embodied_sl/select_shots.py <config>` | no | the collection config's `shots:` dict |
| 2. Place (placed) | `habitat_embodied_sl/place_shots.py <scene> <config>` | yes, one call per scene | `raw/<run_name>/shots/<scene>/` |
| 2'. Web shots | `habitat_embodied_sl/scrape_shots.py <config>` | no (Grounding DINO on the GPU), one call for every class | `raw/<run_name>/shots/<class>/` |
| 3. Build | `habitat_embodied_sl/build_shots.py <raw run> <class set>`, e.g. `raw/procthor_placed20shot PROCTHOR_30C` | no (no GPU either), one call per dataset, once its pool is recorded | `datasets/<set>_placed/` or `datasets/<set>_web/`, `object_ds/` (every shot and view, with federated fields) |
| 4. Train | `habitat_embodied_sl/main.py --config-file habitat_embodied_sl/config/<run>.yaml --run-name tfa/<run>` | no | `habitat_embodied_sl/logs/tfa/<run>/` |
| 5. Evaluate | the trainer's `DetectionTasksEvaluator` | no | `coco_instances_results.json`, `results.json` |

### 1. Shot pool (`select_shots.py`)

The collection config lists every candidate shot object by class:

```yaml
run_name: procthor_fewshot
raw_root: raw
seed: 0
input_image_size: 1024
object_params:            # as procthor_train20sc_collection.yaml
  env_name: "ProcTHOR-hab"
  vocab_name: "PROCTHOR_100C"
  min_area_fraction: 2e-4
  filter_low_visibility: True
  min_mesh_visibility_fraction: 0.2
  max_occlusion: 0.5
  filter_classes: []
view_proposal: {}         # overrides of the proposal defaults below
shots:
  alarm clock:
    - [ProcTHOR-Train-26, Alarm_Clock_22_:0000]
  chair:
    - [ProcTHOR-Train-5, RoboTHOR_chair_jokkmokk_v_:0001]
```

- An object is named by `(scene, handle)`, its habitat-sim handle `<object hash>_:NNNN`.
  - The object hash is its template name, as in the scene instance file's `template_name`. In HSSD-HAB that is a
    SHA-1 hash (`hssd_obj_semantics_condensed.csv`'s `Object Hash`, which also gives its class). In ProcTHOR-hab it is
    a readable AI2-THOR asset name (`Alarm_Clock_22`), whose class comes from its native `semantic_id` through
    `object_semantic_id_mapping.json` (`_procthor_class_ids`).
  - One template can be placed several times in a scene (18 % of placements over 500 ProcTHOR train scenes share
    their hash with another in the same scene, e.g. the chairs around a dining table). Scene instance files have no
    per-instance id. habitat-sim's `_:NNNN` suffix is one more than the highest suffix of the scene's earlier handles
    that contain the template's name, case-insensitively (`ManagedContainerBase::getUniqueHandleFromCandidatePerType`),
    so the handle is known without loading the scene (`object_annotations.py::_instance_handles`). It is not a count
    of the template's own placements: ProcTHOR-Train-1's only `pillow_2`, placed after a `pillow_24` and a `pillow_25`,
    is `pillow_2_:0001`, and an HSSD-HAB `<hash>_part_1` after its `<hash>_part_19` likewise.
    `object_shortname_from_handle` gives the hash back.
- Candidates come from `object_annotations.py::procthor_placements()` and `hssd_placements(vocab_name)`: one row
  `(scene, handle, class_name)` per object placed in a ProcTHOR or HSSD-HAB scene. They read the scene instance files
  (4 s for ProcTHOR's 12,000) and class each template by `common/env_utils/procthor_obj_semantics_condensed.csv`, the
  ProcTHOR-hab counterpart of HSSD-HAB's `hssd_obj_semantics_condensed.csv`, or as `_setup_hssd` does, so
  `select_shots.py` needs no simulator.
- **Frozen scene list (implemented, 2026-12-04):** a pool only loads the scenes of its config's
  `shot_selection.scene_list`, frozen by `freeze_scenes.py <config>`: the split's scenes picked greedily
  (`common/env_utils/scene_cover.py`, a set multicover), each the one adding the most still-missing placed instances,
  until every class has `cover_k` (20) of them, or all it has. PROCTHOR_100C's covers 113 of ProcTHOR's 10,000 train
  houses (`scene_lists/procthor_train_100c_k20.txt`), HSSD_80C's 86 of HSSD-HAB's 125 train scenes
  (`scene_lists/hssd_train_80c_k20.txt`, 14 classes with fewer than 20 instances in the whole split). The asset
  libraries are small, so the cover loses distinct assets for only 9 ProcTHOR and 4 HSSD classes against the whole
  split. `scene_requirements.py` (repo root) plots how many scenes each class set needs. Evaluation scenes are not
  frozen this way.
- **First occurrences (implemented):** the config's `shot_selection:` names the class set (`vocab_name`), the `split`
  and `shots_per_class`. `select_shots.py <config>` goes through the scene list's scenes in the split's order (ProcTHOR's by index,
  HSSD-HAB's as `scene_splits.yaml` lists them, so its scenes keep their own names) and takes each class's first
  first placement, in file order. It rewrites the config below its `shots:` line. With `shots_per_class` above 1, a class's shots are its first placements of distinct assets
  (templates), several possibly in one scene, so no two shots show the same model; a class with fewer distinct assets
  in the split is topped up with its first placement in each next scene it has no shot in yet. A shot whose view
  fails leaves its class without one. `config/procthor_placed20shot.yaml` (1,868 shots, 111 scenes; 1,880 in 306
  scenes before the frozen list) and `config/hssd_placed20shot.yaml` (1,432 shots, 86 scenes; 1,442 in 109) take each PROCTHOR_100C or HSSD_80C class's first 20 distinct
  assets, the pool every K ≤ 20 of every class set is built from (Build), labelled with PROCTHOR_100C's or HSSD_80C's
  classes. Every HSSD_30C class but one has 20 distinct assets in its scene list; 12 PROCTHOR_30C classes are topped up from
  further scenes of the list (`basket ball` and `toilet` have 2 distinct assets, `plunger` 3, `sink` 4, `candle` 6).
  A class's shots are listed distinct assets first, then its top-ups, so its first K shots prefer distinct assets.
- **Margin for failed views:** a class's K-shot set is its first K successful shots in the config's order (Build), so
  for K ≤ 10 the 20-shot pool's later shots replace failed views; at K = 20 a failed view leaves its class short.
  At K = 20 every seed draws the same objects (Build), so only the training seed varies.
- The dict can be edited by hand, e.g. to swap a shot whose view is poor. `select_shots.py` only writes a
  starting point.

### 2. Place (`place_shots.py`)

Per scene (one call, parallel across GPUs as `explore_train.py`): build the env (`common/env_utils/env_base.py::build_env`),
and for every shot object of that scene:

1. resolve the shot to the simulator object with its handle, asserted to exist and to be of the listed class by
   the scene's `ObjectAnnotation`. Its runtime `object_id` is valid for this load only, so a shot is named by its
   handle, and its record gives its `object_id` there;
2. propose candidate camera poses geometrically, best first (next section);
3. render them in that order, at most `max_renders`, keeping every verified one, until `top_m` are verified (next
   section, Verify);
4. select `views_per_object` (N) of the verified views (Select views) and record them.

An object with no verified view is recorded as failed, with the reason (`no geometric candidate`, or `none of M
rendered candidates verified`). `build_shots.py` skips it and takes the class's next shot in the config. An object
with fewer than N verified views is recorded with the ones it has. Run config, completeness marker and `--overwrite`
follow `common/utils/raw_scene.py` (`save_run_config`, `raw_scene_dir`, `is_recorded`).
For viewing, `raw/<run_name>/mosaics/<class>.png` shows every saved shot of a class over the run's scenes, one tile
per shot object, its first view with the box drawn (one object, one tile: its other views aren't shown), 5 objects a
row. They are drawn only at the end of collection: by the call that finds every
scene of the config recorded, at the end of `scrape_shots.py`, and again at the end of `retry_placed_shots.py`. Both reuse the retrieval mosaics' row layout
(`common/utils/retrieval.py`) rather than code of their own.

**Shot record** (`raw/<run_name>/shots/<scene>/`): everything a build needs, with no simulator, saved as `explore_test.py`
saves an evaluation scene (`common/utils/raw_scene.py`: `save_annotated_frames`, `save_views`), so `load_rgbs`,
`load_views`, `restricted_views` and `annotated_frames` read it. Every kept view is one frame with its **whole** ground
truth, so one record builds both the shots' regions only and every region of the same frames (Build). The run's
`config.yaml` also saves `classes`, which the ground truth's class ids index.

| File | Content |
|---|---|
| `frames/<frame_id>.png` | each kept view's rgb, numbered over the scene's shots |
| `ground_truth_views.json` | every ground-truth instance of every frame passing the sensor filters, i.e. what an eval frame would label: `frame_id`, `object_id`, `class_id`, `visibility`, `occlusion`, RLE mask (visible pixels, as eval ground truth) |
| `scene.json` | `scene` and its `shots`, written last |

| Field of a shot | Content |
|---|---|
| `handle`, `class` | the shot, as listed in the config |
| `object_id` | the shot object's id in `ground_truth_views.json` (valid within this record only) |
| `status`, `reason` | `ok`, or `failed` and why |
| `object_box` | the shot object's world box: center, extents and rotation of `object_world_mesh(obj)`'s oriented bounding box (scaled and posed; the scene file's `translation` is the template's origin, not the box center) |
| `views` | the selected views in selection order (the first is the one N = 1 keeps), each with the fields below; none when failed |
| `views[i].frame_id`, `bbox` | the view's frame, and the shot's modal xyxy box in it |
| `views[i].camera` | agent position, camera position and rotation, sensor height, hfov, image size: enough to reproject `object_box` |
| `views[i].proposal` | the pose's fill `ρ`, bearing, pitch, projected-area score, score, visible share, and the renders it took |
| `views[i].present_classes` | every class with at least one pixel in the view's semantic buffer, **before** the area and visibility filters |
| `views[i].unlabelled_classes` | the classes with an instance in the view that those filters drop, so that `ground_truth_views.json` doesn't label exhaustively |

`present_classes` is what makes negatives exact. A class with only a tiny or occluded instance in the view fails
the filters, so it isn't in `ground_truth_views.json`, yet it is still present and must not become a negative. `unlabelled_classes`
does the same for a class with a labelled instance and a dropped one, e.g. a second, mostly hidden chair: over 99 views
of ProcTHOR-Train-2 and -5, 53 of the 630 labelled (frame, class) pairs, in 34 frames.

### Geometric view proposal (`common/env_utils/view_proposal.py`)

The proposal places the camera from the object's geometry and the camera model: where the object fills a
target share of the frame, fits in it whole, and is seen from a side that shows most of it. Rendering only verifies
the poses this proposes. Inputs per object: the oriented bounding box of `object_world_mesh(obj)` (the render mesh
scaled and posed in world coordinates), its center `c` and bounding-sphere radius `R`. Also the sensor's height
`h`, hfov and image size (`env_base.py::sensor_geometry`), and the navmesh.

1. **Distance from framing.** The object spans `ρ` of the image width when the camera is at
   `d(ρ) = R / tan(ρ · hfov / 2)`, valid from any bearing since `R` bounds the object. `n_distances` distances,
   `distance_step_m` apart, start at the nearest allowed (clear of `agent_radius + footprint
   half-diagonal`, fill at most `max_fill`, plus 0.1 m of snap slack). There is no minimum fill and no pitch limit: a
   minimum fill, then a 30° pitch limit, kept small objects low under the camera far away (ProcTHOR-Train-1's 10 cm
   candle, 18 cm above the floor, on a TV stand's bottom shelf: no pose nearer than 1.3 m, where its box was 21 to
   378 px², under the 524 px² area filter), and a 5 m cap left a sofa only poses behind walls (step 4 now prunes
   those). The sensor's area filter rejects views where the object is too small. An object with no pose left is recorded as failed (`no geometric candidate`).
2. **Pitch from height.** The camera height is the agent's. The pitch that centers the object is
   `atan2(c_y − h, d_horizontal)`, however steep: the sensors are posed directly, not tilted by the agent's 30°
   `look_down` steps. Keep poses whose vertical extent fits the vertical field of view. Small objects low down are
   then seen from above, tall ones near level.
3. **Bearing score.** Over `n_bearings` bearings around `c`, with `v` the unit vector from `c` to the camera, score
   the box's orthographic projected area, `Σ_i A_i · |n_i · v|` over its 3 face axes (face area `A_i`, normal `n_i`).
   It is highest at three-quarter views from above, the canonical view, and needs no asset front axis.
4. **Geometric pruning (no render).**
   - the camera's floor point snaps, within 0.1 m, onto the object's floor island (`floor_island`): of the navmesh
     islands of at least 4 m² (furniture tops form smaller ones), the one whose point nearest the object's center is
     closest to it and at most 0.2 m above the object's top (the navmesh lies ~0.12 m above the floor mesh, so above a rug). A scene's main floor island alone missed objects on another
     storey: 5 of 6 shots of HSSD-HAB's 2-storey `103997718_171030855` got no candidate;
   - all 8 box corners project inside the image with `corner_margin` (2 % of the width), so the object isn't cut off;
   - a top-down line from the camera to at least one of the object's `n_surface_points` comes within 10 cm of the
     object's footprint without crossing a wall cell (`WallMap`, `_WALL_CELL_M` 5 cm cells): a cell the stage's or the
     objects' meshes outline in every cross-section at `wall_heights` above the floor, so walls, closed doors and tall
     furniture count and tables, sofas, counters and open doorways don't. Meshes are loaded without their materials
     (`object_world_mesh` with `skip_materials=True`) and each is sliced only at the heights it reaches: texture decoding took 91 s of a
     ProcTHOR house's load (1.4 s without), and slicing all 3.6 M faces of an HSSD house 30 s. Without this check the
     render budget went to poses in the next room: ProcTHOR-Train-1's sofa, against a wall in a 3.5 m deep room, had
     all 24 rendered poses behind walls (its best-framed ring lies past them), its candle 18 of 24. The 10 cm leave
     out the object itself and the wall it stands against, which otherwise blocked every ray to it: 15 of
     a former 1-shot HSSD_80C collection's 82 shots had no candidate (`103997478_171030525`'s wardrobe, free-standing in a room corner). A
     navmesh for a small agent builds faster (under 1 s), but anything standing on the floor blocks it, so objects on
     counters and vanities lost every candidate (12 of those 15 shots still had none).
5. **Rank.** Score = projected-area score × `exp(−((ρ − fill_target)/fill_sigma)²)`, so poses near the preferred
   framing come first.
6. **Verify (render, `place_shots.py`).** Teleport to the candidates in rank order, at most `max_renders`, until
   `top_m` pass:
   - the ground-truth sensor keeps the target (its collection filters: area, `min_mesh_visibility_fraction` 0.2, the
     gap to its best view, and `max_occlusion` 0.5, the share of its projected box's pixels something nearer blocks)
     and its box doesn't touch the image border;
   - **visible share** ≥ `min_visible_share`: of `n_surface_points` points sampled on the object's render mesh, the
     share that project onto the object's own rendered mask. A point on the far side projects onto the object itself,
     so this is the share of rays from the camera that reach the object before anything else.

7. **Select views** (`common/utils/retrieval.py::greedy_coverage`, the embodied SL retrieval's own, step 5.1 of
   `habitat_embodied_sl/README.md`): of the verified views, up to N are picked greedily so that together they see
   the object's surface from different angles.
   - A view's elements are its visible surface points (the `n_surface_points` that project onto the object's own
     mask, `view_proposal.py::visible_points`, whose count over `n_surface_points` is the visible share), each paired with
     its viewing angle from the point to the camera (`projection_utils.viewing_angles`).
   - A view's weight is its proposal score. Its gain is the retrieval's: weight × Σ (1 − γ) γ^(effective times
     covered), with `ViewSelection`'s γ = 0.1 and σ = π/4 and `k` = N.
   - With N = 1 this keeps the verified view of highest score × visible share, the single-view rule.
   - Views where no other instance of the shot's class is present are selected first, and the others only when fewer
     than N of those verified. That keeps the class exhaustive in the view and leaves one box of it there (see Build).
8. **Height retry.** When no candidate verifies, steps 1 to 7 rerun with the sensor raised by each of
   `height_offsets_m` in turn (+0.5 m then −0.5 m): higher clears low occluders (chair backs, counters), lower looks
   under shelves (ProcTHOR-Train-1's candle, on a TV stand's bottom shelf, verified 0.3 m lower with occlusion 0.44,
   just under `max_occlusion` 0.5). The N views come from the first height with any verified view. Each view's
   `camera.sensor_height` is the height it was taken at.

Occlusion other than by walls is measured on the render because both cheaper measures failed on the smoke test
(`config/small_k_shots.yaml`):
- `sim.cast_ray` tests Bullet collision shapes, and a chair's shape encloses the space above its seat. Every ray to an
  apple resting on the seat hit the chair first, from every bearing, although the render shows the apple.
- `mesh_visibility_fraction` compares the visible pixels with the object's largest box face. It read 0.3 on a fully
  visible alarm clock, so a 0.5 threshold rejected every view of it. It measures the gap to the best view (a grazing
  angle lowers it too); the sensor's `occlusion` measures the blocked pixels alone, against the object's box.

Defaults, all overridable in `view_proposal:`:

| Parameter | Default | |
|---|---|---|
| `max_fill` | 0.8 | largest share of image width the object's bounding sphere spans, the nearest distance (0.5 until 2026-12-02: a large object then got poses only from afar, mostly behind walls) |
| `wall_heights` | (0.3, 1.0, 1.7) | heights above the floor, in m, a wall cell is filled at |
| `fill_target`, `fill_sigma` | 0.3, 0.15 | preferred framing in the ranking |
| `n_bearings` | 16 | bearings around the object |
| `n_distances`, `distance_step_m` | 3, 0.5 | distances from the nearest allowed, 0.5 m apart (1 m deep) |
| `corner_margin` | 0.02 | of image width |
| `n_surface_points` | 32 | points sampled on the render mesh for the visible share |
| `min_visible_share` | 0.6 | verification |
| `max_renders`, `top_m` | 24, 4 | render budget per object and sensor height, and the verified views selected from; `top_m` ≥ N, and N > 1 likely needs both raised (set on the smoke test) so the pool reaches past the best-ranked, near-identical poses |
| `views_per_object` | 1 | N, the views selected per object (step 7) |
| `height_offsets_m` | (0, 0.5, −0.5) | sensor height offsets tried in turn (step 8) |

`facing_rotation` (yaw, then pitch, onto a point) moved from `habitat_od_search/enhanced_detector.py` to
`common/utils/pose_utils.py`, which both use. `enhanced_detector.py`'s own `camera_poses` (a fixed-distance ring with
camera lifts and yaw offsets, on a scene cleared of every other object) stays there: it isn't this rule.

### Smoke test

`config/small_k_shots.yaml`, 5 shots in 2 scenes, 33 s and 24 s per scene on one GTX 1080 Ti (scene load included;
renders take 0.3 to 0.5 s each at 1024 × 1024): all 5 verified. Seen in `raw/small_k_shots/mosaics/<class>.png`:
- chair, television: three-quarter views, as intended. The chair's 3 identical neighbours around the table are in
  its frame too, so its class has 4 boxes there.
- sofa: seen from its back, which the projected-area score can't tell from its front. Templates carry a front
  axis (`asset_frame_rotation`'s `front`), which could favour the front hemisphere.
- apple: on a chair seat, only reachable at fill 0.05 (a 25 × 22 px box from ~2 m), with the former minimum fill.
- alarm clock: fully visible, in a dark corner of its room.

### 2'. Web shots (`scrape_shots.py`)

The web-image counterpart of steps 1 and 2, for comparing simulator shots with scraped ones on the same classes
(`config/procthor_web.yaml` and `config/hssd_web.yaml`, against the `*_placed20shot.yaml` placed
configs). For each `vocab_name` class, one call for all of them:

1. download `images_per_class` (25, K_max 20 with a margin) Bing Images results for the class's name, underscores read
   as spaces (HSSD_30C's `chest_of_drawers`), with IMPRINT's scraper
   (`common/utils/scrape_images.py`, moved out of `habitat_od_search/enhanced_detector.py`), deduplicated by
   content hash, into `raw/<run_name>/downloads/<query>/`, kept across calls;
2. downscale each to at most `input_image_size` (1024) a side;
3. label it with Grounding DINO (`common/vision/grounding_dino.py`). The query stands in for the simulator's oracle:
   the queried class prompted alone boxes its instances, those scoring `shot_threshold` (0.25) or more, the
   highest-scoring being the shot. A class in a joint prompt with the 29 others lost most of its score: a television's
   box went to `tv stand`, and a plunger scored 0.34 instead of 0.88. Every class prompted together then adds the other
   classes' boxes scoring `box_threshold` (0.35) or more that overlap no queried-class box by more than IoU 0.5, and
   `present_classes`, the classes of its boxes scoring `presence_threshold` (0.25) or more. Within each prompt, boxes
   overlapping a higher-scoring kept one by more than IoU 0.5 are dropped. An image without a queried-class box is
   recorded as failed.
4. check the shot with SigLIP (`CropClassifier`): its box's crop, padded by 10%, must be classified as its query among
   every class's query (`a photo of a <query>`) and junk prompts (text, a map, a screenshot of software, a logo, a
   diagram), or the image fails (`its crop looks like <label>`). Grounding DINO boxes a query on unrelated images as
   surely as on the right ones: 17 of 25 calligraphy images as `cupboard`, 20 of 21 Apple products as `apple fruit`,
   scoring as high as good shots (median 0.39 and 0.46, against 0.73 for alarm clocks or desk lamps), so no threshold
   separates them. On the 2026-12-01 pools the check keeps 94.1% of the shots of classes whose downloads are right, about
   half of the rest being junk too (a cartoon `stool`, a logo `safe`) and half a close class (wine bottle → bottle,
   salt shaker → pepper shaker), and rejects 0 of 15 Apple products, 0 of 8 Blender screenshots and 1 of 16 unframed
   landscapes (`picture`), keeping the real ottomans, pots and pans among those classes' images.

A class whose name is ambiguous, or that Grounding DINO misses, has its own `queries` entry, used for the download,
the shot's prompt and its slot in the joint prompt: cabinet scores 0.05 to 0.19 on kitchen cabinets, cupboard 0.34 to
0.62.

Records follow step 2's layout (`raw/<run_name>/shots/<class>/`, the same files and mosaics), so `build_shots.py` reads both.
`ground_truth_views.json` holds every box kept above, the shot's as object 0: pseudo-labels, not a ground truth, each
mask its filled box, `visibility` 1 and `occlusion` 0 being placeholders (unmeasured). A shot keeps `class`, `handle`
(the image's file stem), `status` and one view (N = 1) with its `frame_id`, `bbox` and `present_classes`, adds `query`
and its view's `scores` (one per box, by object id), and has no `camera`, `proposal`, `unlabelled_classes` or `object_box`.

Smoke test (3 images per PROCTHOR_30C class, 5.5 min on one GTX 1080 Ti with the downloads cached): 87 of 90 labelled,
boxes tight. The errors come from ambiguous queries, which Grounding DINO verifies anyway: `bowl` returns bowling
balls (one boxed as a bowl), `box` a set-top box, and `soap bottle` a soap brand's bars named SOAPBOTTLE.

Its labels are pseudo-labels, and its presence too: a class Grounding DINO misses is absent from `present_classes`
although it is in the image, which Train's negatives must account for.

### 3. Build (`build_shots.py`)

One builder for both record kinds, since a web record is a placed record with one view and without the simulator's
fields, in one call per dataset (`build_shots.py <raw run> <class set>`), which also pools the splits (`merge.py`). It refuses
a pool with a scene (web: a class) of its class set left to record, before writing anything. It writes every successful shot with every recorded view, one dataset per source (`<set>_placed`, `<set>_web`),
each with two splits of the same frames, as the embodied SL variants' object views and `V4_full`:

| Split | Annotations | Writer | Registered as |
|---|---|---|---|
| `object_ds` (K regions only) | the shot's own instance in each of its views | `ObjectViewsWriter` | `<set>_placed_object_ds`, `<set>_web_object_ds` |
| `train` (all regions) | every instance of C in those frames (`annotated_frames`) | `CocoFramesWriter` | `<set>_placed_train`, `<set>_web_train` |

Both hold the same frames, so for one K, N and draw they differ only in their annotations. They don't cost the same
labels: K regions is K oracle labels per class, all regions is one per distinct object seen, so its label count is
reported beside its AP. A smoke run's 4 PROCTHOR_30C shots (16 frames) have 16 region boxes and 103 in all.

Each frame of either split (`frames` in `object_ds.json`, `images` in `train.json`) carries `object_key`
(`<scene>/<handle>`), `shot_category_id`, `shot_rank` (the shot's place in its class's pool, failed shots leaving gaps)
and `view_rank`. A draw is then made from either split alone: rank K's shots among the successful ones, keep their
first N views.

K, N and the draw are chosen when the split is loaded, by the training config's `DATASETS.SHOTS`, `DATASETS.VIEWS` and
`DATASETS.SHOT_SEED` (0, 0, 0: everything; `object_views_dataset.py::ShotDraw`), as for
the embodied variants' object views. They keep the same frames of both splits. A class's K-shot set is its first K successful shots in the
pool's order for seed 0 (placed: the config's, distinct assets first; web: download order), or in a seeded shuffle of
it for seeds 1 and 2 (by a hash of the seed and the shot, so a class draws the same shots in every class set). Each seed's sets nest, `1 ⊂ 5 ⊂ 10 ⊂ 20`, each shot with its first N views (web 1), so its
N views nest too. K counts shot objects: a K-shot N-view split holds K·N views per class, fewer where an object
verified fewer. Sim and web splits of one C and K hold the same number of shot objects per class, so they compare;
their union (2K per class) is a third source, `sim_web`.

`object_ds` is the embodied SL variants' object-view format, written by
`common/utils/dataset_writers.py`'s object-view writer: `retrieved_objects` maps each `<scene>/<handle>` (web:
`<class>/<image>`) to its `gt_class` and `views`, each a frame and the shot's RLE mask (web: its box). One shot is
then one object with N views in the split as in the record, and `ObjectViewsDataset` reads it. In it,
following TFA and Foundational FSOD, only the shot's class is annotated, by the shot itself. Each frame splits C's classes into these sets,
LVIS's federated convention, stored on it in both splits. Their category ids are the split's annotations' own: class
indices (from 0) in `object_ds.json`, ids from 1 in `train.json`:

| Set | `object_ds` (K regions) | `train` (all regions) | Field | Loss on proposals matched to no box |
|---|---|---|---|---|
| labelled, exhaustive | the shot's class, when the shot is its only instance in the frame | a labelled class not in `unlabelled_classes` | `annotations` | negative |
| labelled, not exhaustive | the shot's class otherwise: another instance is labelled in the record, or dropped (`unlabelled_classes`) | a labelled class in `unlabelled_classes` | `annotations`, `not_exhaustive_category_ids` | ignored |
| negative | C minus `present_classes` | the same | `neg_category_ids` | negative |
| unknown | every other class in `present_classes` | the same: those all of whose instances were dropped | none | ignored |

- **Sim:** `present_classes` and `unlabelled_classes` are exact.
- **Web:** both come from Grounding DINO, so a class it misses (0.25) becomes a false negative. The queried class is
  labelled down to that same threshold, prompted alone, but the others only from 0.35 on. A web view thus has no
  `unlabelled_classes`: every present class but the queried one counts as one.

Proposals matched to a labelled box always get its positive loss. `train`'s class counts are unbalanced, unlike
`object_ds`'s: chairs are in most frames. On a smoke run's 5 shots (20 frames, PROCTHOR_100C): 20 boxes of 5 classes
against 193 of 31, with a class not exhaustive in 4 frames of `object_ds` and in 9 of `train`.

Both splits' loaded records carry their frame's shot (`shot`) and federated fields
(`object_views_dataset.py::shot_frame_fields`; `load_coco_json` drops them, so `dataset_registry.py` adds `train`'s),
every category id mapped to a class index. No loss reads the federated fields yet (Train). detectron2's `DatasetMapper` leaves those record fields in
place for the model. Both splits register as the embodied SL ones do (`dataset_registry.py`).
`tests/test_build_shots.py` covers the build and both splits' loading on synthetic placed and web runs, and
`tests/test_shot_draw.py` the draws and the sampling, both without a GPU.

### 4. Train: TFA on Detic (`habitat_embodied_sl/main.py`)

**TFA's second stage, mapped onto Detic.** TFA fine-tunes only the last layer (box classifier and box regressor) of a
detector whose backbone, RPN and box head stay frozen, on a balanced K-shot set of every class. In Detic:

| TFA | Detic (`CustomFT_Detic`) |
|---|---|
| backbone, RPN | backbone and CenterNet2 proposals, frozen: `CustomFT_Detic`'s teacher already makes them, its generator in the model's mode (2,000 proposals per training frame, 256 at inference, as Foundational FSOD's frozen generator) |
| box head (fc6, fc7) | each cascade stage's box head: frozen (`tfa_rows`, `tfa`) or trained (`ffsod`, Foundational FSOD's choice) |
| box classifier | each stage's `ZeroShotClassifier`: `linear` (box feature → CLIP space) trained (`tfa`, `ffsod`) or frozen (`tfa_rows`); class rows = C's CLIP text embeddings, fixed (`zs_weight`), trained (`tfa_rows`), or imprinted (`tfa_imprint`, below) |
| box regressor | each stage's `bbox_pred`, trained (`tfa`, `ffsod`) |
| softmax over classes + background | per-class sigmoid (Detic's), weighted per image by the federated loss (below) |

`CustomFT_Detic` stays in `habitat_embodied_sl/meta_arch.py`, which every training method imports. The
trained parameters are chosen by name from the run's method, as Foundational FSOD's `FINETUNE_MODEL_KEYWORDS`
(`roi_heads` there). With the backbone and proposals frozen, the student is the teacher and needs no copy.

**Imprinting** (TFA here, `tfa_coco/fsod/imprint.py`): a class's row is set to the mean L2-normalised projected
feature (`linear` output) of its K shots' views' boxes and their flips, from the frozen model, before training. Detic's rows
live in CLIP space with the same normalisation (cosine scaled by `norm_temperature` 50), so an imprinted row competes
on the text rows' scale. Imprinting replaces a row, or interpolates it with the text row. With imprinting the shot
classes' rows are trained (`zs_weight` a parameter for them), and the classes outside C keep their text rows.

**Negatives: the federated loss.** Detic's classifier is a sigmoid per class, so for every proposal and class the loss
is positive, negative, or ignored (weight 0). A K-shot image annotates the shot's class only, so which classes a
proposal matched to no box is negative for decides whether unlabelled objects are pushed to background:

| Negatives | Negative classes of an image | Source | Risk |
|---|---|---|---|
| `bgneg` | every class but its labelled ones | TFA's own (softmax background) | every unlabelled object (a chair in the shot of a plant) becomes background for its class: wrong supervision on most frames |
| none (positive-only) | none: only matched proposals train | `PositiveOnlyDeticCascadeROIHeads` (embodied SL) | no negatives at all, so nothing teaches a class's row what it isn't; scores drift up |
| Detic's fed loss (not run) | the labelled classes and `FED_LOSS_NUM_CAT` others sampled by frequency^0.5 | Detic's `USE_FED_LOSS` | a sampled class can be present unlabelled |
| Foundational FSOD's deterministic fed loss (not run) | the labelled classes and C minus the classes in the image's full annotations | Foundational FSOD's oracle `DETERMINISTIC_FED_LOSS` | none with exact full annotations, which sims have |
| `fed`, exact (`placed`) | Build's `(labelled − not_exhaustive) ∪ neg_category_ids` | the placed record's `present_classes` | none: stricter than `detfedloss`, which treats a labelled class as exhaustive even where some of its instances are unannotated |
| `fed`, pseudo (`web`) | the same fields, from Grounding DINO's `present_classes` | Foundational FSOD's `pseudo_negatives` (a model's predictions at 0.2 replace the full annotations) | a class Grounding DINO misses is a false negative |

The box predictor subclasses `DeticFastRCNNOutputLayers` so that `sigmoid_cross_entropy_loss`'s class weight is each
image's mask from its record fields, instead of Detic's frequency-sampled set (Foundational FSOD's
`get_fed_loss_inds_deterministic2` builds the same per-image mask from an annotation file). The heads are Detic's
standard `DeticCascadeROIHeads`, not `PositiveOnlyDeticCascadeROIHeads`, so unmatched proposals reach the loss.

**What the pseudo-negatives cost, measured in-domain:** run `scrape_shots.py`'s labelling on the placed shot images and
compare its `present_classes` with the record's exact ones. The share of exactly-present classes Grounding DINO misses
is the false-negative rate web negatives carry (on rendered frames, so a lower bound on web images' own, which have no
ground truth). Training the placed split with these pseudo fields instead of the exact ones (`placed_pseudo`) isolates the
cost of pseudo negatives from the cost of the web images' domain.

Training draws records with `common/utils/object_views_dataset.py::balanced_loader`, as the embodied SL object-view
variants do, each with weight N_c^−0.5 / V_o (N_c its class's objects, V_o its object's records). Every class has K
objects, so its class weighting is flat, and every object is as likely, however few of its views verified. `train`'s
frames are drawn with their shot's weight, so K regions and all regions see the same frames equally often. Each epoch is
drawn afresh: the former `itertools.cycle` replayed the first one, which left 12 of 30 shots unseen over 1,000
iterations (no recorded run reached a second epoch). Training reuses `common/utils/detectron_trainer.py`'s `Trainer`, evaluation hooks and reporting. The starting schedule is Foundational
FSOD's for `ffsod` (batch 8, LR 3.75e-6, 8,000 iterations, tuned there for Swin-B), checked on the val split for R50.

### 5. Evaluate

- **Test sets:** `procthor_30c_eval` (`build_eval.py`, PROCTHOR_30C, its val and test splits). HSSD-HAB has no test
  split and no eval set yet: `hssd_30c_eval` is collected with `explore_test.py` on HSSD-HAB's 43 val scenes (HSSD_80C
  labels) and built with `build_eval.py` restricted to HSSD_30C, the scenes split in half into val and test.
- **Metrics:** AP, AP50, `class_AP`, TIDE, OCPP (the existing evaluator tasks) on C's classes, mean ± std over
  training seeds.
- **Outside C:** NYU-47 (`nyu_common_frequent_test`), scored by text through the fine-tuned heads; for
  HSSD_30C, also HSSD_80C's other classes on `hssd_30c_eval`'s frames (collected with HSSD_80C labels).

## Reuse and moves

| From | To | Why |
|---|---|---|
| `habitat_od_search/enhanced_detector.py::facing_rotation` | `common/utils/pose_utils.py` (done) | camera aim of each proposed pose |
| `object_annotations.py::procthor_placements`, `hssd_placements`, `procthor_obj_semantics_condensed.csv` | as is | shot pool listing, template → class |
| `object_annotations.py::object_world_mesh`, `object_shortname_from_handle` | as is | shot object's world box, handle → asset |
| `dataset_writers.py`'s object-view writer | gains the federated frame fields and `handle` | build |
| `retrieval.py::greedy_coverage`, `ViewSelection`, the retrieval mosaics' row layout | as is | Select views, shot mosaics |
| `view_proposal.py::visible_share` | `visible_points` (done): the visible surface points' indices, the share their count | Select views' elements |
| `projection_utils.py::viewing_angles` | as is | Select views' elements |
| `object_views_dataset.py::ObjectViewsDataset`, `balanced_loader` | `ShotDraw`, `shot_frame_fields`, object-wise weights, for both splits (done) | train |
| `habitat_embodied_sl/build_dataset.py`, `ground_truth_recovery.py` | a `V5_annotate` variant (5.4), `habitat_embodied_sl/README.md` updated with it | online extension |
| `tfa_coco/fsod/imprint.py` | adapted to Detic's `ZeroShotClassifier` rows | imprinting |
| Foundational FSOD's `get_fed_loss_inds_deterministic2` (`detic/modeling/utils.py`) | the per-image weight of the box predictor, from record fields | negatives |
| `common/vision/grounding_dino.py`, `scrape_shots.py`'s labelling | as is | web labels, and the pseudo-negative diagnostic on placed shots |
| `visibility_utils.py` (`camera_basis`, `focal_length_px`, `compute_obj_render_dimensions`) | as is | projection and extents |
| `raw_scene.py`, `dataset_writers.py`, `dataset_registry.py`, `detectron_trainer.py` | as is | records, COCO writing, registration, training |

The shot pipeline (Collect, Web shots, Build) becomes a section of `habitat_embodied_sl/README.md`'s algorithm outline,
beside the mapping pipeline's, once its training code exists.
