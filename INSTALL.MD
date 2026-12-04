# Installation

Every block runs from the repository root, and none changes directory: `pip`/`git` take paths (`git -C`, `pip install -e <dir>`).

```bash
# Environment. Simulator data paths (configs, scripts, tests) resolve through $HABITAT_DATA; put the export in ~/.bashrc.
# The static test sets' downloads go in the repo's data/ instead (Static test sets, below).
export PYTHONNOUSERSITE=1 BASE_DIR=$(pwd)
export HABITAT_DATA=<path/to/habitat/data>
conda env create -n habitat_od -f environment.yml
conda activate habitat_od
export CUDA_HOME=$CONDA_PREFIX
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
```

```bash
# habitat-lab v0.3.2, its structured configs replaced by this repo's (adds ObjectDetectorGTSensorConfig)
git clone --branch v0.3.2 https://github.com/facebookresearch/habitat-lab.git third_party/habitat-lab
pip install -e third_party/habitat-lab/habitat-lab
pip install -e third_party/habitat-lab/habitat-baselines
cp default_structured_configs.py third_party/habitat-lab/habitat-lab/habitat/config/default_structured_configs.py
```

```bash
# detectron2, pinned, built in place: its build needs setuptools<70, so install it before Detic, which needs setuptools>80
git clone https://github.com/facebookresearch/detectron2 third_party/detectron2
git -C third_party/detectron2 checkout 02b5c4e295e990042a714712c21dc79b731e8833
pip install "setuptools<70"
pip install --no-build-isolation -e third_party/detectron2 -v
```

```bash
# Detic, pinned, with its CenterNet2 submodule (common/vision/detic.py puts both on sys.path)
git clone https://github.com/facebookresearch/Detic.git third_party/Detic
git -C third_party/Detic checkout 436cda2a2347df60a7c66daca0e8c59f93dc5e79
pip install -U "setuptools>80"
pip install -r third_party/Detic/requirements.txt
git -C third_party/Detic submodule update --init
```

```bash
# Checkpoints. Detic Swin-B: explore_train.py's detector. Detic R50: the source model of every config/r50_*.yaml
# (main.py, mean_teacher.py, adapt.py). SAM ViT-B: masks prompted with Detic's boxes during collection.
mkdir -p third_party/Detic/models
wget --no-check-certificate https://dl.fbaipublicfiles.com/detic/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth -P third_party/Detic/models/
wget --no-check-certificate https://dl.fbaipublicfiles.com/detic/Detic_LCOCOI21k_CLIP_R5021k_640b32_4x_ft4x_max-size.pth -P third_party/Detic/models/
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -P $HABITAT_DATA/sam/
```

```bash
# Data for reproducing Detic's LVIS-only BoxSup-C2_L_CLIP_{SwinB_896b32,R5021k_640b64}_4x trainings (pretrain.py), and for
# lvis_class_mosaic.py: LVIS v1 train/val annotations (~1.3GB; 100,170 / 19,809 images, 1,203 classes, all taken from COCO 2017,
# so COCO's images are needed too) and the Swin-B ImageNet-22k and ResNet-50 ImageNet-21k-P backbones converted to detectron2's
# format, under third_party/Detic/{datasets,models}.
# --coco-images symlinks an existing COCO copy's train2017/ and val2017/; omit it to download them (~19GB).
# Detic's other LVIS configs (Detic_LI*, Detic_LCOCOI21k*) also train on ImageNet-21K (~1.3TB, image-net.org login), not set up here.
common/vision/setup_detic_data.sh --coco-images <path/to/coco/images>
# Published BoxSup R50 checkpoint, to check a reproduction against its LVIS val mask mAP (31.5, 25.6 on rare classes)
wget https://dl.fbaipublicfiles.com/detic/BoxSup-C2_L_CLIP_R5021k_640b64_4x.pth -P third_party/Detic/models/
```

```bash
# Test data: habitat-sim's test scenes, and its test_assets (shipped in its repo, not downloadable).
# Same habitat-sim clone as scripts/gen_gibson_semantics.sh's Datatool build.
python -m habitat_sim.utils.datasets_download --uids habitat_test_scenes --data-path $HABITAT_DATA
git clone --branch v0.3.2 --recurse-submodules --shallow-submodules https://github.com/facebookresearch/habitat-sim.git third_party/habitat-sim
ln -s $(pwd)/third_party/habitat-sim/data/test_assets $HABITAT_DATA/test_assets
PYTHONPATH=. python -m pytest tests
```

```bash
# HSSD scene data & ObjectNav dataset
git clone git@hf.co:datasets/hssd/hssd-hab $HABITAT_DATA/scene_datasets/hssd-hab
# HSSD-HAB as the code renders it (common/env_utils/hssd_hab_linear.py): its scene instances set to the linear color
# workflow and lit by common/env_utils/lighting.py's hssd_lights, written next to it as hssd-hab-linear/ (~1 MB), which
# env_registry.py resolves HSSD-HAB to
PYTHONPATH=. python common/env_utils/hssd_hab_linear.py
# download https://www.dropbox.com/scl/fi/n5m00eoydfedi0de1nh34/objectnav_hssd-hab_v0.2.5.zip?rlkey=zvosfrxu99si8xkfmkd623b4s&dl=0
# into $HABITAT_DATA/datasets/objectnav/hssd-hab, then:
unzip $HABITAT_DATA/datasets/objectnav/hssd-hab/objectnav_hssd-hab_v0.2.5.zip -d $HABITAT_DATA/datasets/objectnav/hssd-hab
```

```bash
# ProcTHOR scene data (ProcTHOR-hab): the code reads $HABITAT_DATA/scene_datasets/ai2thor-hab/ai2thor-hab/, the repo's own subfolder
git clone git@hf.co:datasets/hssd/ai2thor-hab $HABITAT_DATA/scene_datasets/ai2thor-hab
# ProcTHOR-hab as the code renders it (common/env_utils/procthor_hab_fixed.py): its uncompressed object glbs with their
# materials fixed and stray export triangles dropped, its stage glbs with their colors made linear, and its ProcTHOR scene instances (the only ones its lights are fit to; iTHOR, RoboTHOR and ArchitecTHOR are left out) set to Unity's linear color
# workflow, written next to it as ai2thor-hab-fixed/ (~18 GB), which env_registry.py resolves ProcTHOR-hab to; its lights
# come from common/env_utils/procthor_lights.json and procthor_light_fit.json (both committed).
huggingface-cli download hssd/ai2thor-hab --repo-type dataset --include "ai2thorhab-uncompressed/*" --local-dir $HABITAT_DATA/scene_datasets/ai2thor-hab  # its objects' uncompressed glbs (1.1 GB; gated: accept the dataset's terms, then huggingface-cli login)
PYTHONPATH=. python common/env_utils/procthor_hab_fixed.py
# Optional, not read by this repo: ProcTHOR ObjectNav episodes. Download
# https://www.dropbox.com/scl/fi/noizniosf3sjaolq54a6v/objectnav_procthor-hab_v0.2.5.zip?rlkey=g5q3mmpin8fqu66jqrkfqsy6l&e=1&dl=0
# into $HABITAT_DATA/datasets/objectnav/procthor-hab, then:
unzip $HABITAT_DATA/datasets/objectnav/procthor-hab/objectnav_procthor-hab_v0.2.5.zip -d $HABITAT_DATA/datasets/objectnav/procthor-hab
```

```
# Gibson scene data (mesh + semantics) -- see scripts/gen_gibson_semantics.sh for everything:
# downloads, the Datatool build, and the generation command
scripts/gen_gibson_semantics.sh --out $HABITAT_DATA/scene_datasets/gibson_semantic
```

```
# Download MP3D scene data
wget --no-check-certificate http://kaldir.vc.cit.tum.de/matterport/v1/tasks/mp3d_habitat.zip -O mp3d_habitat.zip
unzip mp3d_habitat.zip -d mp3d_habitat
cp mp3d_habitat/mp3d $HABITAT_DATA/scene_datasets/ -r 
wget --no-check-certificate https://dl.fbaipublicfiles.com/habitat/mp3d/config_v1/mp3d.scene_dataset_config.json -P $HABITAT_DATA/scene_datasets/mp3d/
```

```bash
# Static test sets (no simulator). Each set is downloaded as released into data/<set>/ and built into its COCO test set,
# datasets/<set>/test/ (registered as <set>_test), both at the repo root and gitignored. The downloads take ~70GB: on a small
# disk, make data/ a symlink to a larger one first, e.g. ln -s /path/to/large/disk/habitat-od-data data.
# The habitat_embodied_sl/static_datasets/ builders read data/ (RAW_DATA_DIR); notebooks/<set>_visualization.ipynb inspects each.
mkdir -p data
```

```bash
# NYU Depth V2's labeled subset (1,449 RGB-D frames, dense class and instance labels) as one MATLAB v7.3 .mat (~2.8GB).
mkdir -p data/nyu_depth_v2
wget -c https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat -P data/nyu_depth_v2
```

```bash
# SUN RGB-D (10,335 RGB-D frames, ~7.9GB): images/depth in data/sunrgbd/SUNRGBD/, plus the v2 global metadata .mat files
# (2D+3D box ground truth, per-image Rtilt/K calibration), read directly with scipy.io.loadmat.
mkdir -p data/sunrgbd
wget -c https://rgbd.cs.princeton.edu/data/SUNRGBD.zip -P data/sunrgbd
unzip -q data/sunrgbd/SUNRGBD.zip -d data/sunrgbd && rm data/sunrgbd/SUNRGBD.zip
wget -c https://rgbd.cs.princeton.edu/data/SUNRGBDMeta2DBB_v2.mat -P data/sunrgbd
wget -c https://rgbd.cs.princeton.edu/data/SUNRGBDMeta3DBB_v2.mat -P data/sunrgbd
```

```bash
# Objects365 v2 val (80,000 images, 365 classes, exhaustive boxes): annotations (~270MB) and 44 image patches (~17.5GB, each
# streamed into val/images/v{1,2}/patch<N>/ without keeping the archive) from the public mirror YOLOv5 also uses. Patches 0-15
# are v1, 16-43 v2; Detic's README lists patches up to 49, the mirror has none past 43. Detic's fix_o365_names.py then fixes
# typos in category names into annotations/zhiyuan_objv2_val_fixname.json.
o365=data/objects365
o365_url="https://dorc.ks3-cn-beijing.ksyun.com/data-set/2020Objects365%E6%95%B0%E6%8D%AE%E9%9B%86/val"
mkdir -p $o365/annotations $o365/val/images/v1 $o365/val/images/v2
wget -c $o365_url/zhiyuan_objv2_val.json -P $o365/annotations
for patch in $(seq 0 43); do
    version=$([ $patch -lt 16 ] && echo v1 || echo v2)
    curl -sfL $o365_url/images/$version/patch$patch.tar.gz | tar -xzC $o365/val/images/$version
done
python third_party/Detic/tools/fix_o365_names.py --ann $o365/annotations/zhiyuan_objv2_val.json \
    --fix_name_map third_party/Detic/datasets/metadata/Objects365_names_fix.csv
```

```bash
# EgoObjects v1.0 (github.com/facebookresearch/EgoObjects): 114K frames (79K train, 5.7K val, 29.5K test) from 9K+
# wearable-camera videos, 368 categories, annotations in LVIS's format. Its files are linked from
# https://ai.meta.com/datasets/egoobjects-downloads after accepting its license form; the links expire, so paste fresh ones
# below. Images ~40GB.
mkdir -p data/egoobjects/data
wget -c "<EgoObjectsV1_images.zip link>" -O data/egoobjects/EgoObjectsV1_images.zip
unzip -q data/egoobjects/EgoObjectsV1_images.zip -d data/egoobjects && rm data/egoobjects/EgoObjectsV1_images.zip
wget -c "<EgoObjectsV1_unified_train.json link>" -O data/egoobjects/data/EgoObjectsV1_unified_train.json
wget -c "<EgoObjectsV1_unified_eval.json link>" -O data/egoobjects/data/EgoObjectsV1_unified_eval.json
wget -c "<EgoObjectsV1_unified_metadata.json link>" -O data/egoobjects/data/EgoObjectsV1_unified_metadata.json
```

```bash
# Static test sets' builds, from data/ (LVIS val from Detic's datasets/, set up above) into datasets/: each set's 2,000 random
# images (--max-images, seed 0; NYU's 1,449 frames all), written twice with its classes counted on them
# (static_datasets/vocabulary.py): <set>_vanilla keeps every class, <set>_common_frequent those with more than 10 objects
# (LVIS's rare/common boundary). EgoObjects' needs its download above.
PYTHONPATH=. python habitat_embodied_sl/static_datasets/nyu_depth_v2.py datasets/nyu_vanilla --min-occurrences 1
PYTHONPATH=. python habitat_embodied_sl/static_datasets/nyu_depth_v2.py datasets/nyu_common_frequent
PYTHONPATH=. python habitat_embodied_sl/static_datasets/sunrgbd.py datasets/sunrgbd_vanilla --min-occurrences 1
PYTHONPATH=. python habitat_embodied_sl/static_datasets/sunrgbd.py datasets/sunrgbd_common_frequent
PYTHONPATH=. python habitat_embodied_sl/static_datasets/lvis_val.py datasets/lvis_vanilla --min-occurrences 1
PYTHONPATH=. python habitat_embodied_sl/static_datasets/lvis_val.py datasets/lvis_common_frequent
PYTHONPATH=. python habitat_embodied_sl/static_datasets/objects365.py datasets/objects365_vanilla --min-occurrences 1
PYTHONPATH=. python habitat_embodied_sl/static_datasets/objects365.py datasets/objects365_common_frequent
PYTHONPATH=. python habitat_embodied_sl/static_datasets/egoobjects.py datasets/egoobjects_vanilla --min-occurrences 1
PYTHONPATH=. python habitat_embodied_sl/static_datasets/egoobjects.py datasets/egoobjects_common_frequent
```

```bash
# Embodied SL datasets and runs (habitat_embodied_sl/README.md). procthor_16sc: record every train scene raw, one explore_train.py
# call each, build each into every variant's dataset, one build_dataset.py call each listing them, and collect every test scene into
# the test set, one explore_test.py call each (Running in that README), then pool each dataset's shards. The static test
# sets are built above.
for dataset in procthor_16sc_V1_pseudo procthor_16sc_V2_drop_add procthor_16sc_V3_cls_box_drop_add procthor_16sc_V4_full procthor_16sc_test; do
  PYTHONPATH=. python habitat_embodied_sl/merge.py datasets/$dataset
done
# Source, NORM, Mean-Teacher and embodied SL on each train variant, one run per GPU at a time (logs in outputs/procthor_16sc_runs/)
mkdir -p outputs && GPUS="1 2 3" nohup bash habitat_embodied_sl/run.sh > outputs/run.log 2>&1 &
```
