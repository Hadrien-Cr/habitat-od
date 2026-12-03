# Matching habitat-sim's ProcTHOR-hab rendering to AI2-THOR's

ProcTHOR-hab (`hssd/ai2thor-hab`) is a port of ProcTHOR-10k's Unity houses. These scripts render the same views in both
simulators and fit habitat-sim's lights to Unity's look; the pipeline's ProcTHOR-hab rendering
(`common/env_utils/procthor_hab_fixed.py`, `common/env_utils/lighting.py`) comes from them.

## Running

Two environments: `habitat_od`, and `ai2thor` (`/media/datas1/hcrassou/envs/ai2thor`: Python 3.10, `ai2thor==5.0.0`,
whose CloudRendering build `~/.ai2thor` caches, `prior`, `UnityPy`). Call each env's `python` by its full path:
`conda activate` in a non-interactive shell can leave another env's `pip` and `python` first on `PATH`. Outputs go to
`tests/testdump/test_match_unity_habitat_sim/<scene>/`.

```bash
SCENES="ProcTHOR-Train-5 ProcTHOR-Train-9 ProcTHOR-Train-26 ProcTHOR-Train-11 ProcTHOR-Train-14"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python tests/test_match_unity_habitat_sim/habitat_views.py $SCENES        # habitat_od
CUDA_VISIBLE_DEVICES=1 PYTHONNOUSERSITE=1 PYTHONPATH=. /media/datas1/hcrassou/envs/ai2thor/bin/python tests/test_match_unity_habitat_sim/unity_render.py $SCENES
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python tests/test_match_unity_habitat_sim/calibrate.py \
    --fit ProcTHOR-Train-5 ProcTHOR-Train-9 ProcTHOR-Train-26 --test ProcTHOR-Train-11 ProcTHOR-Train-14  # habitat_od
```

| Script | Env | |
|---|---|---|
| `procthor_house.py` | both | output paths |
| `habitat_views.py` | habitat_od | per scene, up to 6 views (first object of each PROCTHOR_30C class), collected as `habitat_embodied_sl/collect_shots.py` collects shots |
| `unity_render.py` | ai2thor | the same views in Unity: `full`, and `ambient_only` (point and directional lights off), the agent moved out of the house |
| `calibrate.py` | habitat_od | fits the lights on `--fit` scenes, scores every scene: per-view and per-instance color mean absolute error to Unity, mosaics |
| `align.py` | either | which ProcTHOR-10k house a scene was ported from, and the frame change |
| `unity_assets.py` | ai2thor | Unity materials and textures, read from the build with UnityPy |
| `inspect_glb.py` | any (`python -I`) | a glb's textures and material values |

## Findings

- **Correspondence.** `ProcTHOR-<Split>-<i>` is ProcTHOR-10k's `<split>[i]` (Train, Val and Test checked), its frame
  Unity's mirrored in x.
- **Assets.** The port kept each material's base color and textures (at 256 px, KTX2/Basis-compressed; the gated
  dataset's `ai2thorhab-uncompressed/` objects have Unity's 512-1024 px JPEGs) but:
  - left `metallicFactor` out of 1240 object materials without a metal/rough texture, which glTF then reads as fully
    metal;
  - set `roughnessFactor` to 1 - Unity's `_GlossMapScale` where the metal/rough texture already holds 1 - smoothness,
    leaving near-mirrors (Armchair_207_4's leather rendered black);
  - dropped the stages' normal, occlusion and parallax maps (`SubwayTilesRough 2`'s bricks are only those maps).

  `procthor_hab_fixed.py` fixes the first two; the stage maps are not restored.
- **Color handling.** habitat-sim's PBR defaults read sRGB textures as linear and write linear values unencoded; Unity
  works in linear space. `procthor_hab_fixed.py`'s `LINEAR_WORKFLOW` turns both conversions on.
- **Lights.** Unity's interiors are lit by the skybox's ambient (ambient and reflection mode Skybox, intensity 1 in
  every scene), unoccluded, and the house's point lights; the directional light (sun) adds nothing indoors, the ceiling
  shadowing it. ProcTHOR-hab keeps none of them: no light setup in its configs or glbs.
- **Fit.** A three-direction ambient (from above, the sides, below, each its own color) plus each house's point lights,
  fit on 3 houses, holds on 2 held-out ones with other skyboxes. The ambient is spread over 32 dim lights: 6 strong ones
  each left a sharp highlight on glossy surfaces (doors, counters), which Unity's diffuse ambient does not. habitat-sim's
  PBR configs only switch features and pick the color handling: it ignores `ibl_diffuse_scale`, `ibl_specular_scale` and
  `direct_specular_scale`. Its environment lighting did not help: the skybox as an environment map rendered warm, and a
  uniform environment's reflections worsened objects. Splitting or lowering the point lights changed the error by under
  1 level. The fit keeps habitat-sim's ambient occlusion (HBAO), as the pipeline renders with it: mean absolute error to
  Unity 24-30 levels on the 5 houses (52-67 before); without HBAO it reaches 19-26, Unity darkening corners and contacts
  less.
- **Not matched.** Glossy wood and marble stay darker and more saturated than Unity's (its sky reflections); habitat-sim
  draws no shadows; it draws blended transparency (`alphaMode: BLEND`, 817 object materials, e.g. window and bowl glass)
  opaque, and the stages have no outdoors for windows to show; the stage maps above.
