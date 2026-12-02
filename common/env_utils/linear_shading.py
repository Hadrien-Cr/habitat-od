"""Unity's linear color workflow for a habitat-sim scene dataset: a PBR config of LINEAR_WORKFLOW and copies of the
dataset's scene instances shaded by it and lit by the default light setup, which ExplorationEnv sets to
common/env_utils/lighting.py's lights (a scene dataset's default_attributes do not reach the scene's objects' shading).
procthor_hab_fixed.py and hssd_hab_linear.py write their datasets with it."""
import glob
import json
import os

# habitat-sim's PBR defaults read sRGB textures as linear, write linear values unencoded and light by an indoor
# environment map (IBL); this sRGB-decodes textures, sRGB-encodes the output and lights by the light setup alone
LINEAR_WORKFLOW = {"enable_ibl": False, "enable_direct_lights": True, "map_mat_txtr_to_linear": True, "map_output_to_srgb": True, "use_direct_tonemap": False}


def write_pbr_config(pbr_path: str) -> None:
    os.makedirs(os.path.dirname(pbr_path), exist_ok=True)
    with open(pbr_path, "w") as out:
        json.dump(LINEAR_WORKFLOW, out)


def write_scene_instances(original_dir: str, scenes_dir: str, pbr_path: str) -> None:
    """Each scene instance under original_dir under scenes_dir, at its own relative path, shaded by the PBR config at
    pbr_path and lit by the default light setup."""
    for source in glob.glob(os.path.join(original_dir, "**", "*.scene_instance.json"), recursive=True):
        target = os.path.join(scenes_dir, os.path.relpath(source, original_dir))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as out:
            json.dump({**json.load(open(source)), "default_lighting": "", "default_pbr_shader_config": pbr_path}, out)
