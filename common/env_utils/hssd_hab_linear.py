"""Writes HSSD-HAB as habitat_od renders it, under HSSD_LINEAR_ROOT next to hssd-hab's own files (left untouched): its
scene instances in linear_shading.py's workflow, lit by common/env_utils/lighting.py's hssd_lights, and a scene dataset
config of them and hssd-hab's own stages, objects and semantic lexicon. Its glbs follow glTF's color handling (sRGB
textures, linear factors), which LINEAR_WORKFLOW applies and habitat-sim's PBR defaults skip, lighting them by an indoor
environment map instead. An object folder holding a glb habitat-sim can't render (needs_fix) is mirrored under
HSSD_LINEAR_ROOT/objects, its files symlinked but those glbs, written fixed, and the config points at the mirror: a
material whose textures don't share one KHR_texture_transform (Magnum aborts loading its scene: 1 of hssd-hab's glbs, in
108736611_177263226) gets with_common_texture_transform, and a normal-mapped primitive loses its precomputed TANGENT
(habitat-sim 0.3.2's PBR shader then fails to compile without lights, as on load: 1 glb, in 102816114).
common/env_utils/env_registry.py resolves HSSD-HAB to it.

Usage (once, after hssd-hab is downloaded, see INSTALL.MD):
  PYTHONPATH=. python common/env_utils/hssd_hab_linear.py
"""
import glob
import json
import os
from typing import Dict, List, Optional

from common.env_utils.env_registry import ENV_SCENE_DATASET_CONFIG
from common.env_utils.glb_utils import read_glb, write_glb
from common.env_utils.linear_shading import write_pbr_config, write_scene_instances

HSSD_LINEAR_CONFIG = ENV_SCENE_DATASET_CONFIG["HSSD-HAB"]
HSSD_LINEAR_ROOT = os.path.dirname(HSSD_LINEAR_CONFIG)
HSSD_ROOT = os.path.dirname(HSSD_LINEAR_ROOT)


def _texture_infos(material: dict) -> List[dict]:
    """material's textureInfos, its pbrMetallicRoughness's first."""
    return [info for owner in (material.get("pbrMetallicRoughness", {}), material) for info in owner.values() if isinstance(info, dict) and "index" in info]


def _texture_transform(info: dict) -> Optional[dict]:
    return info.get("extensions", {}).get("KHR_texture_transform")


def has_mixed_texture_transforms(material: dict) -> bool:
    return len({json.dumps(_texture_transform(info), sort_keys=True) for info in _texture_infos(material)}) > 1


def with_common_texture_transform(material: dict) -> dict:
    """material, every texture sampled through its first texture's KHR_texture_transform (habitat-sim reads one per material)."""
    first, *others = _texture_infos(material)
    for info in others:
        extensions = info.setdefault("extensions", {})
        extensions.pop("KHR_texture_transform", None)
        if _texture_transform(first) is not None:
            extensions["KHR_texture_transform"] = _texture_transform(first)
    return material


def _normal_mapped_tangent_primitives(gltf: dict) -> List[dict]:
    normal_mapped = {index for index, material in enumerate(gltf.get("materials", [])) if "normalTexture" in material}
    primitives = [primitive for mesh in gltf.get("meshes", []) for primitive in mesh["primitives"]]
    return [primitive for primitive in primitives if "TANGENT" in primitive["attributes"] and primitive.get("material") in normal_mapped]


def needs_fix(gltf: dict) -> bool:
    return any(has_mixed_texture_transforms(material) for material in gltf.get("materials", [])) or bool(_normal_mapped_tangent_primitives(gltf))


def _write_fixed_glb(source: str, target: str) -> None:
    with open(source, "rb") as glb:
        gltf, data = read_glb(glb.read())
    gltf["materials"] = [with_common_texture_transform(material) if has_mixed_texture_transforms(material) else material for material in gltf["materials"]]
    for primitive in _normal_mapped_tangent_primitives(gltf):
        del primitive["attributes"]["TANGENT"]
    with open(target, "wb") as out:
        out.write(write_glb(gltf, data))


def _mirror_folder(folder: str, mirror: str, fixed_glbs: List[str]) -> None:
    """mirror holding a symlink to each of folder's files, but fixed_glbs, written fixed (_write_fixed_glb)."""
    os.makedirs(mirror, exist_ok=True)
    for source in glob.glob(os.path.join(folder, "*")):
        target = os.path.join(mirror, os.path.basename(source))
        if os.path.lexists(target):
            os.remove(target)
        if source in fixed_glbs:
            _write_fixed_glb(source, target)
        else:
            os.symlink(source, target)


def write_fixed_objects(objects_dir: str) -> Dict[str, str]:
    """{hssd-hab object folder: its mirror under objects_dir} of each folder holding a glb that needs_fix."""
    broken = [path for path in glob.glob(os.path.join(HSSD_ROOT, "objects", "*", "*.glb")) if needs_fix(read_glb(open(path, "rb").read())[0])]
    mirrors = {folder: os.path.join(objects_dir, os.path.basename(folder)) for folder in {os.path.dirname(path) for path in broken}}
    for folder, mirror in mirrors.items():
        _mirror_folder(folder, mirror, broken)
    return mirrors


def _object_paths(original_paths: List[str], mirrors: Dict[str, str]) -> List[str]:
    """original_paths made absolute, each pattern matching a mirrored folder expanded into its folders, mirrors in place."""
    paths = []
    for pattern in (os.path.join(HSSD_ROOT, path) for path in original_paths):
        folders = sorted(glob.glob(pattern))
        paths += [mirrors.get(folder, folder) for folder in folders] if mirrors.keys() & set(folders) else [pattern]
    return paths


def write_dataset_config(pbr_path: str, mirrors: Dict[str, str]) -> None:
    """HSSD_LINEAR_CONFIG: hssd-hab's stage, object and semantic lexicon paths made absolute, object folders replaced by
    their mirrors, and the PBR config and scene instances."""
    original = json.load(open(os.path.join(HSSD_ROOT, "hssd-hab.scene_dataset_config.json")))
    dataset = {
        "stages": {"paths": {".json": [os.path.join(HSSD_ROOT, path) for path in original["stages"]["paths"][".json"]]}},
        "objects": {"paths": {".json": _object_paths(original["objects"]["paths"][".json"], mirrors)}},
        "pbr_ibl_configs": {"paths": {".json": [os.path.dirname(pbr_path)]}},
        "scene_instances": {**original["scene_instances"], "paths": {".json": ["scenes"]}},
        "semantic_scene_descriptor_instances": {name: os.path.join(HSSD_ROOT, path) for name, path in original["semantic_scene_descriptor_instances"].items()},
    }
    with open(HSSD_LINEAR_CONFIG, "w") as out:
        json.dump(dataset, out, indent=2)


def main() -> None:
    pbr_path = os.path.join(HSSD_LINEAR_ROOT, "pbr", "linear_workflow.pbr_config.json")
    write_pbr_config(pbr_path)
    write_scene_instances(os.path.join(HSSD_ROOT, "scenes"), os.path.join(HSSD_LINEAR_ROOT, "scenes"), pbr_path)
    write_dataset_config(pbr_path, write_fixed_objects(os.path.join(HSSD_LINEAR_ROOT, "objects")))
    print(f"wrote {HSSD_LINEAR_CONFIG}")


if __name__ == "__main__":
    main()
