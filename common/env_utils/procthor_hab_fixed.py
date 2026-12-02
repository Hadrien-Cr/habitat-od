"""Writes ProcTHOR-hab as habitat_od renders it, under PROCTHOR_FIXED_ROOT next to ai2thor-hab (left untouched): every
object's glb from the dataset's uncompressed set (PROCTHOR_UNCOMPRESSED_OBJECTS: Unity's 512-1024 px textures as JPEG; the
default set's are 256 px KTX2, which habitat-sim decodes from sRGB on load and LINEAR_WORKFLOW (linear_shading.py) decodes again, darkening and
saturating them) with its materials fixed (fixed_material) and its export debris dropped (without_specks), next to
ai2thor-hab's own config; every stage's glb with its
colors made linear (linear_color_material), next to its config; every ProcTHOR scene instance in linear_shading.py's workflow,
lit by lighting.py's procthor_lights (fit to ProcTHOR-10k's houses alone, so iTHOR's, RoboTHOR's and ArchitecTHOR's
scenes are left out); and a scene dataset config of them. common/env_utils/env_registry.py resolves
ProcTHOR-hab to it. The object configs keep their native semantic_id, so object_annotations.py's classes are unchanged.

Usage (once, after ai2thor-hab and its uncompressed objects are downloaded, see INSTALL.MD):
  PYTHONPATH=. python common/env_utils/procthor_hab_fixed.py
"""
import glob
import json
import os
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np

from common.env_utils.env_registry import ENV_SCENE_DATASET_CONFIG
from common.env_utils.glb_utils import accessor_array, append_indices, mesh_instances, read_glb, write_glb
from common.env_utils.linear_shading import write_pbr_config, write_scene_instances
from common.env_utils.object_annotations import PROCTHOR_ROOT

PROCTHOR_FIXED_CONFIG = ENV_SCENE_DATASET_CONFIG["ProcTHOR-hab"]
PROCTHOR_FIXED_ROOT = os.path.dirname(PROCTHOR_FIXED_CONFIG)
PROCTHOR_UNCOMPRESSED_OBJECTS = os.path.join(os.path.dirname(PROCTHOR_ROOT), "ai2thorhab-uncompressed", "assets", "objects")
SPECK_MAX_AREA_M2 = 1e-5
SPECK_MIN_GAP_M = 0.02


def fixed_material(pbr: dict) -> dict:
    """pbr with roughnessFactor 1 where a metallicRoughnessTexture holds the roughness (ProcTHOR-hab's port set it to
    1 - Unity's GlossMapScale, which times the texture's own 1 - smoothness leaves near-mirrors), and metallicFactor 0
    where neither is set (glTF then reads 1: fully metal, 1240 of ProcTHOR-hab's object materials)."""
    if "metallicRoughnessTexture" in pbr:
        return {**pbr, "roughnessFactor": 1.0}
    return {"metallicFactor": 0.0, **pbr}


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def linear_color_material(pbr: dict) -> dict:
    """pbr with its baseColorFactor sRGB-decoded: the stages' port copied Unity's sRGB colors into glTF's linear factor,
    washing out walls and floors."""
    if "baseColorFactor" not in pbr:
        return pbr
    *rgb, alpha = pbr["baseColorFactor"]
    return {**pbr, "baseColorFactor": [*srgb_to_linear(np.array(rgb)).tolist(), alpha]}


def fixed_materials(gltf: dict, fix) -> dict:
    """gltf, each of its materials' pbrMetallicRoughness replaced by fix of it."""
    for material in gltf.get("materials", []):
        material["pbrMetallicRoughness"] = fix(material.get("pbrMetallicRoughness", {}))
    return gltf


def _world_triangles(gltf: dict, data: bytes, primitive: dict, transform: np.ndarray) -> np.ndarray:
    """(T, 3, 3) corners of primitive's triangles under the 4x4 world transform."""
    positions = accessor_array(gltf, data, primitive["attributes"]["POSITION"])
    return (positions @ transform[:3, :3].T + transform[:3, 3])[accessor_array(gltf, data, primitive["indices"]).reshape(-1, 3)]


def _instance_triangles(gltf: dict, data: bytes) -> Dict[Tuple[int, int, int], np.ndarray]:
    """{(mesh, primitive, instance): its _world_triangles} of every primitive of every mesh a scene node draws."""
    return {
        (mesh_index, primitive_index, instance): _world_triangles(gltf, data, primitive, transform)
        for mesh_index, transforms in mesh_instances(gltf).items()
        for primitive_index, primitive in enumerate(gltf["meshes"][mesh_index]["primitives"])
        for instance, transform in enumerate(transforms)
    }


def _areas(triangles: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)


def speck_triangles(gltf: dict, data: bytes) -> Dict[Tuple[int, int], np.ndarray]:
    """{(mesh, primitive): which of its triangles are specks in every instance of its mesh}: under SPECK_MAX_AREA_M2, their
    center more than SPECK_MIN_GAP_M outside the box of the asset's larger triangles. ProcTHOR-hab's export left such
    debris in 96 objects (every alarm clock, bins, wall paintings and photos), 2-40 cm off: a stray pixel in their masks
    and their boxes inflated."""
    triangles = _instance_triangles(gltf, data)
    body = [corners[_areas(corners) > SPECK_MAX_AREA_M2].reshape(-1, 3) for corners in triangles.values()]
    body = np.concatenate(body) if body else np.empty((0, 3))
    if not len(body):
        return {}
    low, high = body.min(axis=0), body.max(axis=0)
    specks = defaultdict(lambda: True)
    for (mesh_index, primitive_index, _), corners in triangles.items():
        centers = corners.mean(axis=1)
        gaps = np.maximum(np.maximum(low - centers, centers - high), 0.0).max(axis=1)
        specks[mesh_index, primitive_index] = specks[mesh_index, primitive_index] & (_areas(corners) <= SPECK_MAX_AREA_M2) & (gaps > SPECK_MIN_GAP_M)
    return dict(specks)


def _without_empty_meshes(gltf: dict) -> dict:
    """gltf without its meshes left without any primitive, the nodes drawing them drawing nothing."""
    kept = [index for index, mesh in enumerate(gltf["meshes"]) if mesh["primitives"]]
    renumbered = {old: new for new, old in enumerate(kept)}
    gltf["meshes"] = [gltf["meshes"][index] for index in kept]
    for node in gltf["nodes"]:
        if "mesh" in node and node["mesh"] in renumbered:
            node["mesh"] = renumbered[node["mesh"]]
        elif "mesh" in node:
            del node["mesh"]
    return gltf


def without_specks(gltf: dict, data: bytes) -> Tuple[dict, bytes]:
    """(gltf, data) without speck_triangles: each primitive with some drawing its other triangles from new indices
    appended to data, those with nothing else dropped."""
    specks = {key: flags for key, flags in speck_triangles(gltf, data).items() if flags.any()}
    for (mesh_index, primitive_index), flags in specks.items():
        primitive = gltf["meshes"][mesh_index]["primitives"][primitive_index]
        if not flags.all():
            data = append_indices(gltf, data, primitive, accessor_array(gltf, data, primitive["indices"]).reshape(-1, 3)[~flags])
    emptied = {key for key, flags in specks.items() if flags.all()}
    for mesh_index, mesh in enumerate(gltf["meshes"]):
        mesh["primitives"] = [primitive for index, primitive in enumerate(mesh["primitives"]) if (mesh_index, index) not in emptied]
    return _without_empty_meshes(gltf), data


def write_objects(objects_dir: str) -> None:
    """Each of ai2thor-hab's object configs under objects_dir, its uncompressed glb next to it with fixed_material and
    without_specks."""
    os.makedirs(objects_dir, exist_ok=True)
    for config_path in glob.glob(os.path.join(PROCTHOR_ROOT, "configs", "objects", "*.object_config.json")):
        name = os.path.basename(config_path).removesuffix(".object_config.json")
        config = json.load(open(config_path))
        with open(os.path.join(PROCTHOR_UNCOMPRESSED_OBJECTS, f"{name}.glb"), "rb") as glb:
            gltf, data = read_glb(glb.read())
        fixed = write_glb(*without_specks(fixed_materials(gltf, fixed_material), data))
        with open(os.path.join(objects_dir, f"{name}.glb"), "wb") as out:
            out.write(fixed)
        with open(os.path.join(objects_dir, f"{name}.object_config.json"), "w") as out:
            json.dump({**config, "render_asset": f"{name}.glb"}, out)


def write_stages(stages_dir: str) -> None:
    """Each of ai2thor-hab's stage configs under stages_dir, at its own relative path, its glb next to it with
    linear_color_material."""
    original_dir = os.path.join(PROCTHOR_ROOT, "configs", "stages")
    for source in glob.glob(os.path.join(original_dir, "**", "*.stage_config.json"), recursive=True):
        config = json.load(open(source))
        target_dir = os.path.join(stages_dir, os.path.dirname(os.path.relpath(source, original_dir)))
        os.makedirs(target_dir, exist_ok=True)
        glb_name = os.path.basename(config["render_asset"])
        with open(os.path.join(os.path.dirname(source), config["render_asset"]), "rb") as glb:
            gltf, data = read_glb(glb.read())
        fixed = write_glb(fixed_materials(gltf, linear_color_material), data)
        with open(os.path.join(target_dir, glb_name), "wb") as out:
            out.write(fixed)
        with open(os.path.join(target_dir, os.path.basename(source)), "w") as out:
            json.dump({**config, "render_asset": glb_name}, out)


def write_dataset_config(pbr_path: str) -> None:
    """PROCTHOR_FIXED_CONFIG: the fixed stages, objects, PBR config and ProcTHOR scene instances."""
    original = json.load(open(os.path.join(PROCTHOR_ROOT, "ai2thor-hab.scene_dataset_config.json")))
    dataset = {
        "stages": {"paths": {".json": [path.replace("configs/stages", "stages") for path in original["stages"]["paths"][".json"]]}},
        "objects": {"paths": {".json": ["objects"]}},
        "pbr_ibl_configs": {"paths": {".json": [os.path.dirname(pbr_path)]}},
        "scene_instances": {"paths": {".json": ["scenes/ProcTHOR/*"]}},
    }
    with open(PROCTHOR_FIXED_CONFIG, "w") as out:
        json.dump(dataset, out, indent=2)


def main() -> None:
    write_stages(os.path.join(PROCTHOR_FIXED_ROOT, "stages"))
    write_objects(os.path.join(PROCTHOR_FIXED_ROOT, "objects"))
    pbr_path = os.path.join(PROCTHOR_FIXED_ROOT, "pbr", "linear_workflow.pbr_config.json")
    write_pbr_config(pbr_path)
    write_scene_instances(os.path.join(PROCTHOR_ROOT, "configs", "scenes", "ProcTHOR"), os.path.join(PROCTHOR_FIXED_ROOT, "scenes", "ProcTHOR"), pbr_path)
    write_dataset_config(pbr_path)
    print(f"wrote {PROCTHOR_FIXED_CONFIG}")


if __name__ == "__main__":
    main()
