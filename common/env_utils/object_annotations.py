import glob
import itertools
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

import magnum as mn
import numpy as np
import pandas as pd
import trimesh
import yaml
import habitat_sim # type: ignore
import habitat.sims.habitat_simulator.sim_utilities as sutils # type: ignore

from common.env_utils.vocab_constants import (
    CLASS_LABELS_HSSD_400C, CLASS_LABELS_HSSD_80C, CLASS_LABELS_PROCTHOR_100C, CLASS_LABELS_PROCTHOR_30C, HSSD_400C_TO_VOCAB, PROCTHOR_NATIVE_TO_CLASS, PROCTHOR_NATIVE_VOCAB, PROCTHOR_VARIANT_SUFFIXES, VOCABULARIES,
)
from common.env_utils.visibility_utils import ConvexShape, box_shape, compute_obj_render_dimensions, compute_dimensions_from_obb, box_size_measures, SIZE_MEASURES
from common.utils.grid_utils import HabitatObjOccupancyGrid

HABITAT_DATA = os.environ.get("HABITAT_DATA")
BASE_DIR = os.environ.get("BASE_DIR")
assert BASE_DIR is not None, "BASE_DIR environment variable must be set to the repo root"

PROCTHOR_ROOT = os.path.join(str(HABITAT_DATA), "scene_datasets", "ai2thor-hab", "ai2thor-hab")
HSSD_ROOT = os.path.join(str(HABITAT_DATA), "scene_datasets", "hssd-hab")
HSSD_OBJECTS_CSV = os.path.join(HSSD_ROOT, "semantics", "objects.csv")
HSSD_DECOMPOSED_OBJECTS_CSV = os.path.join(HSSD_ROOT, "metadata", "fpmodels-with-decomposed.csv")  # objects.csv plus a row per decomposed object's part
HSSD_SCENES_GLOB = os.path.join(HSSD_ROOT, "scenes", "*.scene_instance.json")
HSSD_400C_SIZES_PATH = os.path.join(str(BASE_DIR), "common", "env_utils", "hssd_400c_sizes.csv")
HSSD_80C_SIZES_PATH = os.path.join(str(BASE_DIR), "common", "env_utils", "hssd_80c_sizes.csv")
PROCTHOR_100C_SIZES_PATH = os.path.join(str(BASE_DIR), "common", "env_utils", "procthor_100c_sizes.csv")
PROCTHOR_OBJ_SEMANTICS_PATH = os.path.join(str(BASE_DIR), "common", "env_utils", "procthor_obj_semantics_condensed.csv")


def get_obj_from_id(sim: habitat_sim.Simulator, obj_id: int):
    rom = sim.get_rigid_object_manager()
    if rom.get_library_has_id(obj_id):
        return rom.get_object_by_id(obj_id)
    return None

def object_world_mesh(obj, **load_kwargs) -> Optional[trimesh.Trimesh]:
    """obj's render mesh, loaded by trimesh.load with load_kwargs, scaled and posed in world coordinates, or None without a
    render asset on disk; skip_materials=True loads its geometry alone, much faster (1.4 s against 91 s for a ProcTHOR house)."""
    asset_path = obj.creation_attributes.render_asset_fullpath
    if not asset_path or not os.path.exists(asset_path):
        return None
    mesh = trimesh.load(asset_path, force="mesh", **load_kwargs)
    # the first visual node carries the COM recentering on top of obj.transformation, but not the template scale
    mesh.apply_scale(np.array(obj.scale))
    mesh.apply_transform(np.array(obj.visual_scene_nodes[0].absolute_transformation()))
    return mesh


def colored_mesh_asset(path: str, mesh: trimesh.Trimesh, color: tuple) -> str:
    """Exports mesh in the flat (r, g, b) color as a .glb at path, returned; a mesh asset, since primitives ignore force_flat_shading."""
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=[*color, 255]))
    mesh.export(path)
    return path


def colored_box_asset(path: str, color: tuple) -> str:
    """colored_mesh_asset of a unit cube."""
    return colored_mesh_asset(path, trimesh.creation.box(extents=(1.0, 1.0, 1.0)), color)


def objects_world_mesh(objects) -> trimesh.Trimesh:
    """One mesh merging every object's object_world_mesh, skipping those without a render asset on disk."""
    meshes = [object_world_mesh(obj) for obj in objects]
    return trimesh.util.concatenate([mesh for mesh in meshes if mesh is not None])


def strip_ceiling(scene: trimesh.Scene) -> trimesh.Scene:
    """scene with every node whose name contains "ceiling" (and its child geometry) removed, in place --
    ProcTHOR-hab stages bundle a ceiling mesh per room ("Ceiling#room|N|c"), HSSD-HAB stages sometimes bundle a
    patch of one ("geometry_ceiling.NNN"); other scanned datasets (Gibson, MP3D) have none."""
    ceiling_nodes = [node for node in scene.graph.nodes if "ceiling" in node.lower()]
    to_remove = {child for parent in ceiling_nodes for child in [parent, *scene.graph.transforms.children.get(parent, [])]}
    for node in to_remove:
        if node in scene.graph.nodes:
            scene.graph.transforms.remove_node(node)
    return scene


def asset_frame_rotation(up: mn.Vector3, front: mn.Vector3) -> np.ndarray:
    """4x4 rotation taking an asset's (up, front) frame onto habitat's world (geo.UP, geo.FRONT) frame."""
    source = np.stack([front, up, np.cross(front, up)])
    target = np.stack([habitat_sim.geo.FRONT, habitat_sim.geo.UP, np.cross(habitat_sim.geo.FRONT, habitat_sim.geo.UP)])
    rotation = np.eye(4)
    rotation[:3, :3] = target.T @ source
    return rotation


def stage_world_mesh(sim: habitat_sim.Simulator) -> Optional[trimesh.Trimesh]:
    """The stage's (the scene's static architectural shell) render mesh in world coordinates, ceiling stripped
    (strip_ceiling), or None without a render asset on disk."""
    stage = sim.get_stage_initialization_template()
    if not stage.render_asset_fullpath or not os.path.exists(stage.render_asset_fullpath):
        return None
    loaded = trimesh.load(stage.render_asset_fullpath, process=False)
    mesh = strip_ceiling(loaded).to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
    mesh.apply_scale(np.array(stage.scale))
    mesh.apply_transform(asset_frame_rotation(stage.orient_up, stage.orient_front))
    mesh.apply_translation(np.array(stage.origin))
    return mesh


def scene_world_mesh(sim: habitat_sim.Simulator) -> trimesh.Trimesh:
    """One mesh merging the stage and every placed object's world mesh -- the scene as currently assembled."""
    meshes = [stage_world_mesh(sim), *(object_world_mesh(obj) for obj in get_all_objects(sim))]
    return trimesh.util.concatenate([mesh for mesh in meshes if mesh is not None])


def object_shortname_from_handle(object_handle: str) -> str:
    """Strips the :_xxxx suffix habitat_sim appends to an object handle to distinguish
    multiple instances of the same placed object in the scene."""
    return object_handle.split("_:")[0]

def get_all_objects(sim: habitat_sim.Simulator):
    managers = [
        sim.get_rigid_object_manager(),
        sim.get_articulated_object_manager(),
    ]
    all_objects = []
    for mngr in managers:
        all_objects.extend(mngr.get_objects_by_handle_substring().values())
    return all_objects


def get_objects_info(sim, obj_name_to_class: dict[str, str], fallback_obj_name_to_class: dict[str, str]) -> list[dict]:
    out = []

    for obj_id, obj_handle in sutils.get_all_object_ids(sim).items():
        obj_name = object_shortname_from_handle(obj_handle)

        obj = get_obj_from_id(sim, obj_id)

        aabb = obj.collision_shape_aabb # type: ignore
        min_v = aabb.min
        max_v = aabb.max

        # 8 local box corners
        corners_local = [
            mn.Vector3(c) # type: ignore
            for c in itertools.product(
                [min_v.x, max_v.x],
                [min_v.y, max_v.y],
                [min_v.z, max_v.z],
            )
        ]

        corners_world = [
            obj.rotation.transform_vector(c) + obj.translation # type: ignore
            for c in corners_local
        ]
        center_world = obj.rotation.transform_vector(aabb.center()) + obj.translation # type: ignore

        if obj_name not in obj_name_to_class:
            class_name = "/u:" + fallback_obj_name_to_class.get(obj_name, "undefined")
        else:
            class_name = obj_name_to_class[obj_name]

        out.append({
            "object_id": obj_id,
            "obj_name": obj_name,
            "class_name": class_name,
            "position": obj.translation, # type: ignore
            "rotation": obj.rotation, # type: ignore
            "center": np.array(center_world),
            "corners": [
                (c.x, c.y, c.z)
                for c in corners_world
            ],
        })
    return out


@dataclass
class ObjectAnnotation:
    """Per-scene ground-truth object annotation for one env_name, as built by
    setup_semantic_labels() below. classes/obj_id_to_class_id/dimensions_by_obj_id/box_by_obj_id (each object's world box) and
    semantic_id_to_classid_obj_id() are what ObjectDetectorGTSensor.decompose_frame needs to
    turn a rendered semantic buffer into per-object detections, for any of the 4 envs.
    object_info_list/object_occupancy_grid (the top-down occupancy-map debug view exposed via
    ExplorationEnv.get_tdmap) are HSSD-HAB-only - None for the other 3
    envs, which have no equivalent handle-based object classification to build them from."""
    env_name: str
    classes: list[str]
    obj_id_to_class_id: dict[int, int]
    dimensions_by_obj_id: dict[int, np.ndarray]
    box_by_obj_id: dict[int, ConvexShape]
    object_info_list: Optional[list[dict]] = None
    object_occupancy_grid: Optional[HabitatObjOccupancyGrid] = None

    def get_classes(self) -> list[str]:
        return self.classes

    def semantic_id_to_classid_obj_id(self, semantic_id: int) -> Optional[tuple[int, int]]:
        if self.env_name in ("HSSD-HAB", "ProcTHOR-hab"):
            return semantic_id % 1000, semantic_id // 1000
        elif self.env_name in ("MP3D", "Gibson-Semantic"):
            obj_id = semantic_id
            class_id = self.obj_id_to_class_id.get(obj_id)
            return (class_id, obj_id) if class_id is not None else None
        else:
            raise NotImplementedError(f"Environment {self.env_name} not supported for object annotations")


def _half_axes_box(center: np.ndarray, half_axes: np.ndarray) -> ConvexShape:
    """The box centered at center whose half sides are half_axes' columns."""
    half_extents = np.linalg.norm(half_axes, axis=0)
    return box_shape(center, 2 * half_extents, half_axes / np.maximum(half_extents, 1e-9))


def object_render_box(obj) -> ConvexShape:
    """obj's render-mesh box (its root node's cumulative bounding box, which Bullet's collision margin does not inflate) in world coordinates."""
    bounds, transform = obj.root_scene_node.cumulative_bb, obj.transformation
    half_axes = [transform.transform_vector(axis * half) for axis, half in zip((mn.Vector3.x_axis(), mn.Vector3.y_axis(), mn.Vector3.z_axis()), bounds.size() / 2)]
    return _half_axes_box(np.array(transform.transform_point(bounds.center())), np.stack([np.array(axis) for axis in half_axes], axis=1))


def annotated_object_meshes(sim: habitat_sim.Simulator, annotation: ObjectAnnotation, classes: list) -> list[tuple[int, int, trimesh.Trimesh]]:
    """(object_id, class_id in classes, world mesh) of every scene object annotation labels with one of classes."""
    class_ids = {name: idx for idx, name in enumerate(classes)}
    names = {object_id: annotation.classes[class_id] for object_id, class_id in annotation.obj_id_to_class_id.items()}
    objects = [(object_id, class_ids[name], get_obj_from_id(sim, object_id)) for object_id, name in names.items() if name in class_ids]
    meshes = [(object_id, class_id, object_world_mesh(obj)) for object_id, class_id, obj in objects if obj is not None]
    return [(object_id, class_id, mesh) for object_id, class_id, mesh in meshes if mesh is not None]


@lru_cache(maxsize=None)
def template_main_categories(objects_csv: str) -> dict[str, str]:
    """{HSSD object template id: its main_category} of objects_csv (HSSD_OBJECTS_CSV or HSSD_DECOMPOSED_OBJECTS_CSV)."""
    objects = pd.read_csv(objects_csv, usecols=["id", "main_category"]).dropna()
    return dict(zip(objects["id"], objects["main_category"]))


def _hssd_target_class(vocab_name: str, obj_name: str, hssd_400c_class: str) -> str:
    """obj_name's class in vocab_name: for HSSD_80C its own main_category, a decomposed object's part included, even when
    its HSSD_400C class is "unknown", else its HSSD_400C class mapped into vocab_name. "unknown" for an HSSD_400C "unknown"
    without a main_category, for a main_category outside HSSD_80C (utensil) and for a part without one, since the mapping of a part's generic HSSD_400C class mislabels it (a knife's
    kitchen_appliance became coffee_maker)."""
    main_category = template_main_categories(HSSD_DECOMPOSED_OBJECTS_CSV).get(obj_name) if vocab_name == "HSSD_80C" else None
    if main_category is not None:
        return main_category if main_category in CLASS_LABELS_HSSD_80C else "unknown"
    if hssd_400c_class == "unknown" or (vocab_name == "HSSD_80C" and "_part_" in obj_name):
        return "unknown"
    return hssd_400c_class if vocab_name == "HSSD_400C" else HSSD_400C_TO_VOCAB[vocab_name][hssd_400c_class]


@lru_cache(maxsize=None)
def _load_hssd_vocab(vocab_name: str) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """HSSD-HAB's per-object categories: hssd_obj_semantics_condensed.csv maps object name -> HSSD_400C
    class, HSSD_400C_TO_VOCAB (vocab_constants.py) then maps that into vocab_name, except for HSSD_80C, read
    per object from metadata/fpmodels-with-decomposed.csv's main_category (template_main_categories) (_hssd_target_class). Static and
    scene-independent, so cached per vocab_name - setup_semantic_labels() below reruns on
    every episode reset/scene change, and re-parsing this CSV on every one would be wasteful.
    Returns (classes, target_vocab_object_annotations, hssd_400c_object_annotations):
    target_vocab_object_annotations is object_name -> vocab_name class name, excluding objects
    without a class in vocab_name ("unknown"); hssd_400c_object_annotations
    is object_name -> HSSD_400C class for every object including "unknown" ones, used only as
    get_objects_info's fallback label for objects target_vocab_object_annotations excludes."""
    if vocab_name not in VOCABULARIES:
        raise ValueError(f"Vocabulary {vocab_name} not recognized. Must be one of {VOCABULARIES.keys()}")
    classes, _, _ = VOCABULARIES[vocab_name]

    df_hssd_400c = pd.read_csv(os.path.join(str(BASE_DIR), "common", "env_utils", "hssd_obj_semantics_condensed.csv")).set_index("Object Hash")
    condensed_hssd_400c_vocab = df_hssd_400c.iloc[:,2].to_dict()

    target_vocab_object_annotations: dict[str, str] = {}
    hssd_400c_object_annotations: dict[str, str] = {}
    for obj_name, s in condensed_hssd_400c_vocab.items():
        hssd_400c_class = str(s).replace("/", "_")

        if "unknown" in hssd_400c_class or hssd_400c_class == "nan":
            hssd_400c_class = "unknown"

        assert hssd_400c_class in CLASS_LABELS_HSSD_400C, (hssd_400c_class, s)
        hssd_400c_object_annotations[str(obj_name)] = hssd_400c_class

        target_class = _hssd_target_class(vocab_name, str(obj_name), hssd_400c_class)
        if target_class != "unknown":
            target_vocab_object_annotations[str(obj_name)] = target_class

    return classes, target_vocab_object_annotations, hssd_400c_object_annotations


@lru_cache(maxsize=None)
def _resolve_native_vocab(env_name: str, vocab_name: str) -> list[str]:
    """Static, scene-independent native class list for MP3D/Gibson-Semantic - cached per
    (env_name, vocab_name) for the same reason as _load_hssd_vocab above."""
    if env_name == "MP3D":
        assert vocab_name == "MPCAT40", f"MP3D's native vocabulary is MPCAT40, got vocab_name={vocab_name!r}"
        return VOCABULARIES["MPCAT40"][0]
    elif env_name == "Gibson-Semantic":
        assert vocab_name == "COCO80", f"Gibson-Semantic's native vocabulary is COCO80, got vocab_name={vocab_name!r}"
        return VOCABULARIES["COCO80"][0]
    else:
        raise NotImplementedError(f"Environment {env_name} not supported for object annotations")


def _procthor_base_class(name: str) -> str:
    """name without a PROCTHOR_VARIANT_SUFFIXES suffix (AppleSliced -> Apple) when what remains is a class of its own."""
    return next((name[:-len(suffix)] for suffix in PROCTHOR_VARIANT_SUFFIXES if name.endswith(suffix) and name[:-len(suffix)] in PROCTHOR_NATIVE_TO_CLASS), name)


@lru_cache(maxsize=None)
def _procthor_class_ids(mapping_path: str) -> dict[int, int]:
    """{native semantic id habitat_sim applies to ProcTHOR-hab objects at load time: its CLASS_LABELS_PROCTHOR_100C index}, from
    configs/object_semantic_id_mapping.json, variants folded into their base class; "Undefined" and classes outside
    CLASS_LABELS_PROCTHOR_100C (never placed by ProcTHOR's own generator, or doorframe - see vocab_constants.py) left out."""
    name_to_id: dict[str, int] = json.load(open(mapping_path))
    unlisted = [name for name in name_to_id if name != "Undefined" and _procthor_base_class(name) not in PROCTHOR_NATIVE_TO_CLASS]
    assert not unlisted, f"ProcTHOR-hab classes missing from PROCTHOR_NATIVE_TO_CLASS: {unlisted}"
    return {
        native_id: CLASS_LABELS_PROCTHOR_100C.index(PROCTHOR_NATIVE_TO_CLASS[_procthor_base_class(name)])
        for name, native_id in name_to_id.items()
        if name != "Undefined" and PROCTHOR_NATIVE_TO_CLASS[_procthor_base_class(name)] in CLASS_LABELS_PROCTHOR_100C
    }


def _setup_hssd(sim, vocab_name: str) -> ObjectAnnotation:
    classes, target_vocab_object_annotations, hssd_400c_object_annotations = _load_hssd_vocab(vocab_name)
    class2int = {c: i for i, c in enumerate(classes)}

    obj_id_to_class_id: dict[int, int] = {}
    dimensions_by_obj_id: dict[int, np.ndarray] = {}
    box_by_obj_id: dict[int, ConvexShape] = {}

    for obj in get_all_objects(sim):
        obj_name = object_shortname_from_handle(obj.handle)

        if obj_name not in target_vocab_object_annotations:
            for node in obj.visual_scene_nodes:
                node.semantic_id = 0
            continue

        class_name = target_vocab_object_annotations[obj_name]
        class_id = class2int[class_name]

        for node in obj.visual_scene_nodes:
            node.semantic_id = obj.object_id * 1000 + class_id

        obj_id_to_class_id[obj.object_id] = class_id
        dimensions_by_obj_id[obj.object_id] = compute_obj_render_dimensions(obj)
        box_by_obj_id[obj.object_id] = object_render_box(obj)

    object_info_list = get_objects_info(sim, target_vocab_object_annotations, hssd_400c_object_annotations)
    object_occupancy_grid = HabitatObjOccupancyGrid(sim, meters_per_grid_pixel=0.125, list_object_info=object_info_list)

    return ObjectAnnotation(
        env_name="HSSD-HAB", classes=classes,
        obj_id_to_class_id=obj_id_to_class_id, dimensions_by_obj_id=dimensions_by_obj_id, box_by_obj_id=box_by_obj_id,
        object_info_list=object_info_list, object_occupancy_grid=object_occupancy_grid,
    )


def _setup_procthor(sim, vocab_name: str) -> ObjectAnnotation:
    # Places furniture as real rigid/articulated objects (like HSSD-HAB), each with its own
    # writable visual_scene_nodes - unlike its native per-category semantic id (which merges
    # same-class instances), we can bake a per-instance id here too.
    assert vocab_name == PROCTHOR_NATIVE_VOCAB, (
        f"ProcTHOR-hab's vocabulary is CLASS_LABELS_PROCTHOR_100C, got vocab_name={vocab_name!r}, expected {PROCTHOR_NATIVE_VOCAB!r}"
    )
    class_ids = _procthor_class_ids(os.path.join(PROCTHOR_ROOT, "configs", "object_semantic_id_mapping.json"))

    obj_id_to_class_id: dict[int, int] = {}
    dimensions_by_obj_id: dict[int, np.ndarray] = {}
    box_by_obj_id: dict[int, ConvexShape] = {}

    for obj in get_all_objects(sim):
        class_id = class_ids.get(obj.semantic_id)  # native id, applied by habitat_sim at load time - read before we overwrite it below

        if class_id is None:
            for node in obj.visual_scene_nodes:
                node.semantic_id = 0
            continue

        assert class_id < 1000, f"ProcTHOR-hab class id {class_id} too large to pack as object_id * 1000 + class_id"

        for node in obj.visual_scene_nodes:
            node.semantic_id = obj.object_id * 1000 + class_id

        obj_id_to_class_id[obj.object_id] = class_id
        dimensions_by_obj_id[obj.object_id] = compute_obj_render_dimensions(obj)
        box_by_obj_id[obj.object_id] = object_render_box(obj)

    return ObjectAnnotation(env_name="ProcTHOR-hab", classes=CLASS_LABELS_PROCTHOR_100C, obj_id_to_class_id=obj_id_to_class_id, dimensions_by_obj_id=dimensions_by_obj_id, box_by_obj_id=box_by_obj_id)


def _setup_native_semantic_scene(sim, env_name: str, vocab_name: str) -> ObjectAnnotation:
    # Native semantic_id is already a per-instance id baked into the scene mesh at
    # asset-authoring time - SemanticObject exposes no writable node to rewrite it (unlike
    # HSSD-HAB/ProcTHOR-hab's rigid/articulated objects), so there's nothing to bake here,
    # just a class lookup keyed by the id as-is.
    classes = _resolve_native_vocab(env_name, vocab_name)
    class2int = {c: i for i, c in enumerate(classes)}

    obj_id_to_class_id: dict[int, int] = {}
    dimensions_by_obj_id: dict[int, np.ndarray] = {}
    box_by_obj_id: dict[int, ConvexShape] = {}

    for sem_obj in sim.semantic_scene.objects:
        if sem_obj is None or sem_obj.category is None:
            continue

        class_name = sem_obj.category.name()
        if class_name not in class2int:
            continue

        obj_id_to_class_id[sem_obj.semantic_id] = class2int[class_name]
        dimensions_by_obj_id[sem_obj.semantic_id] = compute_dimensions_from_obb(sem_obj.obb)
        local_to_world = np.asarray(sem_obj.obb.local_to_world)
        box_by_obj_id[sem_obj.semantic_id] = _half_axes_box(local_to_world[:3, 3], local_to_world[:3, :3])

    return ObjectAnnotation(env_name=env_name, classes=classes, obj_id_to_class_id=obj_id_to_class_id, dimensions_by_obj_id=dimensions_by_obj_id, box_by_obj_id=box_by_obj_id)


def setup_semantic_labels(sim, env_name: str, vocab_name: str) -> ObjectAnnotation:
    """Builds the ObjectAnnotation for the scene currently loaded in `placed`, dispatching per
    env_name (HSSD-HAB/ProcTHOR-hab bake node.semantic_id = object_id * 1000 + class_id;
    MP3D/Gibson-Semantic read their already-unique native per-instance semantic_id as-is - see
    _setup_procthor/_setup_native_semantic_scene and CLAUDE.md for why). Call this again every
    time the scene changes; vocab resolution is cached internally so repeat calls only redo
    the genuinely per-scene work."""
    if env_name == "HSSD-HAB":
        return _setup_hssd(sim, vocab_name)
    elif env_name == "ProcTHOR-hab":
        return _setup_procthor(sim, vocab_name)
    elif env_name in ("MP3D", "Gibson-Semantic"):
        return _setup_native_semantic_scene(sim, env_name, vocab_name)
    else:
        raise NotImplementedError(f"Environment {env_name} not supported for object annotations")


def resolve_classes(env_name: str, vocab_name: str) -> list[str]:
    """Class list for (env_name, vocab_name) without needing a live sim, unlike
    setup_semantic_labels above -- for callers (coco_writer.py, collection.py's
    visualize_mosaic, agents.py's do_visualize) that only run once collection's simulator
    has closed. ProcTHOR-hab's only vocab_name is PROCTHOR_NATIVE_VOCAB."""
    if env_name == "ProcTHOR-hab":
        assert vocab_name == PROCTHOR_NATIVE_VOCAB, (
            f"ProcTHOR-hab's vocabulary is CLASS_LABELS_PROCTHOR_100C, got vocab_name={vocab_name!r}, expected {PROCTHOR_NATIVE_VOCAB!r}"
        )
        return CLASS_LABELS_PROCTHOR_100C
    elif env_name in ("MP3D", "Gibson-Semantic"):
        return _resolve_native_vocab(env_name, vocab_name)
    elif env_name == "HSSD-HAB":
        classes, _, _ = VOCABULARIES[vocab_name]
        return classes
    else:
        raise NotImplementedError(f"Environment {env_name} not supported for object annotations")


def vocabulary_classes(classes: list, vocab_name: str) -> list[str]:
    """classes, in their order, that VOCABULARIES' vocab_name has."""
    return [name for name in classes if name in VOCABULARIES[vocab_name][0]]


def kept_classes_from_args(args: Any) -> list[str]:
    """resolve_classes(args.env_name, args.vocab_name), minus "unknown", filtered to args.filter_classes if given."""
    full_classes = resolve_classes(args.env_name, args.vocab_name)
    return [c for c in full_classes if c != "unknown" and (not args.filter_classes or c in args.filter_classes)]


def _scene_paths(scene_glob: str) -> list[str]:
    return glob.glob(scene_glob)


def _all_procthor_scenes(procthor_root: str) -> list[str]:
    """Paths of every ProcTHOR scene (Train/Val/Test splits)."""
    return glob.glob(os.path.join(procthor_root, "configs", "scenes", "ProcTHOR", "**", "*.scene_instance.json"), recursive=True)


def _scene_placements(scene_paths: list[str]) -> list[tuple[str, np.ndarray]]:
    """(template name, scale) of every object instance placed in scene_paths' scenes."""
    instances = [inst for path in scene_paths for inst in json.load(open(path))["object_instances"]]
    return [(os.path.basename(inst["template_name"]), np.abs(inst["non_uniform_scale"])) for inst in instances]


def _scene_placements_by_scene(scene_paths: list[str]) -> dict[str, list[str]]:
    """{scene name: [template name, ...]} of every object instance placed in each scene_paths file, one entry per placed instance."""
    placements_by_scene = {}
    for path in scene_paths:
        scene_name = os.path.basename(path).removesuffix(".scene_instance.json")
        instances = json.load(open(path))["object_instances"]
        placements_by_scene[scene_name] = [os.path.basename(inst["template_name"]) for inst in instances]
    return placements_by_scene


def _template_dims_and_semantic_ids(dataset_config: str, template_names: set[str]) -> dict[str, tuple[np.ndarray, int]]:
    """Render-mesh dimensions and native semantic_id of each template with an exact config, read by instancing it once in a stage-less sim."""
    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_dataset_config_file = dataset_config
    backend_cfg.scene_id = "NONE"
    backend_cfg.enable_physics = True  # without physics the rigid object manager returns no objects
    sim = habitat_sim.Simulator(habitat_sim.Configuration(backend_cfg, [habitat_sim.agent.AgentConfiguration()]))
    rom = sim.get_rigid_object_manager()
    handles = {
        os.path.basename(handle).removesuffix(".object_config.json"): handle
        for handle in sim.get_object_template_manager().get_template_handles()
    }

    template_info: dict[str, tuple[np.ndarray, int]] = {}
    for name in template_names & handles.keys():
        obj = rom.add_object_by_template_handle(handles[name])
        template_info[name] = (compute_obj_render_dimensions(obj), obj.semantic_id)
        rom.remove_object_by_id(obj.object_id)
    sim.close()
    return template_info


def _class_size_table(placements: list[tuple[str, np.ndarray]], template_info: dict[str, tuple[np.ndarray, int]], class_of_template) -> pd.DataFrame:
    """Per-class placement count and min/max of each box_size_measures of the scaled render-mesh AABB, over every (template name, scale) placement."""
    rows = []
    for name, scale in placements:
        if name not in template_info:
            continue
        dims, semantic_id = template_info[name]
        class_name = class_of_template(name, semantic_id)
        if class_name is not None:
            rows.append({"class": class_name, **box_size_measures(dims * scale)})
    per_class = pd.DataFrame(rows).groupby("class")
    ranges = {f"{bound}_{name}": per_class[name].agg(bound) for name in SIZE_MEASURES for bound in ("min", "max")}
    return pd.DataFrame({"num_instances": per_class.size(), **ranges})


def _write_class_size_table(dataset_config: str, placements: list[tuple[str, np.ndarray]], class_of_template, output_path: str) -> None:
    template_info = _template_dims_and_semantic_ids(dataset_config, {name for name, _ in placements})
    _class_size_table(placements, template_info, class_of_template).round(6).to_csv(output_path)


def class_size_ranges(sizes_path: str) -> dict[str, dict[str, tuple[float, float]]]:
    """{class: {size measure: (min, max)}} of a hssd_hab_sizes/procthor_hab_sizes table."""
    table = pd.read_csv(sizes_path, index_col="class")
    return {
        class_name: {name: (row[f"min_{name}"], row[f"max_{name}"]) for name in SIZE_MEASURES}
        for class_name, row in table.iterrows()
    }


def hssd_hab_sizes(vocab_name: str, output_path: str) -> None:
    _, target_vocab_object_annotations, _ = _load_hssd_vocab(vocab_name)
    _write_class_size_table(
        os.path.join(HSSD_ROOT, "hssd-hab.scene_dataset_config.json"),
        _scene_placements(_scene_paths(HSSD_SCENES_GLOB)),
        lambda name, _: target_vocab_object_annotations.get(name),
        output_path,
    )


def procthor_hab_sizes(output_path: str = PROCTHOR_100C_SIZES_PATH) -> None:
    class_ids = _procthor_class_ids(os.path.join(PROCTHOR_ROOT, "configs", "object_semantic_id_mapping.json"))
    _write_class_size_table(
        os.path.join(PROCTHOR_ROOT, "ai2thor-hab.scene_dataset_config.json"),
        _scene_placements(_all_procthor_scenes(PROCTHOR_ROOT)),
        lambda _, native_id: CLASS_LABELS_PROCTHOR_100C[class_ids[native_id]] if native_id in class_ids else None,
        output_path,
    )


def _containing_names(names: set[str]) -> dict[str, set[str]]:
    """{name: the names of names containing it, case-insensitively, itself included}, each found by searching one text of
    every name (15,684 HSSD-HAB templates: 38 s compared pairwise)."""
    ordered = sorted(names)
    text = "\n".join(name.lower() for name in ordered)
    starts = np.cumsum([0] + [len(name) + 1 for name in ordered[:-1]])
    containing = {}
    for name in ordered:
        found, position = set(), text.find(name.lower())
        while position != -1:
            found.add(ordered[np.searchsorted(starts, position, side="right") - 1])
            position = text.find(name.lower(), position + 1)
        containing[name] = found
    return containing


def _instance_handles(names: list[str], containing: dict[str, set[str]]) -> list[str]:
    """habitat-sim's handle of each of a scene's placed templates names, in file order: the name suffixed _:NNNN, one more
    than the highest suffix of the scene's earlier handles containing the name, else 0000
    (ManagedContainerBase::getUniqueHandleFromCandidatePerType), so a pillow_2 placed after a pillow_24 is pillow_2_:0001."""
    highest: dict[str, int] = {}
    handles = []
    for name in names:
        highest[name] = max((highest[other] for other in containing[name] if other in highest), default=-1) + 1
        handles.append(f"{name}_:{highest[name]:04d}")
    return handles


def _classed_placements(scene_paths: list[str], template_classes) -> pd.DataFrame:
    """(scene, handle, class_name) of every object placed in scene_paths' scenes whose template template_classes (a
    mapping) classes, in file order, handle as habitat-sim names it (_instance_handles)."""
    placements_by_scene = _scene_placements_by_scene(scene_paths)
    containing = _containing_names({name for names in placements_by_scene.values() for name in names})
    rows = [(scene, name, handle) for scene, names in placements_by_scene.items() for name, handle in zip(names, _instance_handles(names, containing))]
    placements = pd.DataFrame(rows, columns=["scene", "object_hash", "handle"])
    placements = placements.assign(class_name=placements.object_hash.map(template_classes))
    return placements.dropna(subset=["class_name"])[["scene", "handle", "class_name"]]


def procthor_placements() -> pd.DataFrame:
    """(scene, handle, class_name) of every object placed in a ProcTHOR scene with a PROCTHOR_100C class in procthor_obj_semantics_condensed.csv."""
    template_classes = pd.read_csv(PROCTHOR_OBJ_SEMANTICS_PATH, index_col="object_hash").procthor_100c_class
    return _classed_placements(_all_procthor_scenes(PROCTHOR_ROOT), template_classes)


def hssd_scene_splits() -> dict[str, list[str]]:
    """{split: its scenes in scene_splits.yaml's order} of HSSD-HAB's train and val splits."""
    return yaml.safe_load(open(os.path.join(HSSD_ROOT, "scene_splits.yaml")))


def hssd_placements(vocab_name: str) -> pd.DataFrame:
    """(scene, handle, class_name) of every object placed in an HSSD-HAB scene with a vocab_name class, as _setup_hssd classes it."""
    _, target_vocab_object_annotations, _ = _load_hssd_vocab(vocab_name)
    return _classed_placements(_scene_paths(HSSD_SCENES_GLOB), target_vocab_object_annotations)


def procthor_hab_object_classes(output_path: str = PROCTHOR_OBJ_SEMANTICS_PATH) -> None:
    """One row per ProcTHOR-hab object template with a PROCTHOR_100C class: its name, that class, and its PROCTHOR_30C class (empty if none)."""
    class_ids = _procthor_class_ids(os.path.join(PROCTHOR_ROOT, "configs", "object_semantic_id_mapping.json"))
    config_paths = glob.glob(os.path.join(PROCTHOR_ROOT, "configs", "objects", "*.object_config.json"))
    template_names = {os.path.basename(path).removesuffix(".object_config.json") for path in config_paths}
    template_info = _template_dims_and_semantic_ids(os.path.join(PROCTHOR_ROOT, "ai2thor-hab.scene_dataset_config.json"), template_names)
    procthor_100c_classes = {name: CLASS_LABELS_PROCTHOR_100C[class_ids[sem_id]] for name, (_, sem_id) in template_info.items() if sem_id in class_ids}
    table = pd.Series(procthor_100c_classes, name="procthor_100c_class").rename_axis("object_hash").sort_index().to_frame()
    table["procthor_30c_class"] = table.procthor_100c_class.where(table.procthor_100c_class.isin(CLASS_LABELS_PROCTHOR_30C))
    table.to_csv(output_path)


if __name__ == "__main__":
    hssd_hab_sizes("HSSD_400C", HSSD_400C_SIZES_PATH)
    hssd_hab_sizes("HSSD_80C", HSSD_80C_SIZES_PATH)
    procthor_hab_sizes()
    procthor_hab_object_classes()
