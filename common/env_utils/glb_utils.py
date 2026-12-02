"""Reading and writing a binary glTF (.glb) of one embedded buffer as its JSON and binary chunk, and the arrays and node
transforms of its meshes, for asset fixes (procthor_hab_fixed.py)."""
import json
import struct
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import quaternion

_COMPONENT_DTYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_TYPE_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
_ELEMENT_ARRAY_BUFFER = 34963


def read_glb(glb: bytes) -> Tuple[dict, bytes]:
    """(glTF JSON, binary chunk) of glb."""
    json_length = struct.unpack("<I", glb[12:16])[0]
    bin_start = 20 + json_length
    bin_length = struct.unpack("<I", glb[bin_start:bin_start + 4])[0]
    return json.loads(glb[20:bin_start]), glb[bin_start + 8:bin_start + 8 + bin_length]


def write_glb(gltf: dict, data: bytes) -> bytes:
    """The glb of gltf and its binary chunk data, both padded to 4 bytes."""
    data += b"\0" * (-len(data) % 4)
    gltf["buffers"][0]["byteLength"] = len(data)
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    chunks = struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(data), 0x004E4942) + data
    return struct.pack("<III", 0x46546C67, 2, 12 + len(chunks)) + chunks


def accessor_array(gltf: dict, data: bytes, index: int) -> np.ndarray:
    """(count, width) values of gltf's accessor index, read from data through its buffer view's stride."""
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    dtype, width = np.dtype(_COMPONENT_DTYPES[accessor["componentType"]]), _TYPE_WIDTHS[accessor["type"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", dtype.itemsize * width)
    return np.ndarray((accessor["count"], width), dtype, data, start, (stride, dtype.itemsize)).copy()


def append_indices(gltf: dict, data: bytes, primitive: dict, indices: np.ndarray) -> bytes:
    """data with indices appended, primitive's indices now a new accessor of them, of its old one's component type."""
    component_type = gltf["accessors"][primitive["indices"]]["componentType"]
    values = indices.astype(_COMPONENT_DTYPES[component_type]).tobytes()
    data += b"\0" * (-len(data) % 4)
    gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(values), "target": _ELEMENT_ARRAY_BUFFER})
    gltf["accessors"].append({"bufferView": len(gltf["bufferViews"]) - 1, "componentType": component_type, "count": int(indices.size), "type": "SCALAR"})
    primitive["indices"] = len(gltf["accessors"]) - 1
    return data + values


def _local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion.as_rotation_matrix(np.quaternion(w, x, y, z)) * np.array(node.get("scale", [1.0, 1.0, 1.0]))
    matrix[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
    return matrix


def mesh_instances(gltf: dict) -> Dict[int, List[np.ndarray]]:
    """{mesh index: the 4x4 world transform of each node of the default scene drawing it}."""
    instances = defaultdict(list)
    stack = [(node, np.eye(4)) for node in gltf["scenes"][gltf.get("scene", 0)]["nodes"]]
    while stack:
        index, parent = stack.pop()
        node = gltf["nodes"][index]
        world = parent @ _local_matrix(node)
        if "mesh" in node:
            instances[node["mesh"]].append(world)
        stack += [(child, world) for child in node.get("children", [])]
    return dict(instances)
