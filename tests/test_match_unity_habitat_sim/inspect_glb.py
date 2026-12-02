"""Prints what a glb's materials hold, to compare ProcTHOR-hab's assets with Unity's (unity_assets.py): its extensions,
each image's format and size (KTX2/Basis ones from their header; Blender's glTF importer can't decode them), and per
material its baseColorFactor (linear), metallic and roughness factors, texture slots, and the metal/rough texture's G
(roughness) and B (metallic) means. Reads only the glb's own bytes; downloaded glbs are untrusted, so run with python -I.

Usage:
  python -I tests/test_match_unity_habitat_sim/inspect_glb.py $HABITAT_DATA/scene_datasets/ai2thor-hab/ai2thor-hab/assets/objects/Armchair_207_4.glb
"""
import io
import json
import struct
import sys

import numpy as np
from PIL import Image

_KTX2_MAGIC = b"\xabKTX 20\xbb\r\n\x1a\n"
_SLOTS = (("color", "baseColorTexture"), ("metal/rough", "metallicRoughnessTexture"))


def chunks(path: str) -> tuple:
    data = open(path, "rb").read()
    json_length = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + json_length]), data[20 + json_length + 8:]


def image_bytes(gltf: dict, binary: bytes, image: dict) -> bytes:
    view = gltf["bufferViews"][image["bufferView"]]
    return binary[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]]


def image_format(blob: bytes) -> str:
    if blob[:12] == _KTX2_MAGIC:
        return "KTX2 %dx%d" % struct.unpack("<II", blob[20:28])
    image = Image.open(io.BytesIO(blob))
    return f"{image.format} {image.size[0]}x{image.size[1]}"


def roughness_metallic_means(gltf: dict, binary: bytes, texture: dict) -> list:
    entry = gltf["textures"][texture["index"]]
    source = entry["source"] if "source" in entry else entry["extensions"]["KHR_texture_basisu"]["source"]
    blob = image_bytes(gltf, binary, gltf["images"][source])
    if blob[:12] == _KTX2_MAGIC:
        return None
    return (np.asarray(Image.open(io.BytesIO(blob)).convert("RGB")).reshape(-1, 3)[:, 1:].mean(axis=0) / 255).round(3).tolist()


def describe_material(gltf: dict, binary: bytes, material: dict) -> str:
    pbr = material.get("pbrMetallicRoughness", {})
    slots = [name for name, key in _SLOTS if key in pbr] + [name for name in ("normal", "occlusion") if f"{name}Texture" in material]
    texture = pbr.get("metallicRoughnessTexture")
    means = roughness_metallic_means(gltf, binary, texture) if texture else None
    return f"{material.get('name')}: baseColorFactor {pbr.get('baseColorFactor')} metallic {pbr.get('metallicFactor')} roughness {pbr.get('roughnessFactor')} slots {slots} metal/rough G,B means {means}"


if __name__ == "__main__":
    for path in sys.argv[1:]:
        gltf, binary = chunks(path)
        print(path, "| extensions", gltf.get("extensionsUsed"), "| images", [image_format(image_bytes(gltf, binary, image)) for image in gltf.get("images", [])])
        for material in gltf.get("materials", []):
            print("  ", describe_material(gltf, binary, material))
