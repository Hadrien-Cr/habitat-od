"""Reads materials and textures straight out of the AI2-THOR Unity build (~/.ai2thor/releases/*/data.unity3d) with UnityPy,
to compare with ProcTHOR-hab's glbs (inspect_glb.py). `materials NAME...` prints each material of those names: its
shader's _Color (sRGB), _Metallic, _Glossiness and _GlossMapScale, and each texture slot's texture name and size, with the
_MainTex mean color and the _MetallicGlossMap channel means (R metallic, A smoothness). `textures REGEX` prints every
Texture2D whose name matches: size and format. Runs in the ai2thor env (UnityPy); loading the 1 GB bundle takes ~20 s.

Usage:
  PYTHONNOUSERSITE=1 /media/datas1/hcrassou/envs/ai2thor/bin/python tests/test_match_unity_habitat_sim/unity_assets.py materials "SubwayTilesRough 2" "GreyFloor 2"
  PYTHONNOUSERSITE=1 /media/datas1/hcrassou/envs/ai2thor/bin/python tests/test_match_unity_habitat_sim/unity_assets.py textures "Sofa|SubwayTiles"
"""
import argparse
import glob
import os
import re

import numpy as np
import UnityPy

_CHANNEL_MEANS = {"_MainTex": "RGB", "_MetallicGlossMap": "RGBA"}


def unity_objects(type_name: str) -> dict:
    """{path id: object reader} of every object of type_name in the build's bundle."""
    bundle = UnityPy.load(glob.glob(os.path.expanduser("~/.ai2thor/releases/thor-CloudRendering-*/*_Data/data.unity3d"))[0])
    return {obj.path_id: obj for obj in bundle.objects if obj.type.name == type_name}


def texture_slot(key: str, texture) -> tuple:
    """(texture name, width, its channel means for _CHANNEL_MEANS slots)."""
    mode = _CHANNEL_MEANS.get(key)
    means = np.asarray(texture.image.convert(mode)).reshape(-1, len(mode)).mean(axis=0).round().tolist() if mode else None
    return texture.m_Name, texture.m_Width, means


def print_materials(names: list) -> None:
    textures = unity_objects("Texture2D")
    for reader in unity_objects("Material").values():
        material = reader.read()
        if material.m_Name not in names:
            continue
        properties = material.m_SavedProperties
        colors = {key: [round(value, 3) for value in (color.r, color.g, color.b)] for key, color in properties.m_Colors if key == "_Color"}
        floats = {key: round(value, 3) for key, value in properties.m_Floats if key in ("_Metallic", "_Glossiness", "_GlossMapScale")}
        slots = {key: texture_slot(key, textures[entry.m_Texture.path_id].read()) for key, entry in properties.m_TexEnvs if entry.m_Texture and entry.m_Texture.path_id in textures}
        print(material.m_Name, colors, floats, slots)


def print_textures(pattern: str) -> None:
    for reader in unity_objects("Texture2D").values():
        texture = reader.read()
        if re.search(pattern, texture.m_Name, re.IGNORECASE):
            print(texture.m_Name, f"{texture.m_Width}x{texture.m_Height}", str(texture.m_TextureFormat).split(".")[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("materials").add_argument("names", nargs="+")
    subparsers.add_parser("textures").add_argument("pattern")
    args = parser.parse_args()
    if args.command == "materials":
        print_materials(args.names)
    else:
        print_textures(args.pattern)
