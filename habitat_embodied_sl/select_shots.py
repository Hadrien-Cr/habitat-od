"""Fills a K-shot collection config's shots: (kshot_pipeline.md, Shot pool; e.g. config/procthor_placed20shot.yaml) with each
shot_selection.vocab_name class's first occurrences in the frozen scene list shot_selection.scene_list (relative to the
config, written by freeze_scenes.py): going through its scenes in shot_selection.split's order (ProcTHOR-hab's by
index, HSSD-HAB's as its scene_splits.yaml lists them) and each scene's placements in file order, a class's first
shot_selection.shots_per_class placements of distinct assets (object templates), so its shots never repeat a model; a
class with fewer distinct assets is topped up with its first placement in each next scene it has no shot in. A class's
shots are listed distinct assets first, so its first K are its K-shot set for any smaller K. Classes the split never
places are printed. Rewrites the config from the line after shots: on, so everything above it, comments
included, stays as written.

Usage:
  PYTHONPATH=. python habitat_embodied_sl/select_shots.py habitat_embodied_sl/config/procthor_placed20shot.yaml
"""
import argparse
import textwrap
from pathlib import Path
from typing import List

import pandas as pd
import yaml
from omegaconf import DictConfig, OmegaConf

from common.env_utils.object_annotations import hssd_placements, hssd_scene_splits, object_shortname_from_handle, procthor_placements
from common.env_utils.vocab_constants import VOCABULARIES

_SHOTS_KEY = "\nshots:"


def split_scenes(env_name: str, split: str, placements: pd.DataFrame) -> list[str]:
    """split's scenes of env_name in selection order."""
    if env_name == "HSSD-HAB":
        return hssd_scene_splits()[split]
    prefix = f"ProcTHOR-{split.capitalize()}-"
    return sorted((scene for scene in placements.scene.unique() if scene.startswith(prefix)), key=lambda scene: int(scene.removeprefix(prefix)))


def split_placements(cfg: DictConfig) -> pd.DataFrame:
    """(scene, handle, class_name, rank) of every cfg.shot_selection.vocab_name class placement in its split's scenes,
    rank the scene's in split_scenes' order."""
    selection, env_name = cfg.shot_selection, cfg.object_params.env_name
    placements = hssd_placements(cfg.object_params.vocab_name) if env_name == "HSSD-HAB" else procthor_placements()
    scene_rank = {scene: rank for rank, scene in enumerate(split_scenes(env_name, selection.split, placements))}
    in_split = placements[placements.scene.isin(scene_rank) & placements.class_name.isin(VOCABULARIES[selection.vocab_name][0])]
    return in_split.assign(rank=in_split.scene.map(scene_rank))


def first_occurrences(cfg: DictConfig, scenes: List[str]) -> pd.DataFrame:
    """(scene, handle, class_name) of each cfg.shot_selection.vocab_name class's first shots_per_class placements of
    distinct assets in scenes, then its top-ups from scenes it has no shot in (_scene_top_up), each in split order."""
    in_scenes = split_placements(cfg).query("scene in @scenes")
    ordered = in_scenes.assign(asset=in_scenes.handle.map(object_shortname_from_handle)).sort_values("rank", kind="stable")
    shots_per_class = cfg.shot_selection.shots_per_class
    distinct = ordered.drop_duplicates(["class_name", "asset"]).groupby("class_name").head(shots_per_class)
    return pd.concat([distinct, _scene_top_up(ordered, distinct, shots_per_class)])


def _scene_top_up(ordered: pd.DataFrame, picked: pd.DataFrame, shots_per_class: int) -> pd.DataFrame:
    """ordered's first placement of a class in each scene picked has none of it in, as many as it falls short of shots_per_class."""
    used = set(zip(picked.class_name, picked.scene))
    unused = ordered[[pair not in used for pair in zip(ordered.class_name, ordered.scene)]].drop_duplicates(["class_name", "scene"])
    short_by = unused.class_name.map(shots_per_class - picked.class_name.value_counts()).fillna(shots_per_class)
    return unused[unused.groupby("class_name").cumcount() < short_by]


def main(config: Path) -> None:
    cfg = OmegaConf.load(config)
    selected = first_occurrences(cfg, (config.parent / cfg.shot_selection.scene_list).read_text().split())
    classes = [name for name in VOCABULARIES[cfg.shot_selection.vocab_name][0] if name in set(selected.class_name)]
    shots = {name: [[scene, handle] for scene, handle in selected[selected.class_name == name][["scene", "handle"]].itertuples(index=False)] for name in classes}
    text = config.read_text()
    header = text[:text.index("\n", text.index(_SHOTS_KEY) + 1) + 1]
    config.write_text(header + textwrap.indent(yaml.safe_dump(shots, default_flow_style=None, sort_keys=False, width=1000), "  "))
    print(f"{len(classes)} classes, {len(selected)} shots in {selected.scene.nunique()} scenes: {' '.join(selected.scene.unique())}")
    print(f"never placed in {cfg.shot_selection.split}: {sorted(set(VOCABULARIES[cfg.shot_selection.vocab_name][0]) - set(classes) - {'unknown'})}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="K-shot collection config with a shot_selection: block and a shots: line, its last key.")
    main(parser.parse_args().config)
