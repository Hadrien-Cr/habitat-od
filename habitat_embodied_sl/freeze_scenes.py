"""Freezes a K-shot collection config's scene list, shot_selection.scene_list (relative to the config): the scenes of
shot_selection.split picked greedily (common/env_utils/scene_cover.py's capped_cover_scenes) until every
shot_selection.vocab_name class has shot_selection.cover_k placed instances, or all it has, one scene per line in pick
order. select_shots.py then selects the shots in these scenes only, so the pool loads fewer scenes (see
scene_requirements.py for how many a class set needs).

Usage:
  PYTHONPATH=. python habitat_embodied_sl/freeze_scenes.py habitat_embodied_sl/config/procthor_placed20shot.yaml
  PYTHONPATH=. python habitat_embodied_sl/select_shots.py habitat_embodied_sl/config/procthor_placed20shot.yaml
"""
import argparse
from pathlib import Path

from omegaconf import OmegaConf

from common.env_utils.scene_cover import capped_cover_scenes
from habitat_embodied_sl.select_shots import split_placements


def main(config: Path) -> None:
    cfg = OmegaConf.load(config)
    placements = split_placements(cfg).query("class_name != 'unknown'")
    scenes = capped_cover_scenes(placements, cfg.shot_selection.cover_k)
    out_path = config.parent / cfg.shot_selection.scene_list
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(scenes) + "\n")
    print(f"{len(scenes)} of {placements.scene.nunique()} {cfg.shot_selection.split} scenes -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="K-shot collection config with shot_selection.cover_k and scene_list.")
    main(parser.parse_args().config)
