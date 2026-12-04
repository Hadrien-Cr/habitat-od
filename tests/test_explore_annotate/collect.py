"""Records a train scene's SAM + Detic concept-graph mapping, as habitat_embodied_sl/explore_train.py does with
config/procthor_train20sc_collection.yaml, its run renamed test_collect_al_<steps>steps and recorded under
tests/test_explore_annotate/outputs/raw/, for build_graph.py to turn into an annotation graph.

Usage (on the GPU CUDA_VISIBLE_DEVICES names):
  export BASE_DIR=$(pwd) PYTHONNOUSERSITE=1  # HABITAT_DATA already exported, see INSTALL.MD
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python tests/test_explore_annotate/collect.py ProcTHOR-Train-0 --steps 1000
"""
import argparse
from pathlib import Path

from omegaconf import OmegaConf

from habitat_embodied_sl import explore_train

OUTPUT_DIR = Path(__file__).parent / "outputs"
_COLLECTION_CONFIG = Path(__file__).resolve().parents[2] / "habitat_embodied_sl" / "config" / "procthor_train20sc_collection.yaml"


def collection_config(steps: int) -> Path:
    """procthor_train20sc's collection config, steps_per_scene steps, its run recorded under OUTPUT_DIR/raw, saved there."""
    cfg = OmegaConf.load(_COLLECTION_CONFIG)
    cfg.run_name, cfg.raw_root, cfg.collection.steps_per_scene = f"test_collect_al_{steps}steps", str(OUTPUT_DIR / "raw"), steps
    path = OUTPUT_DIR / f"{cfg.run_name}_collection.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", help="Train scene to map, e.g. ProcTHOR-Train-0.")
    parser.add_argument("--steps", type=int, default=1000, help="Exploration steps (explore_train.py's steps_per_scene).")
    parser.add_argument("--overwrite", action="store_true", help="Remap the scene even if its raw record is complete.")
    args = parser.parse_args()
    explore_train.main(argparse.Namespace(scene=args.scene, config=str(collection_config(args.steps)), overwrite=args.overwrite))
