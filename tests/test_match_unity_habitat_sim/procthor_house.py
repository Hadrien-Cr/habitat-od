"""Where this folder's scripts write each ProcTHOR-hab scene's outputs."""
from pathlib import Path

TESTDUMP_DIR = Path(__file__).resolve().parents[1] / "testdump" / "test_match_unity_habitat_sim"


def scene_dir(scene: str) -> Path:
    return TESTDUMP_DIR / scene


def views_json(scene: str) -> Path:
    """habitat_views.py's views of scene: each one's name (its class), camera record and valid ground-truth instances."""
    return scene_dir(scene) / "views.json"


def single_dir(scene: str, handle: str) -> Path:
    """single_object.py's outputs for the object of handle alone in scene."""
    return TESTDUMP_DIR / "single" / f"{scene}_{handle.replace(':', '')}"


def skybox_dir(scene: str, skybox: str) -> Path:
    """skybox_render.py's frames of scene's views lit by skybox's ambient alone."""
    return scene_dir(scene) / "skyboxes" / skybox
