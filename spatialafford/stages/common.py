"""Run-local paths used by algorithm adapters; no historical experiment inputs."""

import importlib.util, os
from pathlib import Path
from spatialafford.config import REPO, load_config
from spatialafford.io import atomic_json as atomic
from spatialafford.randomness import seed_everything

CFG = load_config(os.environ["SPATIALAFFORD_CONFIG"])
seed_everything(CFG["seed"])
ROOT = Path(CFG["run_dir"])
SOURCE = REPO / "spatialafford" / "algorithms"
BASE = (ROOT / "runtime").resolve()
RAW = Path(CFG["data_root"])
REL = Path(CFG["parsing_dir"])
SCENEJSON = ROOT / "scene_index"
TRACK = ROOT / "tracks" / "query_union"
GEO = ROOT / "geometry"
SAM = Path(CFG["checkpoints"]["sam2"])
MODELS = ROOT / "checkpoints"
SCENES = CFG["scenes"]
NUM_SHARDS = len(CFG["gpus"])


def runtime(model):
    return BASE / model


def module(path, name="spatialafford_algorithm"):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def relation():
    m = module(
        SOURCE / "selection/cvc.py",
        "cvc_relation",
    )
    m.DEFAULT_SCENE_JSON_ROOT = SCENEJSON
    m.DEFAULT_DESC_OBJ_REL_DIR = REL
    m.DEFAULT_TRACK_DATA_SOURCE_DIR = TRACK
    return m


def initialize():
    for p in [ROOT, ROOT / "reports", BASE, GEO, MODELS, ROOT / "logs"]:
        p.mkdir(parents=True, exist_ok=True)
    for model in CFG["models"]:
        (ROOT / "logs" / model).mkdir(parents=True, exist_ok=True)
        p = MODELS / model
        if not p.exists():
            try:
                p.symlink_to(Path(CFG["checkpoints"][model]), target_is_directory=True)
            except FileExistsError:
                if p.resolve() != Path(CFG["checkpoints"][model]).resolve():
                    raise RuntimeError("Model link points to another checkpoint")
