"""Portable run configuration and subprocess environment."""

from pathlib import Path
import hashlib
import json
import os

from spatialafford.randomness import DEFAULT_SEED

REPO = Path(__file__).resolve().parents[1]
MODELS = ("qwen", "molmo", "molmo2")
STAGES = (
    "index",
    "presegment",
    "project",
    "track",
    "geometry",
    "cvc",
    "tcd",
    "ground_initial",
    "sam_initial",
    "aggregate_initial",
    "hro",
    "ground_hro",
    "sam_hro",
    "aggregate_hro",
    "rpr",
    "evaluate",
)


def _merge(base, override):
    """Recursively merge a small profile into its base configuration."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _read_config(path, stack=()):
    import yaml

    path = Path(path).resolve()
    if path in stack:
        raise ValueError("Circular config inheritance: " + " -> ".join(map(str, (*stack, path))))
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a YAML mapping")
    parent = cfg.pop("extends", None)
    if not parent:
        return cfg
    parent = Path(os.path.expandvars(str(parent))).expanduser()
    parent = parent if parent.is_absolute() else path.parent / parent
    return _merge(_read_config(parent, (*stack, path)), cfg)


def load_config(path):
    path = Path(path).resolve()
    cfg = _read_config(path)
    # Paths in configs are relative to the repository, independent of shell cwd.
    for key in (
        "data_root",
        "scene_json_root",
        "parsing_dir",
        "run_dir",
        "gt_dir",
        "sam3_code",
        "sam3_bpe_path",
        "scene_object_vocab_dir",
        "initial_object_segmentation_dir",
        "local_runtime_dir",
    ):
        value = cfg.get(key)
        if value:
            p = Path(os.path.expandvars(str(value))).expanduser()
            cfg[key] = str((REPO / p).resolve() if not p.is_absolute() else p.resolve())
    for key, value in cfg.get("checkpoints", {}).items():
        p = Path(os.path.expandvars(str(value))).expanduser()
        cfg["checkpoints"][key] = str((REPO / p).resolve() if not p.is_absolute() else p.resolve())
    cfg.setdefault("seed", DEFAULT_SEED)
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    cfg.setdefault("containment_same_class_only", True)
    cfg.setdefault("select_all_rgb_frames", False)
    cfg.setdefault("cvc_select_all_rgb_frames", False)
    cfg.setdefault("tracking_frame_stride", 1)
    cfg.setdefault("gpus", list(range(8)))
    cfg.setdefault("models", ["qwen"])
    if not cfg["gpus"] or len(set(cfg["gpus"])) != len(cfg["gpus"]):
        raise ValueError("gpus must contain distinct device IDs")
    if any(m not in MODELS for m in cfg["models"]):
        raise ValueError("models must be qwen, molmo or molmo2")
    cfg.setdefault("cpu_workers", 16)
    if "hro_max_new_images" in cfg and (
        type(cfg["hro_max_new_images"]) is not int or cfg["hro_max_new_images"] < 1
    ):
        raise ValueError("hro_max_new_images must be a positive integer")
    cfg.setdefault("frame_stride", 5)
    cfg.setdefault("presegment", {"confidence": 0.1, "image_size": 1036})
    cfg["presegment"].setdefault("backend", "sam3")
    cfg["presegment"].setdefault(
        "api", "ultralytics" if cfg["presegment"]["backend"] == "sam3" else "official"
    )
    cfg["presegment"].setdefault("confidence", 0.1)
    cfg["presegment"].setdefault("image_size", 1036)
    if cfg["presegment"]["backend"] not in ("sam31", "sam3"):
        raise ValueError("presegment.backend must be sam31 or sam3")
    vocabulary_mode = cfg["presegment"].get(
        "vocabulary_mode", "scene_vlm" if cfg.get("scene_object_vocab_dir") else "scene_questions"
    )
    if vocabulary_mode not in ("scene_questions", "scene_vlm"):
        raise ValueError(
            "presegment.vocabulary_mode must be scene_questions or scene_vlm; vocabularies are scene-specific"
        )
    if vocabulary_mode == "scene_vlm" and not cfg.get("scene_object_vocab_dir"):
        raise ValueError("scene_vlm vocabulary requires scene_object_vocab_dir")
    if cfg["frame_stride"] < 1:
        raise ValueError("frame_stride must be positive")
    if "select_all_rgb_frames" in cfg and not isinstance(cfg["select_all_rgb_frames"], bool):
        raise ValueError("select_all_rgb_frames must be boolean")
    if "cvc_select_all_rgb_frames" in cfg and not isinstance(
        cfg["cvc_select_all_rgb_frames"], bool
    ):
        raise ValueError("cvc_select_all_rgb_frames must be boolean")
    for name in ("cvc_batch_size", "grounding_batch_size", "max_num_seqs"):
        batches = cfg.get("inference", {}).get(name, {})
        if not isinstance(batches, dict) or any(
            m not in MODELS or type(n) is not int or n < 1 for m, n in batches.items()
        ):
            raise ValueError(f"inference.{name} must map model names to positive integers")
    if "containment_same_class_only" in cfg and not isinstance(
        cfg["containment_same_class_only"], bool
    ):
        raise ValueError("containment_same_class_only must be boolean")
    for key in ("data_root", "parsing_dir", "run_dir", "checkpoints"):
        if not cfg.get(key):
            raise ValueError(f"Missing config field: {key}")
    selected = cfg.get("scenes") or [
        p.stem for p in sorted(Path(cfg["parsing_dir"]).glob("*.json")) if p.stem.isdigit()
    ]
    cfg["scenes"] = list(map(str, selected))
    if not cfg["scenes"]:
        raise ValueError("No scenes selected")
    cfg["config_path"] = str(path)
    return cfg


def run_environment(cfg):
    algorithms = REPO / "spatialafford" / "algorithms"
    paths = [REPO, algorithms]
    paths += [algorithms / p for p in ("tracking", "selection", "grounding", "refinement")]
    return {
        **os.environ,
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": os.pathsep.join(map(str, paths)),
        "SPATIALAFFORD_CONFIG": cfg["config_path"],
        "SPATIALAFFORD_SEED": str(cfg.get("seed", DEFAULT_SEED)),
        "PYTHONHASHSEED": str(cfg.get("seed", DEFAULT_SEED)),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "SPATIALAFFORD_CACHE_DIR": str(Path(cfg["run_dir"]) / "cache"),
        **({"HF_ENDPOINT": cfg["hf_endpoint"]} if cfg.get("hf_endpoint") else {}),
    }


def freeze_config(cfg):
    root = Path(cfg["run_dir"])
    root.mkdir(parents=True, exist_ok=True)
    content = {k: v for k, v in cfg.items() if k != "config_path"}
    signature = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    record = root / "run_config.json"
    if record.exists() and json.loads(record.read_text())["sha256"] != signature:
        raise ValueError("Existing run uses another configuration. Choose a new run_dir.")
    from spatialafford.io import atomic_json

    if not record.exists():
        atomic_json(record, {"sha256": signature, "config": content})
    atomic_json(
        root / "shards.json",
        {"shards": [cfg["scenes"][i :: len(cfg["gpus"])] for i in range(len(cfg["gpus"]))]},
    )
    return root
