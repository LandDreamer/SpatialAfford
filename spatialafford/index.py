"""Create model-independent RGB/pose metadata without segmentation or GT labels."""

import json
from pathlib import Path
from spatialafford.io import atomic_json


def records(path):
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list) or any(
        not isinstance(r, dict) or not r.get("desc_id") for r in rows
    ):
        raise ValueError(f"Expected a list of parsed descriptions: {path}")
    return rows


def object_prompts(rows):
    names = []

    def append(value):
        values = [value] if isinstance(value, str) else value if isinstance(value, list) else []
        for v in values:
            name = str(v).strip().lower()
            if name and name not in names:
                names.append(name)

    for row in rows:
        for key in ("objects", "main_object", "locator_object", "on_object", "near_object"):
            append(row.get(key))
        for rel in row.get("relations") or []:
            append(rel.get("subject"))
            append(rel.get("objects"))
    return names


def segmentation_prompts(cfg, scene):
    """Collect all questions in this scene, or use this scene's original VLM vocabulary."""
    root = cfg.get("scene_object_vocab_dir")
    mode = cfg["presegment"].get("vocabulary_mode", "scene_vlm" if root else "scene_questions")
    if mode == "scene_questions":
        names = object_prompts(records(Path(cfg["parsing_dir"]) / (scene + ".json")))
    elif mode == "scene_vlm":
        if not root:
            raise ValueError("scene_vlm vocabulary requires scene_object_vocab_dir")
        data = json.loads((Path(root) / (scene + ".json")).read_text())
        counts = data.get("object_counts") or {}
        names = []
        seen = set()
        minimum = int(cfg["presegment"].get("min_count", 1))
        for value in data.get("objects_union", []):
            if not isinstance(value, str):
                continue
            name = value.strip()
            key = name.lower()
            if not name or key in seen:
                continue
            seen.add(key)
            if minimum > 1 and counts and int(counts.get(name, 0)) < minimum:
                continue
            if name.split()[-1] in ("wall", "floor"):
                continue
            names.append(name)
    else:
        raise ValueError("Unknown vocabulary_mode: " + str(mode))
    limits = [int(cfg["presegment"].get("max_prompts", 0)), int(cfg.get("max_prompts", 0))]
    limit = min((n for n in limits if n > 0), default=0)
    return names[:limit] if limit > 0 else names


def _build_index_serial(cfg):
    import numpy as np
    from spatialafford.data.scenefun3d.data_parser import DataParser

    raw = Path(cfg["data_root"])
    out = Path(cfg["run_dir"]) / "scene_index"
    parser = DataParser(str(raw))
    for scene in cfg["scenes"]:
        if (out / (scene + ".json")).is_file():
            continue
        parsed = records(Path(cfg["parsing_dir"]) / (scene + ".json"))
        existing = (
            Path(cfg["scene_json_root"]) / (scene + ".json") if cfg.get("scene_json_root") else None
        )
        if existing and existing.is_file():
            source = json.loads(existing.read_text())
            videos = source["videos_info"]
            for video, frames in videos.items():
                for timestamp, old in list(frames.items()):
                    info = {
                        k: v
                        for k, v in old.items()
                        if k in ("frame_id", "rot_k", "pose", "intrinsic")
                    }
                    stem = f"{video}_{timestamp}"
                    info["image_path"] = str(raw / scene / video / "hires_wide" / (stem + ".jpg"))
                    info["depth_path"] = str(raw / scene / video / "hires_depth" / (stem + ".png"))
                    frames[timestamp] = info
        else:
            videos = {}
            for folder in sorted((raw / scene).iterdir()):
                if not folder.is_dir() or not (folder / "hires_wide").is_dir():
                    continue
                video = folder.name
                rgb = parser.get_rgb_frames(scene, video)
                depth = parser.get_depth_frames(scene, video)
                intrinsics = parser.get_camera_intrinsics(scene, video)
                poses = parser.get_camera_trajectory(scene, video)
                frames = {}
                for timestamp, image in sorted(rgb.items(), key=lambda pair: float(pair[0])):
                    if timestamp not in depth:
                        continue
                    pose = parser.get_interpolated_pose(timestamp, poses)
                    if pose is None or not np.isfinite(pose).all():
                        continue
                    kkey = min(intrinsics, key=lambda t: abs(float(t) - float(timestamp)))
                    k = parser.read_camera_intrinsics(intrinsics[kkey], format="matrix")
                    frames[timestamp] = {
                        "frame_id": timestamp,
                        "image_path": image,
                        "depth_path": depth[timestamp],
                        "pose": np.asarray(pose).tolist(),
                        "intrinsic": np.asarray(k).tolist(),
                    }
                if frames:
                    videos[video] = frames
        if not videos:
            raise ValueError(f"No calibrated RGB/depth views for scene {scene}")
        names = object_prompts(parsed)
        meta = {
            "visit_id": scene,
            "video_ids": list(videos),
            "mesh_path": str(raw / scene / (scene + "_laser_scan.ply")),
            "descriptions": [
                {"desc_id": r["desc_id"], "description": r["description"]} for r in parsed
            ],
            "query_objects": names,
            "affordance_querys": [],
            "affordance_objects": [],
        }
        # No initial masks or GT annotations are copied into this metadata index.
        atomic_json(
            out / (scene + ".json"),
            {
                "meta_info": meta,
                "videos_info": videos,
                "video_annotations": {v: {} for v in videos},
            },
        )
    return {
        "scenes": len(cfg["scenes"]),
        "segmentation_copied": False,
        "GT_annotations_copied": False,
    }


def build_index(cfg):
    from concurrent.futures import ThreadPoolExecutor

    # Each scene has independent calibration files and output metadata.
    with ThreadPoolExecutor(
        max_workers=min(cfg.get("cpu_workers", 16), len(cfg["scenes"]))
    ) as pool:
        list(pool.map(lambda scene: _build_index_serial({**cfg, "scenes": [scene]}), cfg["scenes"]))
    return {
        "scenes": len(cfg["scenes"]),
        "segmentation_copied": False,
        "GT_annotations_copied": False,
    }
