from __future__ import annotations
from spatialafford.randomness import stable_seed

import json
import os
import pickle
import re
from pathlib import Path

import numpy as np


def atomic_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


def parse_rk_list(text: str):
    parts = [p for p in re.split(r"[\s,]+", str(text or "").strip()) if p]
    out = []
    for part in parts:
        match = re.match(r"^(\d+)\s*-\s*(\d+)$", part)
        if match:
            start, end = int(match.group(1)), int(match.group(2))
            out.extend(range(start, end + (1 if start <= end else -1), 1 if start <= end else -1))
        elif part.isdigit():
            out.append(int(part))
    return list(dict.fromkeys(x for x in out if x >= 1))


def _parse_frame_name(name: str):
    match = re.match(r"rank_(\d+)_vid_(.+?)_t_(.+?)(?:_origin)?\.(jpg|png)$", str(name))
    if not match:
        return None
    return {"rank": int(match.group(1)), "video_id": match.group(2), "t": match.group(3)}


def _prefer_origin(path) -> str:
    path = Path(str(path))
    if not path.stem.endswith("_origin"):
        candidate = path.with_name(f"{path.stem}_origin{path.suffix}")
        if candidate.is_file():
            return str(candidate)
    return str(path)


def _frame_from_item(item):
    if isinstance(item, dict):
        image_path = item.get("saved_image") or item.get("out_image_path") or item.get("image_path")
        rank = item.get("rank")
        video_id = item.get("video_id")
        timestamp = item.get("t", item.get("frame_id"))
        if rank is None or video_id is None or timestamp is None or not str(image_path or "").strip():
            return None
        return {
            "rank": int(rank), "video_id": str(video_id), "t": str(timestamp),
            "image_path": _prefer_origin(image_path),
        }
    path = Path(str(item))
    info = _parse_frame_name(path.name)
    if info is None:
        return None
    return {**info, "image_path": _prefer_origin(path)}


def list_picked_frames(desc_dir: Path):
    desc_dir = Path(desc_dir)
    out = []
    for json_name, key in (("picked.json", "picked"), ("selected.json", "rows")):
        path = desc_dir / json_name
        if out or not path.is_file():
            continue
        try:
            items = (json.loads(path.read_text()) or {}).get(key) or []
        except Exception:
            items = []
        out.extend(frame for frame in (_frame_from_item(x) for x in items) if frame is not None)
    if not out:
        out.extend(
            frame for frame in (_frame_from_item(path) for path in desc_dir.iterdir() if path.is_file())
            if frame is not None
        )
    return sorted(out, key=lambda x: int(x.get("rank", 10**9)))


def safe_name(text: str, limit: int = 80) -> str:
    value = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(text or ""))
    return re.sub(r"_+", "_", value).strip("_")[: int(limit)]


def frames_from_summary_row(row: dict):
    frames = []
    for key in ("saved", "picked", "rows"):
        items = row.get(key) or []
        if not frames and isinstance(items, (list, tuple)):
            frames.extend(frame for frame in (_frame_from_item(x) for x in items) if frame is not None)
    if not frames:
        best = row.get("best") if isinstance(row.get("best"), dict) else {}
        frame = _frame_from_item({
            "rank": 1,
            "video_id": best.get("video_id"),
            "t": best.get("t", best.get("frame_id")),
            "image_path": best.get("saved_image") or best.get("rgb_path") or best.get("image_path"),
        })
        if frame is not None:
            frames.append(frame)
    return sorted(frames, key=lambda x: int(x.get("rank", 10**9)))


def load_llm_data(path: str):
    path = Path(path)
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        return pickle.load(stream)


def get_func_obj(scene_id: str, desc_id: str, llm_data, fallback: str):
    if not isinstance(llm_data, dict):
        return str(fallback)
    scene = llm_data.get(str(scene_id))
    if not isinstance(scene, dict):
        return str(fallback)
    record = scene.get(str(desc_id))
    if not isinstance(record, dict):
        return str(fallback)
    sources = []
    affordance_obj = record.get("affordance_obj")
    if isinstance(affordance_obj, dict):
        sources.append(affordance_obj)
    sources.append(record)
    tags = []
    for source in sources:
        for key in ("affordances", "affordance_tags", "affordance_labels", "affordance", "actions", "action_labels"):
            value = source.get(key)
            value = [value] if isinstance(value, str) else value
            if isinstance(value, list):
                tags = [str(x).strip() for x in value if isinstance(x, str) and str(x).strip()]
            if tags:
                break
        if tags:
            break
    if not tags:
        return str(fallback)
    if len(tags) == 1:
        return tags[0]
    if len(tags) == 2:
        return f"{tags[0]} and {tags[1]}"
    return ", ".join(tags[:-1]) + f", and {tags[-1]}"


def select_uniform_indices(count: int, wanted: int):
    count, wanted = int(count), int(wanted)
    if count <= 0 or wanted <= 0:
        return []
    if count <= wanted:
        return list(range(count))
    indices = np.unique(np.round(np.linspace(0, count - 1, wanted)).astype(int)).tolist()
    indices.extend(i for i in range(count) if len(indices) < wanted and i not in indices)
    return indices[:wanted]


def get_nearest_key(keys, timestamp: str):
    try:
        target = float(timestamp)
    except Exception:
        return None
    candidates = []
    for key in keys:
        try:
            candidates.append((abs(float(key) - target), key))
        except Exception:
            pass
    return min(candidates)[1] if candidates else None


def scale_intrinsics(matrix: np.ndarray, sx: float, sy: float):
    matrix = np.asarray(matrix, dtype=np.float32).copy()
    matrix[0, 0] *= float(sx); matrix[0, 2] *= float(sx)
    matrix[1, 1] *= float(sy); matrix[1, 2] *= float(sy)
    return matrix


def _apply_transform(points: np.ndarray, transform: np.ndarray):
    homogeneous = np.concatenate([points, np.ones((len(points), 1), np.float32)], axis=1)
    transformed = homogeneous @ np.asarray(transform, np.float32).T
    denominator = transformed[:, 3:4]
    denominator[denominator == 0] = 1
    return (transformed[:, :3] / denominator).astype(np.float32)


def _project(points: np.ndarray, cam_to_world: np.ndarray, intrinsics: np.ndarray):
    world_to_cam = np.linalg.pinv(cam_to_world)
    homogeneous = np.concatenate([points, np.ones((len(points), 1), np.float32)], axis=1)
    camera = (world_to_cam @ homogeneous.T).T[:, :3]
    uvw = (intrinsics @ camera.T).T
    return uvw[:, :2] / uvw[:, 2:3], camera


def _visible_count(points, pose, intrinsics, width, height):
    uv, camera = _project(points, pose, intrinsics)
    return int(np.count_nonzero(
        (camera[:, 2] > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
        & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    ))


def pick_scan_xyz_by_mode(parser, visit_id, video_id, raw_points, mode, pose, intrinsics, width, height):
    if str(mode) == "raw":
        return raw_points
    transformed = _apply_transform(raw_points, parser.get_transform(str(visit_id), str(video_id)))
    if str(mode) == "transformed":
        return transformed
    count = min(20000, len(raw_points))
    rng = np.random.default_rng(stable_seed(str(visit_id), str(video_id), "origin_auto"))
    indices = rng.choice(len(raw_points), size=count, replace=False)
    raw_visible = _visible_count(raw_points[indices], pose, intrinsics, width, height)
    transformed_visible = _visible_count(transformed[indices], pose, intrinsics, width, height)
    return transformed if transformed_visible >= raw_visible else raw_points


def build_pix2pt_zbuffer(points, pose, intrinsics, width, height, max_points, seed):
    points = np.asarray(points, np.float32)
    original_indices = np.arange(len(points), dtype=np.int32)
    if int(max_points) > 0 and len(points) > int(max_points):
        selection = np.random.default_rng(int(seed) % (2**32)).choice(
            len(points), size=int(max_points), replace=False
        )
        points, original_indices = points[selection], original_indices[selection]
    uv, camera = _project(points, np.asarray(pose, np.float32), np.asarray(intrinsics, np.float32))
    depth = camera[:, 2]
    x = np.floor(uv[:, 0] + 0.5).astype(np.int32)
    y = np.floor(uv[:, 1] + 0.5).astype(np.int32)
    valid = (depth > 1e-6) & (x >= 0) & (x < int(width)) & (y >= 0) & (y < int(height))
    result = np.full((int(height), int(width)), -1, np.int32)
    if not np.any(valid):
        return result
    x, y, depth, original_indices = x[valid], y[valid], depth[valid], original_indices[valid]
    linear = y.astype(np.int64) * int(width) + x.astype(np.int64)
    order = np.lexsort((depth, linear))
    sorted_linear = linear[order]
    keep = np.concatenate(([True], sorted_linear[1:] != sorted_linear[:-1]))
    chosen = order[keep]
    result[y[chosen], x[chosen]] = original_indices[chosen]
    return result

