import argparse
import json
import re
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import imageio
import numpy as np
from PIL import Image
from tqdm import tqdm
import time

_ROOT = Path(__file__).resolve().parents[2]
_OV3D_CODE_ROOT = Path(".")
for _path in (_ROOT, _OV3D_CODE_ROOT):
    if str(_path) not in sys.path:
        sys.path.append(str(_path))

from spatialafford.data.scenefun3d.dataset import SceneFunTrackDataset


DEFAULT_SCENE_SAM3_OBJ_DIR = Path(
    # "."
    "."
    # "."
)
DEFAULT_TRACK_DATA_SOURCE_DIR = Path(
    "."
    # "."
)
DEFAULT_SCENE_JSON_ROOT = Path(".")
# DEFAULT_SCENE_JSON_ROOT = Path(".")
# Output directory produced by `new_ppl_code/extract_desc_obj_relations.py`
DEFAULT_DESC_OBJ_REL_DIR = Path(
    "."
    # "."
)
DEFAULT_OUT_DIR = Path(
    "."
    # "."
)

_IMG_SIZE_CACHE = {}
_DEPTH_CACHE = {}
_LLM_CHECKER_CACHE = {}


def _safe(s: str, n: int = 80) -> str:
    s = str(s or "")
    out = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    t = "".join(out)
    while "__" in t:
        t = t.replace("__", "_")
    return t.strip("_")[: int(n)]


def _num_sort_key(x: str):
    s = str(x)
    try:
        return (0, int(s))
    except Exception:
        return (1, s)


def list_scene_ids(scene_sam3_obj_dir: Path):
    d = Path(scene_sam3_obj_dir)
    if not d.exists():
        return []
    return sorted([p.name for p in d.iterdir() if p.is_dir()], key=_num_sort_key)


def _scene_json_for_id(scene_id: str, scene_json_root: Path):
    root = Path(scene_json_root)
    cand = [root / f"{scene_id}.json", root / str(scene_id) / "data.json"]
    for p in cand:
        if p.is_file():
            return p
    return None


def _load_scene(scene_id: str, scene_json_root: Path) -> dict:
    p = _scene_json_for_id(str(scene_id), Path(scene_json_root))
    if p is None:
        raise FileNotFoundError(f"scene json not found for {scene_id} under {scene_json_root}")
    return json.loads(p.read_text())


def _try_get_desc_text(scene_js: dict, desc_id: str) -> str:
    did = str(desc_id)
    meta = scene_js.get("meta_info")
    if not isinstance(meta, dict):
        meta = {}

    for key in ("descriptions", "anns", "annotations"):
        for descs in (scene_js.get(key), meta.get(key)):
            if not isinstance(descs, list):
                continue
            for d in descs:
                if not isinstance(d, dict):
                    continue
                if str(d.get("desc_id", "")) != did and str(d.get("annot_id", "")) != did:
                    continue
                for k in ("desc", "description", "text", "caption", "sentence", "utterance"):
                    v = d.get(k)
                    if isinstance(v, str) and v.strip():
                        return v.strip()
    return ""


def _copy_if_needed(src: Path, dst: Path, overwrite: bool) -> bool:
    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        return False
    if dst.exists() and (not overwrite):
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dst))
    return True


def _load_json(path: Path, default):
    p = Path(path)
    if not p.is_file():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def _img_size(p: str):
    p = str(p)
    if p in _IMG_SIZE_CACHE:
        return _IMG_SIZE_CACHE[p]
    with Image.open(p) as im:
        _IMG_SIZE_CACHE[p] = im.size
    return _IMG_SIZE_CACHE[p]


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, tuple):
        return list(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, str):
        return [x]
    if hasattr(x, "__iter__") and not isinstance(x, (bytes, dict)):
        return list(x)
    return []


def _parse_json_loose(text):
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def _parse_index_range(text: str):
    s = str(text or "").strip()
    if not s:
        return []
    ranges = []
    parts = [p for p in re.split(r"[\s,]+", s) if p.strip()]
    for part in parts:
        m = re.match(r"^(-?\d+)\s*-\s*(-?\d+)$", part)
        if m:
            a = int(m.group(1))
            b = int(m.group(2))
            lo, hi = (a, b) if a <= b else (b, a)
            ranges.append((lo, hi))
            continue
        try:
            v = int(part)
        except Exception:
            continue
        ranges.append((v, v))
    return ranges


def _index_in_ranges(index: int, ranges):
    if not ranges:
        return True
    for lo, hi in ranges:
        if int(lo) <= int(index) <= int(hi):
            return True
    return False


def _get_frame_info(frames: dict, frame_id, video_id=None):
    if not isinstance(frames, dict):
        return None
    if video_id is not None:
        video_frames = frames.get(video_id)
        if video_frames is None:
            video_frames = frames.get(str(video_id))
        if isinstance(video_frames, dict):
            fi = video_frames.get(frame_id)
            if fi is None and frame_id is not None:
                fi = video_frames.get(str(frame_id))
            if isinstance(fi, dict):
                return fi
    fi = frames.get(frame_id)
    if fi is None and frame_id is not None:
        fi = frames.get(str(frame_id))
    return fi if isinstance(fi, dict) else None


def _track_points_from_raw_track(track_instance: dict):
    if not isinstance(track_instance, dict):
        return np.zeros((0, 3), dtype=np.float32)
    pcd_info = track_instance.get("pcd_info") or {}
    pts = pcd_info.get("points") if isinstance(pcd_info, dict) else None
    if pts is None:
        pts = track_instance.get("points")
    if pts is None:
        return np.zeros((0, 3), dtype=np.float32)
    pts = np.asarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(pts[:, :3], dtype=np.float32)


def _project_world_points(world_pts: np.ndarray, cam_to_world: np.ndarray, K: np.ndarray):
    pts = np.asarray(world_pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    pts = pts[:, :3]
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float32)], axis=1)
    world_to_cam = np.linalg.pinv(np.asarray(cam_to_world, dtype=np.float64))
    cam = (world_to_cam @ pts_h.T).T[:, :3]
    z = cam[:, 2]
    uvw = (np.asarray(K, dtype=np.float64) @ cam.T).T
    uv = uvw[:, :2] / np.clip(uvw[:, 2:3], 1e-9, None)
    return uv.astype(np.float32), z.astype(np.float32)


def _depth_path_from_frame_info(frame_info: dict | None):
    if not isinstance(frame_info, dict):
        return ""
    for key in ("depth_path", "depth_image_path"):
        p = str(frame_info.get(key, "") or "").strip()
        if p:
            return p
    img_path = str(frame_info.get("image_path", "") or "").strip()
    if not img_path:
        return ""
    p = Path(img_path)
    parent = p.parent.name
    if parent == "lowres_wide":
        return str(p.parent.parent / "lowres_depth" / p.name)
    if parent == "hires_wide":
        return str(p.parent.parent / "hires_depth" / p.name)
    return ""


def _compute_projected_visible_ratio(track_points: np.ndarray, frame_info: dict | None, max_points: int = 80000):
    pts = np.asarray(track_points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return 0.0
    if pts.shape[0] > int(max_points):
        stride = max(1, int(np.ceil(float(pts.shape[0]) / float(max_points))))
        pts = pts[::stride]
    if pts.shape[0] == 0:
        return 0.0
    if not isinstance(frame_info, dict):
        return 0.0
    pose = np.asarray(frame_info.get("pose"), dtype=np.float64)
    K = np.asarray(frame_info.get("intrinsics") or frame_info.get("intrinsic"), dtype=np.float64)
    img_path = str(frame_info.get("image_path", "") or "").strip()
    if pose.shape != (4, 4) or K.shape != (3, 3) or not img_path:
        return 0.0
    uv, z = _project_world_points(pts, pose, K)
    if uv.shape[0] == 0:
        return 0.0
    w, h = _img_size(img_path)
    x = np.round(uv[:, 0]).astype(np.int64)
    y = np.round(uv[:, 1]).astype(np.int64)
    inside = (z > 1e-6) & (x >= 0) & (x < int(w)) & (y >= 0) & (y < int(h))
    if not bool(np.any(inside)):
        return 0.0
    depth = _load_depth_meters(frame_info)
    if depth is None:
        depth = _load_depth_meters({"depth_path": _depth_path_from_frame_info(frame_info)})
    if isinstance(depth, np.ndarray) and depth.ndim == 2:
        h_d, w_d = depth.shape
        inside = inside & (x >= 0) & (x < int(w_d)) & (y >= 0) & (y < int(h_d))
        idx = np.where(inside)[0]
        if idx.size == 0:
            return 0.0
        depth_cur = depth[y[idx], x[idx]]
        valid_depth = depth_cur > 0
        if not bool(np.any(valid_depth)):
            return float(idx.size) / float(int(pts.shape[0]))
        z_cur = z[idx]
        visible = np.ones((idx.size,), dtype=bool)
        visible[valid_depth] = np.abs(depth_cur[valid_depth] - z_cur[valid_depth]) <= (
            0.2 * depth_cur[valid_depth] + 0.1
        )
        return float(np.count_nonzero(visible)) / float(int(pts.shape[0]))
    return float(np.count_nonzero(inside)) / float(int(pts.shape[0]))


def _build_all_tracks(dd: dict):
    out = []
    track_instances_dict = dd.get("track_instances_dict") or {}
    if not isinstance(track_instances_dict, dict):
        return out

    for track_id, track_instance in track_instances_dict.items():
        track_instance = track_instance or {}
        matched_objs = track_instance.get("matched_objs", []) or []
        if not matched_objs:
            continue

        instances = []
        name_counter = Counter()
        max_main_obj_conf = 0.0
        for obj in matched_objs:
            if not isinstance(obj, dict):
                continue
            frame_id = obj.get("frame_id")
            bbox = obj.get("bbox")
            if frame_id is None or bbox is None:
                continue
            prompt_name = str(obj.get("prompt_name", "") or "").strip().lower()
            if prompt_name:
                name_counter[prompt_name] += 1
            cur_mask_score = float(obj.get("mask_score", 0.0) or 0.0)
            max_main_obj_conf = max(max_main_obj_conf, cur_mask_score)
            instances.append(
                {
                    "frame_id": frame_id,
                    "video_id": obj.get("video_id"),
                    "bbox": [float(x) for x in np.asarray(bbox, np.float32).reshape(-1)[:4]],
                    "mask_score": cur_mask_score,
                    "prompt_name": prompt_name,
                }
            )

        if not instances:
            continue

        world_center = None
        pcd_info = track_instance.get("pcd_info") or {}
        pts = pcd_info.get("points") if isinstance(pcd_info, dict) else None
        track_points = _track_points_from_raw_track(track_instance)
        if pts is not None:
            pts = np.asarray(pts, dtype=np.float32)
            if pts.ndim == 2 and pts.shape[0] > 0 and pts.shape[1] >= 3:
                world_center = np.mean(pts[:, :3], axis=0).astype(np.float32).tolist()

        out.append(
            {
                "merged_id": track_id,
                "mask_indices": _as_list(track_instance.get("mask_indices", None)),
                "instances_in_track": instances,
                "name_counter": dict(name_counter),
                "name_union": sorted(name_counter.keys()),
                "track_len": len(instances),
                "max_main_obj_conf": float(max_main_obj_conf),
                "world_center": world_center,
                "track_points": track_points,
            }
        )
    return out


def _load_scene_desc_obj_rel(desc_obj_rel_dir: Path, scene_id: str):
    p = Path(desc_obj_rel_dir) / f"{scene_id}.json"
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}

    out = {}
    if isinstance(data, list):
        for rec in data:
            if not isinstance(rec, dict):
                continue
            did = rec.get("desc_id")
            if did is None:
                continue
            out[str(did)] = rec
    return out


def _ordered_lower_list(v):
    out = []
    seen = set()
    for x in _as_list(v):
        s = str(x).strip().lower()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _build_frame_instance_index(tracks: list):
    out = {}
    for ti, track in enumerate(tracks):
        merged_id = str(track.get("merged_id"))
        track_names = sorted(track.get("name_union") or [])
        for inst in track.get("instances_in_track", []) or []:
            frame_id = str(inst.get("frame_id", "") or "")
            video_id = str(inst.get("video_id", "") or "")
            bbox = inst.get("bbox")
            if not frame_id or not video_id or bbox is None:
                continue
            key = (video_id, frame_id)
            out.setdefault(key, []).append(
                {
                    "track_idx": int(ti),
                    "merged_id": merged_id,
                    "frame_id": frame_id,
                    "video_id": video_id,
                    "bbox": [float(v) for v in bbox[:4]],
                    "prompt_name": str(inst.get("prompt_name", "") or "").strip().lower(),
                    "mask_score": float(inst.get("mask_score", 0.0) or 0.0),
                    "track_names": track_names,
                    "world_center": track.get("world_center"),
                }
            )
    return out


def _camera_center_from_frame_info(frame_info: dict):
    if frame_info is None:
        return None
    pose = np.asarray(frame_info.get("pose"), dtype=np.float64)
    if pose.shape != (4, 4):
        return None
    return pose[:3, 3].astype(np.float64)


def _camera_view_dir_from_frame_info(frame_info: dict):
    if frame_info is None:
        return None
    pose = np.asarray(frame_info.get("pose"), dtype=np.float64)
    if pose.shape != (4, 4):
        return None
    R = pose[:3, :3]
    v = R @ np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not (n > 1e-12):
        return None
    return (v / n).astype(np.float64)


def _load_depth_meters(frame_info: dict | None):
    if frame_info is None:
        return None
    depth_path = str(frame_info.get("depth_path", "") or "")
    if not depth_path:
        return None
    if depth_path in _DEPTH_CACHE:
        return _DEPTH_CACHE[depth_path]
    try:
        depth = imageio.v2.imread(depth_path)
    except Exception:
        return None
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        return None
    if np.nanmax(depth) > 100.0:
        depth = depth / 1000.0
    _DEPTH_CACHE[depth_path] = depth
    return depth


def _clip_bbox_to_hw(bbox, width: int, height: int):
    if bbox is None or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = [float(v) for v in np.asarray(bbox, np.float32).reshape(-1)[:4]]
    x1 = int(np.floor(max(0.0, min(float(width - 1), x1))))
    y1 = int(np.floor(max(0.0, min(float(height - 1), y1))))
    x2 = int(np.ceil(max(0.0, min(float(width), x2))))
    y2 = int(np.ceil(max(0.0, min(float(height), y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _bbox_axis_overlap_ratio(a, b, axis: int):
    a = np.asarray(a, np.float32).reshape(-1)[:4]
    b = np.asarray(b, np.float32).reshape(-1)[:4]
    if a.size < 4 or b.size < 4:
        return 0.0
    i1 = 1 if axis == 1 else 0
    i2 = 3 if axis == 1 else 2
    lo = max(float(a[i1]), float(b[i1]))
    hi = min(float(a[i2]), float(b[i2]))
    inter = max(0.0, hi - lo)
    span = max(1e-6, min(float(a[i2] - a[i1]), float(b[i2] - b[i1])))
    return float(inter / span)


def _bbox_intersection_area(a, b):
    a = np.asarray(a, np.float32).reshape(-1)[:4]
    b = np.asarray(b, np.float32).reshape(-1)[:4]
    if a.size < 4 or b.size < 4:
        return 0.0
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _bbox_center_inside(inner_bbox, outer_bbox):
    inner = np.asarray(inner_bbox, np.float32).reshape(-1)[:4]
    outer = np.asarray(outer_bbox, np.float32).reshape(-1)[:4]
    if inner.size < 4 or outer.size < 4:
        return False
    cx = 0.5 * (float(inner[0]) + float(inner[2]))
    cy = 0.5 * (float(inner[1]) + float(inner[3]))
    return (
        float(outer[0]) <= cx <= float(outer[2])
        and float(outer[1]) <= cy <= float(outer[3])
    )


def _bbox_inside_relation_score(inner_bbox, outer_bbox):
    inner = np.asarray(inner_bbox, np.float32).reshape(-1)[:4]
    outer = np.asarray(outer_bbox, np.float32).reshape(-1)[:4]
    if inner.size < 4 or outer.size < 4:
        return 0.0
    inner_area = max(1e-6, float(inner[2] - inner[0]) * float(inner[3] - inner[1]))
    inter = _bbox_intersection_area(inner, outer)
    inside_ratio = float(inter / inner_area)
    return 1.0 if (_bbox_center_inside(inner, outer) or inside_ratio >= 0.6) else 0.0


def _bbox_depth_median(bbox, frame_info: dict | None):
    depth = _load_depth_meters(frame_info)
    if depth is None:
        return None
    h, w = depth.shape[:2]
    clipped = _clip_bbox_to_hw(bbox, w, h)
    if clipped is None:
        return None
    x1, y1, x2, y2 = clipped
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    mx = max(1, int(round(bw * 0.25)))
    my = max(1, int(round(bh * 0.25)))
    cx1 = min(max(x1 + mx, x1), x2 - 1)
    cy1 = min(max(y1 + my, y1), y2 - 1)
    cx2 = max(cx1 + 1, min(x2, x2 - mx))
    cy2 = max(cy1 + 1, min(y2, y2 - my))
    crop = depth[cy1:cy2, cx1:cx2]
    vals = crop[np.isfinite(crop) & (crop > 1e-4)]
    if vals.size < 9:
        crop = depth[y1:y2, x1:x2]
        vals = crop[np.isfinite(crop) & (crop > 1e-4)]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def _same_view_relation_score(main_bbox, other_bbox, frame_info: dict | None, relation: str):
    relation = str(relation or "").strip().lower()
    a = np.asarray(main_bbox, np.float32).reshape(-1)[:4]
    b = np.asarray(other_bbox, np.float32).reshape(-1)[:4]
    if a.size < 4 or b.size < 4:
        return 0.0

    ca = _bbox_center(a)
    cb = _bbox_center(b)
    wa, ha = _bbox_wh(a)
    wb, hb = _bbox_wh(b)
    scale_x = max(wa, wb, 1.0)
    scale_y = max(ha, hb, 1.0)
    dx = float(ca[0] - cb[0])
    dy = float(ca[1] - cb[1])
    x_overlap = _bbox_axis_overlap_ratio(a, b, axis=0)
    y_overlap = _bbox_axis_overlap_ratio(a, b, axis=1)

    if relation == "left_of":
        return 1.0 if dx < -0.15 * scale_x and y_overlap >= 0.15 else 0.0
    if relation == "right_of":
        return 1.0 if dx > 0.15 * scale_x and y_overlap >= 0.15 else 0.0
    if relation == "above":
        return 1.0 if dy < -0.15 * scale_y and x_overlap >= 0.15 else 0.0
    if relation in ("below", "under"):
        return 1.0 if dy > 0.15 * scale_y and x_overlap >= 0.15 else 0.0
    if relation in ("on_top_of", "on"):
        if dy < -0.12 * scale_y and x_overlap >= 0.3:
            return 1.0
        return _bbox_inside_relation_score(a, b)
    if relation in ("in", "inside", "inside_of", "contained_in", "within", "interior_of"):
        return _bbox_inside_relation_score(a, b)
    if relation in ("near", "next_to"):
        return _near_nextto_same_frame_score(a, b, relation)
    if relation in ("in_front_of", "behind"):
        da = _bbox_depth_median(a, frame_info)
        db = _bbox_depth_median(b, frame_info)
        if da is None or db is None:
            return 0.0
        tol = 0.12 * max(da, db, 1.0)
        if relation == "in_front_of":
            return 1.0 if da < (db - tol) else 0.0
        return 1.0 if da > (db + tol) else 0.0
    return 0.0


def _between_same_view_score(main_bbox, box1_bbox, box2_bbox, frame_info: dict | None):
    a = np.asarray(main_bbox, np.float32).reshape(-1)[:4]
    b1 = np.asarray(box1_bbox, np.float32).reshape(-1)[:4]
    b2 = np.asarray(box2_bbox, np.float32).reshape(-1)[:4]
    if a.size < 4 or b1.size < 4 or b2.size < 4:
        return 0.0
    main_xy = _bbox_center(a).astype(np.float64)
    c1_xy = _bbox_center(b1).astype(np.float64)
    c2_xy = _bbox_center(b2).astype(np.float64)
    seg = c2_xy - c1_xy
    seg_len2 = float(np.dot(seg, seg))
    if seg_len2 <= 1e-9:
        return 0.0
    t = float(np.dot(main_xy - c1_xy, seg) / seg_len2)
    if not (0.2 <= t <= 0.8):
        return 0.0
    proj = c1_xy + t * seg
    dist = float(np.linalg.norm(main_xy - proj))
    scale = max(max(_bbox_wh(a)), max(_bbox_wh(b1)), max(_bbox_wh(b2)), 1.0)
    if dist > 0.35 * scale:
        return 0.0
    d0 = _bbox_depth_median(a, frame_info)
    d1 = _bbox_depth_median(b1, frame_info)
    d2 = _bbox_depth_median(b2, frame_info)
    if d0 is None or d1 is None or d2 is None:
        return 1.0
    ref = 0.5 * (d1 + d2)
    tol = 0.15 * max(d0, d1, d2, 1.0)
    return 1.0 if abs(d0 - ref) <= tol else 0.0


def _same_view_relative_sides(main_bbox, other_bbox):
    a = np.asarray(main_bbox, np.float32).reshape(-1)[:4]
    b = np.asarray(other_bbox, np.float32).reshape(-1)[:4]
    if a.size < 4 or b.size < 4:
        return set()
    ca = _bbox_center(a)
    cb = _bbox_center(b)
    wa, ha = _bbox_wh(a)
    wb, hb = _bbox_wh(b)
    scale_x = max(wa, wb, 1.0)
    scale_y = max(ha, hb, 1.0)
    x_overlap = _bbox_axis_overlap_ratio(a, b, axis=0)
    y_overlap = _bbox_axis_overlap_ratio(a, b, axis=1)
    out = set()
    if float(cb[0] - ca[0]) < -0.15 * scale_x and y_overlap >= 0.15:
        out.add("left")
    if float(cb[0] - ca[0]) > 0.15 * scale_x and y_overlap >= 0.15:
        out.add("right")
    if float(cb[1] - ca[1]) < -0.15 * scale_y and x_overlap >= 0.15:
        out.add("above")
    if float(cb[1] - ca[1]) > 0.15 * scale_y and x_overlap >= 0.15:
        out.add("below")
    return out


def _opposite_sides(sides):
    opp = {"left": "right", "right": "left", "above": "below", "below": "above"}
    return {opp[s] for s in sides if s in opp}


def _find_between_cross_frame_witness(
    *,
    track_instances: list,
    frame_index: dict,
    merged_id: str,
    object_name: str,
    expected_sides: set[str],
    exclude_key: tuple[str, str] | None = None,
):
    if not expected_sides:
        return None
    object_name = str(object_name or "").strip().lower()
    if not object_name:
        return None
    for inst in track_instances or []:
        frame_id = str(inst.get("frame_id", "") or "")
        video_id = str(inst.get("video_id", "") or "")
        bbox = inst.get("bbox")
        if not frame_id or not video_id or bbox is None:
            continue
        key = (video_id, frame_id)
        if exclude_key is not None and key == exclude_key:
            continue
        entries = frame_index.get(key, []) or []
        for e in entries:
            if str(e.get("merged_id")) == str(merged_id):
                continue
            if str(e.get("prompt_name", "") or "").strip().lower() != object_name:
                continue
            sides = _same_view_relative_sides(bbox, e.get("bbox"))
            hit = sorted(expected_sides.intersection(sides))
            if hit:
                return {
                    "frame_id": frame_id,
                    "video_id": video_id,
                    "matched_sides": hit,
                }
    return None


def _between_relation_score_across_track(
    *,
    inst: dict,
    merged_id: str,
    objects: list[str],
    by_name: dict,
    frame_index: dict,
    frame_info: dict | None,
    track_instances: list,
):
    if len(objects) != 2:
        return 0.0, None
    bbox = inst.get("bbox")
    frame_id = str(inst.get("frame_id", "") or "")
    video_id = str(inst.get("video_id", "") or "")
    if bbox is None or not frame_id or not video_id:
        return 0.0, None

    c1 = by_name.get(objects[0], [])
    c2 = by_name.get(objects[1], [])
    if c1 and c2:
        best = 0.0
        for e1 in c1:
            for e2 in c2:
                s = _between_same_view_score(bbox, e1.get("bbox"), e2.get("bbox"), frame_info)
                if s > best:
                    best = s
        if best > 0.0:
            return float(best), {"objects": [objects[0], objects[1]], "evidence_frames": [frame_id]}

    cur_key = (video_id, frame_id)
    for cur_name, other_name in ((objects[0], objects[1]), (objects[1], objects[0])):
        for e in by_name.get(cur_name, []):
            cur_sides = _same_view_relative_sides(bbox, e.get("bbox"))
            witness = _find_between_cross_frame_witness(
                track_instances=track_instances,
                frame_index=frame_index,
                merged_id=merged_id,
                object_name=other_name,
                expected_sides=_opposite_sides(cur_sides),
                exclude_key=cur_key,
            )
            if witness is not None:
                return 1.0, {
                    "objects": [objects[0], objects[1]],
                    "evidence_frames": [frame_id, str(witness["frame_id"])],
                    "evidence_videos": [video_id, str(witness["video_id"])],
                    "anchor_object": cur_name,
                    "anchor_sides": sorted(cur_sides),
                    "witness_object": other_name,
                    "witness_sides": witness["matched_sides"],
                }
    return 0.0, None


def _near_nextto_same_frame_score(main_bbox, other_bbox, relation: str):
    relation = str(relation or "").strip().lower()
    if relation not in ("near", "next_to"):
        return 0.0
    a = np.asarray(main_bbox, np.float32).reshape(-1)[:4]
    b = np.asarray(other_bbox, np.float32).reshape(-1)[:4]
    if a.size < 4 or b.size < 4:
        return 0.0
    ca = _bbox_center(a)
    cb = _bbox_center(b)
    wa, ha = _bbox_wh(a)
    wb, hb = _bbox_wh(b)
    scale = max(wa, ha, wb, hb, 1.0)
    dist = float(np.linalg.norm(ca - cb))
    return 1.0 if dist <= 2.5 * scale else 0.0


def _bbox_center(b):
    x1, y1, x2, y2 = [float(v) for v in b[:4]]
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)


def _bbox_wh(b):
    x1, y1, x2, y2 = [float(v) for v in b[:4]]
    return max(1e-6, x2 - x1), max(1e-6, y2 - y1)


def _bbox_visibility_stats(bbox, img_w: int, img_h: int):
    if bbox is None or img_w <= 0 or img_h <= 0:
        return {
            "main_obj_fully_visible": False,
            "touches_image_edge": True,
            "edge_margin_px": -1.0,
            "edge_margin_norm": -1.0,
        }
    x1, y1, x2, y2 = [float(v) for v in np.asarray(bbox, np.float32).reshape(-1)[:4]]
    min_margin_px = max(2.0, 0.01 * float(min(img_w, img_h)))
    left_margin = float(x1)
    top_margin = float(y1)
    right_margin = float(img_w - x2)
    bottom_margin = float(img_h - y2)
    min_margin = min(left_margin, top_margin, right_margin, bottom_margin)
    edge_margin_norm = float(min_margin / max(1.0, float(min(img_w, img_h))))
    main_obj_fully_visible = bool(min_margin > min_margin_px)
    return {
        "main_obj_fully_visible": bool(main_obj_fully_visible),
        "touches_image_edge": bool(not main_obj_fully_visible),
        "edge_margin_px": float(min_margin),
        "edge_margin_norm": float(edge_margin_norm),
    }


def _relation_view_sort_key(rec: dict):
    return (
        -float(rec.get("relation_score", 0.0) or 0.0),
        -float(rec.get("locator_score", 0.0) or 0.0),
        -float(rec.get("bbox_area", 0.0) or 0.0),
        float(rec.get("center_dist_norm", 1.0) or 1.0),
        -float(rec.get("edge_margin_norm", 0.0) or 0.0),
        -float(rec.get("mask_score", 0.0) or 0.0),
        str(rec.get("video_id", "") or ""),
        str(rec.get("frame_id", "") or ""),
    )


def _merge_view_sort_key(rec: dict):
    return (
        -float(rec.get("projected_visible_ratio", 0.0) or 0.0),
        -int(bool(rec.get("main_obj_fully_visible", False))),
        -float(rec.get("bbox_area", 0.0) or 0.0),
        float(rec.get("center_dist_norm", 1.0) or 1.0),
        -float(rec.get("edge_margin_norm", 0.0) or 0.0),
        -float(rec.get("mask_score", 0.0) or 0.0),
        str(rec.get("video_id", "") or ""),
        str(rec.get("frame_id", "") or ""),
    )


def _dedup_view_records(records: list, max_count: int = 3):
    out = []
    seen = set()
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        key = (str(rec.get("video_id", "")), str(rec.get("frame_id", "")))
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
        if int(max_count) > 0 and len(out) >= int(max_count):
            break
    return out


def _get_llm_checker(args):
    key = (
        str(args.qwen_model),
        int(args.qwen_port),
        int(args.qwen_max_tokens),
        str(args.qwen_thinking_type),
        int(args.qwen_timeout),
    )
    if key in _LLM_CHECKER_CACHE:
        return _LLM_CHECKER_CACHE[key]
    from spatialafford.models.legacy_interfaces import QwenVLM

    vlm = QwenVLM(
        model=str(args.qwen_model),
        port=int(args.qwen_port),
        max_tokens=int(args.qwen_max_tokens),
        thinking_type=str(args.qwen_thinking_type),
        timeout=int(args.qwen_timeout),
    )
    _LLM_CHECKER_CACHE[key] = vlm
    return vlm


def _normalize_llm_match_value(v):
    if isinstance(v, bool):
        return v
    s = str(v or "").strip().lower()
    if s in {"true", "yes", "y", "match", "matched", "positive"}:
        return True
    if s in {"false", "no", "n", "not_match", "negative"}:
        return False
    return None


def _parse_llm_track_verify_response(resp_text: str):
    obj = _parse_json_loose(resp_text)
    if not isinstance(obj, dict):
        return None
    match = None
    for key in ("match", "matched", "is_match", "possible", "answer"):
        if key in obj:
            match = _normalize_llm_match_value(obj.get(key))
            if match is not None:
                break
    confidence = 0.0
    for key in ("confidence", "score", "match_score", "probability", "prob"):
        if key in obj:
            try:
                confidence = float(obj.get(key, 0.0) or 0.0)
            except Exception:
                confidence = 0.0
            break
    if not np.isfinite(confidence):
        confidence = 0.0
    confidence = float(max(0.0, min(1.0, confidence)))
    reason = ""
    for key in ("reason", "explanation", "analysis", "why"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            reason = val.strip()
            break
    return {
        "match": match,
        "confidence": confidence,
        "reason": reason,
        "parsed_json": obj,
    }


def _compact_llm_track_verify(info: dict | None):
    if not isinstance(info, dict):
        return {
            "status": "unknown",
            "match": None,
            "confidence": 0.0,
            "reason": "",
        }
    conf = info.get("confidence", 0.0)
    try:
        conf = float(conf or 0.0)
    except Exception:
        conf = 0.0
    if not np.isfinite(conf):
        conf = 0.0
    return {
        "status": str(info.get("status", "") or ""),
        "match": info.get("match"),
        "confidence": float(max(0.0, min(1.0, conf))),
        "reason": str(info.get("reason", "") or ""),
        "prompt": str(info.get("prompt", "") or ""),
    }


def _extract_error_reason(exc: Exception) -> str:
    parts = []
    msg = str(exc).strip()
    if msg:
        parts.append(msg)
    body = getattr(exc, "body", None)
    if body:
        try:
            if isinstance(body, (dict, list)):
                body_text = json.dumps(body, ensure_ascii=False)
            else:
                body_text = str(body).strip()
        except Exception:
            body_text = str(body).strip()
        if body_text and body_text not in parts:
            parts.append(body_text)
    resp = getattr(exc, "response", None)
    if resp is not None:
        for attr in ("text", "reason_phrase"):
            try:
                val = getattr(resp, attr, None)
                if callable(val):
                    val = val()
            except Exception:
                val = None
            val = str(val or "").strip()
            if val and val not in parts:
                parts.append(val)
        try:
            status_code = getattr(resp, "status_code", None)
            if status_code is not None:
                parts.append(f"status_code={int(status_code)}")
        except Exception:
            pass
    if not parts:
        parts.append(exc.__class__.__name__)
    return " | ".join(parts)


def _build_output_row(cur_detail: dict, *, rank: int, saved_image: str, include_saved_image: bool = True):
    out = {
        "rank": int(rank),
        "track_idx": int(cur_detail.get("track_idx", -1)),
        "merged_id": str(cur_detail.get("merged_id", "") or ""),
        "video_id": str(cur_detail.get("video_id", "") or ""),
        "frame_id": str(cur_detail.get("frame_id", "") or ""),
        "source_image_path": str(
            cur_detail.get("source_image_path", "")
            or cur_detail.get("center_image_path", "")
            or cur_detail.get("image_path", "")
            or ""
        ),
        "score": float(cur_detail.get("score", 0.0) or 0.0),
        "matched_object": str(cur_detail.get("matched_object", "") or ""),
        "matched_ratio": float(cur_detail.get("matched_ratio", 0.0) or 0.0),
        "locator_relation_satisfied": bool(cur_detail.get("locator_relation_satisfied", True)),
        "llm_track_verify": _compact_llm_track_verify(cur_detail.get("llm_track_verify")),
    }
    if include_saved_image:
        out["saved_image"] = str(saved_image or "")
    return out


def _collect_track_verify_views(merge_view: dict, relation_views: list):
    views = []
    key_to_rec = {}
    if isinstance(merge_view, dict):
        key = (str(merge_view.get("video_id", "")), str(merge_view.get("frame_id", "")))
        if all(key):
            key_to_rec[key] = {"rec": merge_view, "labels": ["max_merge_visibility"]}
    for i, rec in enumerate(relation_views or [], start=1):
        if not isinstance(rec, dict):
            continue
        key = (str(rec.get("video_id", "")), str(rec.get("frame_id", "")))
        if not all(key):
            continue
        if key not in key_to_rec:
            key_to_rec[key] = {"rec": rec, "labels": [f"relation_view_{i}"]}
        else:
            key_to_rec[key]["labels"].append(f"relation_view_{i}")
    for item in key_to_rec.values():
        rec = item["rec"]
        image_path = str(rec.get("image_path", "") or "")
        if not image_path or not Path(image_path).is_file():
            continue
        views.append(
            {
                "image_path": image_path,
                "label": " + ".join(item["labels"]),
                "video_id": str(rec.get("video_id", "") or ""),
                "frame_id": str(rec.get("frame_id", "") or ""),
            }
        )
    return views[:4]


def _build_track_verify_prompt(desc_text: str, frame_info: dict):
    merge_view = frame_info.get("merge_view") if isinstance(frame_info, dict) else None
    relation_views = frame_info.get("relation_views_for_llm") if isinstance(frame_info, dict) else None
    used_views = _collect_track_verify_views(
        merge_view if isinstance(merge_view, dict) else {},
        relation_views if isinstance(relation_views, list) else [],
    )
    num_images = int(len(used_views))
    schema = '{"match": true/false, "confidence": 0.0-1.0, "reason": "<short reason>"}'
    return (
        f"There are {num_images} images showing different views of the same core object. "
        f"Description: {str(desc_text or '').strip()}\n"
        "The description is action/affordance-oriented. Judge whether this object is the object that matches the action target described in the description, while also satisfying the environment and positional constraints mentioned in the description.\n"
        "Return JSON only, no markdown.\n"
        f"Output schema: {schema}\n"
    )


def _verify_track_with_llm(*, desc_dir: Path, candidate_rank: int, desc_text: str, frame_info: dict, args):
    del desc_dir, candidate_rank
    merge_view = frame_info.get("merge_view") if isinstance(frame_info, dict) else None
    relation_views = frame_info.get("relation_views_for_llm") if isinstance(frame_info, dict) else None
    used_views = _collect_track_verify_views(
        merge_view if isinstance(merge_view, dict) else {},
        relation_views if isinstance(relation_views, list) else [],
    )
    if not used_views:
        return {
            "enabled": True,
            "status": "skipped",
            "match": None,
            "confidence": 0.0,
            "reason": "no valid input images",
            "input_images": [],
            "used_views": [],
        }
    prompt = _build_track_verify_prompt(desc_text=desc_text, frame_info=frame_info)
    resp_text = ""
    parsed = None
    try:
        vlm = _get_llm_checker(args)
        input_images = [np.asarray(Image.open(str(v["image_path"])).convert("RGB")) for v in used_views]
        for _ in range(max(1, int(args.qwen_tries))):
            resp_text = str(
                vlm.get_result(prompt, images=input_images, disable_thinking=bool(args.qwen_disable_thinking)) or ""
            )
            parsed = _parse_llm_track_verify_response(resp_text)
            if parsed is not None:
                break
        if parsed is None:
            return _compact_llm_track_verify(
                {
                    "enabled": True,
                    "status": "parse_failed",
                    "match": None,
                    "confidence": 0.0,
                    "reason": "",
                    "prompt": prompt,
                }
            )
        return _compact_llm_track_verify(
            {
                "enabled": True,
                "status": "success",
                "match": parsed["match"],
                "confidence": float(parsed["confidence"]),
                "reason": str(parsed["reason"] or ""),
                "prompt": prompt,
            }
        )
    except Exception as e:
        reason = _extract_error_reason(e)
        print(f"[llm_track_verify_error] {reason}")
        return _compact_llm_track_verify(
            {
                "enabled": True,
                "status": "error",
                "match": None,
                "confidence": 0.0,
                "reason": reason,
                "prompt": prompt,
            }
        )


def _llm_track_verify_priority(info: dict | None):
    if not isinstance(info, dict):
        return 1
    if str(info.get("status", "") or "").strip().lower() != "success":
        return 1
    match = info.get("match")
    if match is True:
        return 2
    if match is False:
        return 0
    return 1


def _has_valid_llm_track_verify(rec: dict):
    if not isinstance(rec, dict):
        return False
    info = rec.get("llm_track_verify")
    if not isinstance(info, dict):
        return False
    status = str(info.get("status", "") or "").strip().lower()
    if not bool(rec.get("locator_relation_satisfied", True)):
        return status in {"skipped", "disabled"}
    return status in {"success", "parse_failed", "error"}


def _existing_desc_result_is_complete(desc_dir: Path, require_llm_verify: bool = False):
    picked_path = Path(desc_dir) / "picked.json"
    if not picked_path.is_file():
        return False, {}
    picked_data = _load_json(picked_path, {})
    picked_rows = picked_data.get("picked") if isinstance(picked_data, dict) else None
    if not isinstance(picked_rows, list) or len(picked_rows) == 0:
        return False, {}
    valid_rows = [it for it in picked_rows if isinstance(it, dict)]
    if not valid_rows:
        return False, {}
    if bool(require_llm_verify):
        if not all(_has_valid_llm_track_verify(it) for it in valid_rows):
            return False, {}
    for it in valid_rows:
        img_path = str(it.get("saved_image", "") or it.get("image_path", "") or "").strip()
        if not img_path or (not Path(img_path).is_file()):
            return False, {}
    details = _load_json(Path(desc_dir) / "details.json", [])
    return True, {"picked": valid_rows, "details": details if isinstance(details, list) else []}


def _build_row_from_existing_desc(scene_id: str, row: dict, cached_data: dict):
    picked_rows = cached_data.get("picked") if isinstance(cached_data, dict) else []
    if not isinstance(picked_rows, list):
        picked_rows = []
    details = cached_data.get("details") if isinstance(cached_data, dict) else []
    if not isinstance(details, list):
        details = []
    compact_picked_rows = []
    saved = []
    for i, it in enumerate(picked_rows, start=1):
        if not isinstance(it, dict):
            continue
        p = str(it.get("saved_image", "") or it.get("image_path", "") or "").strip()
        if p:
            compact_row = _build_output_row(it, rank=int(it.get("rank", i) or i), saved_image=p)
            compact_picked_rows.append(compact_row)
            saved.append(
                {
                    "rank": int(compact_row.get("rank", len(saved) + 1) or (len(saved) + 1)),
                    "track_idx": int(compact_row.get("track_idx", -1)),
                    "merged_id": str(compact_row.get("merged_id", "") or ""),
                    "video_id": str(compact_row.get("video_id", "") or ""),
                    "frame_id": str(compact_row.get("frame_id", "") or ""),
                    "saved_image": p,
                }
            )
    best = None
    if compact_picked_rows:
        best = dict(compact_picked_rows[0])
        best["rgb_path"] = str(best.get("saved_image", "") or best.get("image_path", "") or "")
    return {
        "visit_id": str(scene_id),
        "desc_id": str(row.get("desc_id", "") or ""),
        "annot_ids": [],
        "text": str(row.get("text", "") or ""),
        "best": best,
        "picked": compact_picked_rows,
        "saved": saved,
        "details": [dict(x) for x in compact_picked_rows],
        "num_candidates": int(len(compact_picked_rows)),
        "reused": True,
    }


def _score_locator_relations_for_instance(
    *,
    inst: dict,
    merged_id: str,
    desc_rel: dict,
    main_names: set[str],
    locator_names: set[str],
    frame_index: dict,
    frame_info: dict | None,
    track_instances: list,
):
    frame_id = str(inst.get("frame_id", "") or "")
    video_id = str(inst.get("video_id", "") or "")
    bbox = inst.get("bbox")
    if not frame_id or not video_id or bbox is None:
        return {
            "locator_hits": [],
            "locator_score": 0.0,
            "relation_score": 0.0,
            "matched_relations": [],
            "camera_center": None,
            "camera_view_dir": None,
        }

    entries = frame_index.get((video_id, frame_id), []) or []
    by_name = {}
    for e in entries:
        if str(e.get("merged_id")) == str(merged_id):
            continue
        name = str(e.get("prompt_name", "") or "").strip().lower()
        if not name:
            continue
        by_name.setdefault(name, []).append(e)

    locator_hits = sorted([name for name in locator_names if name in by_name])
    locator_score = float(len(locator_hits))
    camera_center = _camera_center_from_frame_info(frame_info)
    camera_view_dir = _camera_view_dir_from_frame_info(frame_info)

    relation_score = 0.0
    matched_relations = []
    relations = desc_rel.get("relations", []) if isinstance(desc_rel, dict) else []
    if isinstance(relations, list):
        for rel in relations:
            if not isinstance(rel, dict):
                continue
            subject = str(rel.get("subject", "") or "").strip().lower()
            relation = str(rel.get("relation", "") or "").strip().lower()
            objects = _ordered_lower_list(rel.get("objects", []))
            cur = 0.0

            if subject in main_names:
                if relation == "between" and len(objects) == 2:
                    cur, between_info = _between_relation_score_across_track(
                        inst=inst,
                        merged_id=merged_id,
                        objects=objects,
                        by_name=by_name,
                        frame_index=frame_index,
                        frame_info=frame_info,
                        track_instances=track_instances,
                    )
                    if between_info is not None and cur > 0.0:
                        matched_relations.append(
                            {
                                "subject": subject,
                                "relation": relation,
                                "objects": between_info["objects"],
                                "score": float(cur),
                                "evidence_frames": between_info.get("evidence_frames", []),
                                "evidence_videos": between_info.get("evidence_videos", []),
                                "anchor_object": between_info.get("anchor_object"),
                                "anchor_sides": between_info.get("anchor_sides", []),
                                "witness_object": between_info.get("witness_object"),
                                "witness_sides": between_info.get("witness_sides", []),
                            }
                        )
                elif len(objects) == 1 and objects[0] in by_name:
                    best = 0.0
                    for e in by_name[objects[0]]:
                        best = max(best, _same_view_relation_score(bbox, e["bbox"], frame_info, relation))
                    cur = best
                    if cur > 0.0:
                        matched_relations.append(
                            {"subject": subject, "relation": relation, "objects": [objects[0]], "score": float(cur)}
                        )

            elif subject in locator_names and len(objects) == 1 and objects[0] in main_names and subject in by_name:
                best = 0.0
                for e in by_name[subject]:
                    best = max(best, _same_view_relation_score(e["bbox"], bbox, frame_info, relation))
                cur = best
                if cur > 0.0:
                    matched_relations.append(
                        {"subject": subject, "relation": relation, "objects": [objects[0]], "score": float(cur)}
                    )

            relation_score += float(cur)

    return {
        "locator_hits": locator_hits,
        "locator_score": float(locator_score),
        "relation_score": float(relation_score),
        "matched_relations": matched_relations,
        "camera_center": None if camera_center is None else np.asarray(camera_center, dtype=np.float64).reshape(-1).tolist(),
        "camera_view_dir": None if camera_view_dir is None else np.asarray(camera_view_dir, dtype=np.float64).reshape(-1).tolist(),
    }


def find_topk_track_frames(
    *,
    tracks: list,
    frames: dict,
    desc_rel: dict,
    topk: int,
    max_tracks: int,
    min_matched_ratio: float = 0.2,
    min_main_obj_conf: float = 0.5,
    use_locator_relations: bool = False,
    keep_unsatisfied_locator_tracks: bool = False,
    frame_index: dict | None = None,
    llm_relation_view_topk: int = 3,
):
    target_objects = _desc_target_objects(desc_rel)
    if not target_objects:
        return {"rows": [], "num_candidates": 0}
    locator_names = set(_ordered_lower_list(desc_rel.get("locator_object", [])))
    main_names = {name for _, name in target_objects}
    relations = desc_rel.get("relations", []) if isinstance(desc_rel, dict) else []
    has_relation_constraints = isinstance(relations, list) and len(relations) > 0
    has_locator_constraints = bool(locator_names)

    matched = []
    for ti, track in enumerate(tracks):
        cnt = track.get("name_counter") or {}
        if not isinstance(cnt, dict) or not cnt:
            continue
        track_len = int(track.get("track_len", 0) or 0)
        if track_len <= 0:
            continue
        track_max_main_obj_conf = float(track.get("max_main_obj_conf", 0.0) or 0.0)
        if track_max_main_obj_conf < float(min_main_obj_conf):
            continue
        best_match = None
        for obj_rank, (obj_source, obj_name) in enumerate(target_objects):
            matched_count = float(cnt.get(obj_name, 0.0) or 0.0)
            matched_ratio = float(matched_count / float(track_len))
            if matched_ratio < float(min_matched_ratio):
                continue
            source_priority = 1
            cand = (
                -int(source_priority),
                -float(matched_ratio),
                -int(track_len),
                int(obj_rank),
                int(ti),
            )
            rec = {
                "track_idx": int(ti),
                "matched_object": str(obj_name),
                "matched_from": str(obj_source),
                "matched_count": float(matched_count),
                "matched_ratio": float(matched_ratio),
                "source_priority": int(source_priority),
            }
            if best_match is None or cand < best_match[0]:
                best_match = (cand, rec)
        if best_match is not None:
            matched.append(best_match[1])

    matched.sort(
        key=lambda x: (
            -int(tracks[int(x["track_idx"])].get("track_len", 0) or 0),
            str(tracks[int(x["track_idx"])].get("merged_id")),
        )
    )
    candidates = []
    seen_track = set()
    for item in matched:
        ti = int(item["track_idx"])
        track = tracks[ti]
        merged_id = str(track.get("merged_id"))
        if merged_id in seen_track:
            continue

        relation_best = None
        relation_best_edge_fallback = None
        best_visible_any = None
        best_any = None
        best_merge_view = None
        relation_view_candidates = []
        relation_view_edge_candidates = []
        qualified_view_count = 0
        insts = track.get("instances_in_track", []) or []
        track_points = np.asarray(track.get("track_points", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
        if bool(use_locator_relations):
            for inst in insts:
                fid = inst.get("frame_id")
                fi = _get_frame_info(frames, fid, inst.get("video_id"))
                ip = fi.get("image_path") if isinstance(fi, dict) else None
                bb = inst.get("bbox")
                if not ip or bb is None:
                    continue
                img_w, img_h = _img_size(str(ip))
                x1, y1, x2, y2 = [float(v) for v in bb[:4]]
                cx = (x1 + x2) * 0.5
                cy = (y1 + y2) * 0.5
                dx = cx - (float(img_w) * 0.5)
                dy = cy - (float(img_h) * 0.5)
                center_dist = float(np.sqrt(dx * dx + dy * dy))
                center_dist_norm = float(center_dist / max(1e-6, np.sqrt((float(img_w) * 0.5) ** 2 + (float(img_h) * 0.5) ** 2)))
                area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                vis_stats = _bbox_visibility_stats(bb, int(img_w), int(img_h))
                projected_visible_ratio = _compute_projected_visible_ratio(track_points, fi)
                rel_info = _score_locator_relations_for_instance(
                    inst=inst,
                    merged_id=merged_id,
                    desc_rel=desc_rel,
                    main_names=main_names,
                    locator_names=locator_names,
                    frame_index=frame_index or {},
                    frame_info=fi if isinstance(fi, dict) else None,
                    track_instances=insts,
                )
                visibility_ok = bool(vis_stats["main_obj_fully_visible"])
                sort_key = (
                    -float(area),
                    float(center_dist_norm),
                    -float(vis_stats["edge_margin_norm"]),
                    -float(rel_info["relation_score"]),
                    -float(rel_info["locator_score"]),
                    -float(inst.get("mask_score", 0.0) or 0.0),
                    str(inst.get("frame_id", "")),
                )
                rec = {
                    "frame_id": str(inst.get("frame_id", "")),
                    "video_id": str(inst.get("video_id", "") or ""),
                    "image_path": str(ip),
                    "bbox": [float(v) for v in bb[:4]],
                    "center_dist": float(center_dist),
                    "center_dist_norm": float(center_dist_norm),
                    "bbox_area": float(area),
                    "mask_score": float(inst.get("mask_score", 0.0) or 0.0),
                    "main_obj_fully_visible": bool(vis_stats["main_obj_fully_visible"]),
                    "touches_image_edge": bool(vis_stats["touches_image_edge"]),
                    "edge_margin_px": float(vis_stats["edge_margin_px"]),
                    "edge_margin_norm": float(vis_stats["edge_margin_norm"]),
                    "projected_visible_ratio": float(projected_visible_ratio),
                    "locator_hits": rel_info["locator_hits"],
                    "locator_score": float(rel_info["locator_score"]),
                    "relation_score": float(rel_info["relation_score"]),
                    "matched_relations": rel_info["matched_relations"],
                    "camera_center": rel_info.get("camera_center"),
                    "camera_view_dir": rel_info.get("camera_view_dir"),
                    "main_world_center": track.get("world_center"),
                }
                merge_sort_key = _merge_view_sort_key(rec)
                if best_merge_view is None or merge_sort_key < best_merge_view[0]:
                    best_merge_view = (merge_sort_key, rec)
                if best_any is None or sort_key < best_any[0]:
                    best_any = (sort_key, rec)
                if visibility_ok and (best_visible_any is None or sort_key < best_visible_any[0]):
                    best_visible_any = (sort_key, rec)
                relation_ok = True
                if has_relation_constraints:
                    relation_ok = float(rel_info["relation_score"]) > 0.0
                elif has_locator_constraints:
                    relation_ok = float(rel_info["locator_score"]) > 0.0
                if not relation_ok:
                    continue
                relation_view_edge_candidates.append(rec)
                if relation_best_edge_fallback is None or sort_key < relation_best_edge_fallback[0]:
                    relation_best_edge_fallback = (sort_key, rec)
                if not visibility_ok:
                    continue
                qualified_view_count += 1
                relation_view_candidates.append(rec)
                if relation_best is None or sort_key < relation_best[0]:
                    relation_best = (sort_key, rec)

        if bool(use_locator_relations):
            relation_satisfied = bool(relation_best is not None or relation_best_edge_fallback is not None)
            if relation_best is not None:
                picked_inst = relation_best[1]
            elif relation_best_edge_fallback is not None:
                picked_inst = relation_best_edge_fallback[1]
            elif bool(keep_unsatisfied_locator_tracks) and best_visible_any is not None:
                picked_inst = best_visible_any[1]
            elif bool(keep_unsatisfied_locator_tracks) and best_any is not None:
                picked_inst = best_any[1]
            else:
                continue
        else:
            picked_inst = _pick_center_instance(track=track, frames=frames)
            relation_satisfied = True
            best_merge_view = None
            relation_view_candidates = []
            relation_view_edge_candidates = []
            if picked_inst is not None:
                relation_view_candidates = [picked_inst]
                best_merge_view = (_merge_view_sort_key(picked_inst), picked_inst)
        if picked_inst is None:
            continue
        merge_view = None if best_merge_view is None else best_merge_view[1]
        if merge_view is None:
            merge_view = picked_inst
        relation_views_for_llm = _dedup_view_records(
            sorted(relation_view_candidates, key=_relation_view_sort_key)
            + sorted(relation_view_edge_candidates, key=_relation_view_sort_key),
            max_count=int(llm_relation_view_topk),
        )
        if not relation_views_for_llm:
            relation_views_for_llm = [picked_inst]
        seen_track.add(merged_id)
        if not bool(use_locator_relations):
            qualified_view_count = int(track.get("track_len", 0) or 0)
        candidates.append(
            {
                "item": item,
                "track": track,
                "picked_inst": picked_inst,
                "merge_view": merge_view,
                "relation_views_for_llm": relation_views_for_llm,
                "qualified_view_count": int(qualified_view_count),
                "locator_relation_satisfied": bool(relation_satisfied),
            }
        )

    num_candidates = int(len(candidates))
    candidates.sort(
        key=lambda rec: (
            -int(rec["locator_relation_satisfied"]),
            -int(rec["qualified_view_count"]),
            -int(rec["track"].get("track_len", 0) or 0),
            str(rec["track"].get("merged_id")),
        )
    )
    if int(max_tracks) > 0:
        candidates = candidates[: int(max_tracks)]
    out = []
    for rec in candidates[: int(topk)]:
        item = rec["item"]
        track = rec["track"]
        picked_inst = rec["picked_inst"]
        locator_hits = picked_inst.get("locator_hits", [])
        locator_score = float(picked_inst.get("locator_score", 0.0))
        relation_score = float(picked_inst.get("relation_score", 0.0))
        matched_relations = picked_inst.get("matched_relations", [])
        camera_center = picked_inst.get("camera_center")
        camera_view_dir = picked_inst.get("camera_view_dir")
        main_world_center = picked_inst.get("main_world_center", track.get("world_center"))
        out.append(
            {
                "track_idx": int(item["track_idx"]),
                "image_path": str(picked_inst["image_path"]),
                "center_image_path": str(picked_inst["image_path"]),
                "frame_id": str(picked_inst["frame_id"]),
                "video_id": str(picked_inst["video_id"]),
                "merged_id": str(track.get("merged_id")),
                "track_names": sorted(track.get("name_union") or []),
                "matched_object": str(item["matched_object"]),
                "matched_from": str(item["matched_from"]),
                "max_main_obj_conf": float(track.get("max_main_obj_conf", 0.0) or 0.0),
                "matched_count": float(item["matched_count"]),
                "matched_ratio": float(item["matched_ratio"]),
                "qualified_view_count": int(rec["qualified_view_count"]),
                "locator_relation_satisfied": bool(rec["locator_relation_satisfied"]),
                "track_len": int(track.get("track_len", 0) or 0),
                "center_dist": float(picked_inst["center_dist"]),
                "center_dist_norm": float(picked_inst["center_dist_norm"]),
                "bbox_area": float(picked_inst["bbox_area"]),
                "mask_score": float(picked_inst["mask_score"]),
                "main_obj_fully_visible": bool(picked_inst.get("main_obj_fully_visible", False)),
                "touches_image_edge": bool(picked_inst.get("touches_image_edge", False)),
                "edge_margin_px": float(picked_inst.get("edge_margin_px", 0.0) or 0.0),
                "edge_margin_norm": float(picked_inst.get("edge_margin_norm", 0.0) or 0.0),
                "bbox": picked_inst["bbox"],
                "locator_hits": locator_hits,
                "locator_score": float(locator_score),
                "relation_score": float(relation_score),
                "matched_relations": matched_relations,
                "camera_center": camera_center,
                "camera_view_dir": camera_view_dir,
                "main_world_center": main_world_center,
                "projected_visible_ratio": float(picked_inst.get("projected_visible_ratio", 0.0) or 0.0),
                "merge_view": rec.get("merge_view"),
                "relation_views_for_llm": rec.get("relation_views_for_llm"),
                "score": float(
                    item["source_priority"] * 1e6
                    + locator_score * 10.0
                    + relation_score * 100.0
                    - picked_inst["center_dist_norm"]
                ),
            }
        )
    return {"rows": out, "num_candidates": num_candidates}


def _desc_target_objects(desc_rel: dict):
    desc_main = _ordered_lower_list(desc_rel.get("main_object"))
    return [("main_object", name) for name in desc_main]


def _pick_center_instance(track: dict, frames: dict):
    inst = track.get("instances_in_track", []) or []
    if not inst:
        return None

    best = None
    best_edge_fallback = None
    best_merge_view = None
    track_points = np.asarray(track.get("track_points", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
    for it in inst:
        fid = it.get("frame_id")
        fi = _get_frame_info(frames, fid, it.get("video_id"))
        ip = fi.get("image_path") if isinstance(fi, dict) else None
        bb = it.get("bbox")
        if not ip or bb is None:
            continue
        img_w, img_h = _img_size(str(ip))
        x1, y1, x2, y2 = [float(v) for v in bb[:4]]
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        dx = cx - (float(img_w) * 0.5)
        dy = cy - (float(img_h) * 0.5)
        center_dist = float(np.sqrt(dx * dx + dy * dy))
        norm_center_dist = float(center_dist / max(1e-6, np.sqrt((float(img_w) * 0.5) ** 2 + (float(img_h) * 0.5) ** 2)))
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        vis_stats = _bbox_visibility_stats(bb, int(img_w), int(img_h))
        projected_visible_ratio = _compute_projected_visible_ratio(track_points, fi)
        cand = (
            -float(area),
            norm_center_dist,
            -float(vis_stats["edge_margin_norm"]),
            -float(it.get("mask_score", 0.0) or 0.0),
            str(fid),
        )
        rec = {
            "frame_id": str(fid),
            "video_id": str(it.get("video_id", "") or ""),
            "image_path": str(ip),
            "bbox": [float(v) for v in bb[:4]],
            "center_dist": float(center_dist),
            "center_dist_norm": float(norm_center_dist),
            "bbox_area": float(area),
            "mask_score": float(it.get("mask_score", 0.0) or 0.0),
            "main_obj_fully_visible": bool(vis_stats["main_obj_fully_visible"]),
            "touches_image_edge": bool(vis_stats["touches_image_edge"]),
            "edge_margin_px": float(vis_stats["edge_margin_px"]),
            "edge_margin_norm": float(vis_stats["edge_margin_norm"]),
            "projected_visible_ratio": float(projected_visible_ratio),
        }
        merge_sort_key = _merge_view_sort_key(rec)
        if best_merge_view is None or merge_sort_key < best_merge_view[0]:
            best_merge_view = (merge_sort_key, rec)
        if best_edge_fallback is None or cand < best_edge_fallback[0]:
            best_edge_fallback = (cand, rec)
        if not bool(vis_stats["main_obj_fully_visible"]):
            continue
        if best is None or cand < best[0]:
            best = (cand, rec)
    return best[1] if best is not None else (None if best_edge_fallback is None else best_edge_fallback[1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_sam3_obj_dir", type=str, default=str(DEFAULT_SCENE_SAM3_OBJ_DIR))
    ap.add_argument("--track_data_source_dir", type=str, default=str(DEFAULT_TRACK_DATA_SOURCE_DIR))
    ap.add_argument("--scene_json_root", type=str, default=str(DEFAULT_SCENE_JSON_ROOT))
    ap.add_argument(
        "--desc_obj_rel_dir",
        type=str,
        default=str(DEFAULT_DESC_OBJ_REL_DIR),
        help="directory of JSON outputs generated by extract_desc_obj_relations.py",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=DEFAULT_OUT_DIR,
    )

    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--max_tracks", type=int, default=0, help="0 means use all matched tracks")
    ap.add_argument("--min_matched_ratio", type=float, default=0.3)
    ap.add_argument(
        "--min_main_obj_conf",
        type=float,
        default=0.5,
        help="minimum max mask_score of the main object over the whole track",
    )
    ap.add_argument("--use_locator_relations", dest="use_locator_relations", action="store_true")
    ap.add_argument("--no_locator_relations", dest="use_locator_relations", action="store_false")
    ap.set_defaults(use_locator_relations=True)
    ap.add_argument(
        "--keep_unsatisfied_locator_tracks",
        action="store_true",
        help="when use_locator_relations is enabled, also keep tracks that do not satisfy locator/relation constraints and rank them after satisfied ones",
    )
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--scene_ids", type=str, default="", help="comma-separated; empty=all")
    ap.add_argument("--scene_range", type=str, default="", help="scene index range, e.g. 0-20,30-39; empty=all")
    ap.add_argument("--desc_id", type=str, default="", help="empty=all descriptions")
    ap.add_argument("--desc_range", type=str, default="", help="desc index range per scene, e.g. 0-15,30-39; empty=all")
    ap.add_argument("--num_workers", type=int, default=1)
    ap.add_argument("--use_llm_track_verify", dest="use_llm_track_verify", action="store_true")
    ap.add_argument("--no_llm_track_verify", dest="use_llm_track_verify", action="store_false")
    ap.set_defaults(use_llm_track_verify=True)
    ap.add_argument("--llm_verify_topk", type=int, default=200, help="only run llm track verification for first N candidates; 0 means all")
    ap.add_argument("--llm_relation_view_topk", type=int, default=3, help="max number of additional views to send to llm verification")
    ap.add_argument("--qwen_model", type=str, default="qwen3-vl-8b-thinking")
    ap.add_argument("--qwen_port", type=int, default=8000)
    ap.add_argument("--qwen_max_tokens", type=int, default=8000)
    ap.add_argument("--qwen_timeout", type=int, default=3600)
    ap.add_argument("--qwen_thinking_type", type=str, default="enabled", choices=["enabled", "disabled"])
    ap.add_argument("--qwen_disable_thinking", dest="qwen_disable_thinking", action="store_true")
    ap.add_argument("--qwen_enable_thinking", dest="qwen_disable_thinking", action="store_false")
    ap.set_defaults(qwen_disable_thinking=False)
    ap.add_argument("--qwen_tries", type=int, default=3)
    ap.add_argument("--sleep_time", type=int, default=0)
    args = ap.parse_args()

    time.sleep(args.sleep_time)

    scene_sam3_obj_dir = Path(args.scene_sam3_obj_dir)
    track_data_source_dir = Path(args.track_data_source_dir)
    scene_json_root = Path(args.scene_json_root)
    desc_obj_rel_dir = Path(args.desc_obj_rel_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    scene_ranges = _parse_index_range(str(args.scene_range))
    desc_ranges = _parse_index_range(str(args.desc_range))

    if str(args.scene_ids).strip():
        scene_ids = [s.strip() for s in str(args.scene_ids).split(",") if s.strip()]
    else:
        scene_ids_all = list_scene_ids(scene_sam3_obj_dir)
        if scene_ranges:
            scene_ids = [sid for i, sid in enumerate(scene_ids_all) if _index_in_ranges(int(i), scene_ranges)]
        else:
            scene_ids = scene_ids_all

    all_rows = []

    for scene_i, scene_id in enumerate(scene_ids):
        print(f"[scene {scene_i + 1}/{len(scene_ids)}] {scene_id}")
        try:
            scene_js = _load_scene(str(scene_id), scene_json_root)
        except Exception as e:
            (out_root / str(scene_id)).mkdir(parents=True, exist_ok=True)
            (out_root / str(scene_id) / "summary.json").write_text(
                json.dumps({"visit_id": str(scene_id), "error": str(e), "rows": []}, ensure_ascii=False)
            )
            continue

        scene_desc_rel = _load_scene_desc_obj_rel(desc_obj_rel_dir, str(scene_id))
        if not scene_desc_rel:
            (out_root / str(scene_id)).mkdir(parents=True, exist_ok=True)
            (out_root / str(scene_id) / "summary.json").write_text(
                json.dumps({"visit_id": str(scene_id), "error": "desc relation json not found", "rows": []}, ensure_ascii=False)
            )
            continue

        pkl = track_data_source_dir / f"{scene_id}.pkl"
        if not pkl.is_file():
            (out_root / str(scene_id)).mkdir(parents=True, exist_ok=True)
            (out_root / str(scene_id) / "summary.json").write_text(
                json.dumps({"visit_id": str(scene_id), "error": "track pkl not found", "rows": []}, ensure_ascii=False)
            )
            continue

        ds = SceneFunTrackDataset(str(pkl), use_depth=False)
        tracks = _build_all_tracks(ds.data_dict if isinstance(ds.data_dict, dict) else {})
        frames = ds.videos_info if isinstance(ds.videos_info, dict) else (ds.frames_info if isinstance(ds.frames_info, dict) else {})
        frame_index = _build_frame_instance_index(tracks) if bool(args.use_locator_relations) else {}
        print(f"[scene {scene_id}] num_tracks={len(tracks)}")
        if not tracks or not frames:
            (out_root / str(scene_id)).mkdir(parents=True, exist_ok=True)
            (out_root / str(scene_id) / "summary.json").write_text(
                json.dumps({"visit_id": str(scene_id), "error": "no valid tracks/frames found", "rows": []}, ensure_ascii=False)
            )
            continue

        desc_ids = sorted(scene_desc_rel.keys(), key=_num_sort_key)
        if str(args.desc_id).strip():
            desc_ids = [d for d in desc_ids if str(d) == str(args.desc_id).strip()]
        if desc_ranges:
            desc_ids = [d for i, d in enumerate(desc_ids) if _index_in_ranges(int(i), desc_ranges)]

        out_scene = out_root / str(scene_id)
        out_scene.mkdir(parents=True, exist_ok=True)

        def process_desc(desc_id):
            desc_text = _try_get_desc_text(scene_js, str(desc_id))
            if not desc_text:
                desc_text = str((scene_desc_rel.get(str(desc_id), {}) or {}).get("description", "") or "")
            desc_dir = out_scene / f"{_safe(str(desc_id), 60)}_{_safe(desc_text, 80)}"
            desc_dir.mkdir(parents=True, exist_ok=True)
            cached_data = None
            if not bool(args.overwrite):
                can_reuse, cached_data = _existing_desc_result_is_complete(
                    desc_dir,
                    require_llm_verify=bool(args.use_llm_track_verify),
                )
                if can_reuse:
                    return _build_row_from_existing_desc(
                        scene_id=str(scene_id),
                        row={"desc_id": str(desc_id), "text": desc_text},
                        cached_data=cached_data,
                    )

            desc_rel = scene_desc_rel.get(str(desc_id), {}) or {}
            try:
                picked = find_topk_track_frames(
                    tracks=tracks,
                    frames=frames,
                    desc_rel=desc_rel,
                    topk=int(args.topk),
                    max_tracks=int(args.max_tracks),
                    min_matched_ratio=float(args.min_matched_ratio),
                    min_main_obj_conf=float(args.min_main_obj_conf),
                    use_locator_relations=bool(args.use_locator_relations),
                    keep_unsatisfied_locator_tracks=bool(args.keep_unsatisfied_locator_tracks),
                    frame_index=frame_index,
                    llm_relation_view_topk=int(args.llm_relation_view_topk),
                )
                picked_frames = picked["rows"]
                num_candidates = int(picked["num_candidates"])
            except Exception as e:
                (desc_dir / "no_candidates.txt").write_text(
                    f"visit_id={scene_id}\n"
                    f"desc_id={desc_id}\n"
                    f"error={e}\n"
                )
                return {
                    "visit_id": str(scene_id),
                    "desc_id": str(desc_id),
                    "annot_ids": [],
                    "text": desc_text,
                    "best": None,
                    "saved": [],
                    "num_candidates": 0,
                    "error": str(e),
                }

            if not picked_frames:
                (desc_dir / "no_candidates.txt").write_text(
                    f"visit_id={scene_id}\n"
                    f"desc_id={desc_id}\n"
                )
                return {
                    "visit_id": str(scene_id),
                    "desc_id": str(desc_id),
                    "annot_ids": [],
                    "text": desc_text,
                    "best": None,
                    "saved": [],
                    "num_candidates": int(num_candidates),
                }

            saved = []
            best = None
            details = []
            candidate_rows = []
            llm_verify_limit = int(args.llm_verify_topk)
            for rank_i, frame_info in enumerate(picked_frames[: int(args.topk)], start=1):
                img_path = frame_info.get("image_path")
                frame_id = frame_info.get("frame_id")
                video_id = str(frame_info.get("video_id", "") or "")
                merged_id = frame_info.get("merged_id")
                track_idx = int(frame_info.get("track_idx", -1))
                score = frame_info.get("score", 0.0)
                center_image_path = str(img_path) if img_path else ""
                cur_detail = {
                    "rank": int(rank_i),
                    "orig_rank": int(rank_i),
                    "track_idx": int(track_idx),
                    "merged_id": str(merged_id),
                    "frame_id": str(frame_id),
                    "video_id": video_id,
                    "image_path": center_image_path,
                    "center_image_path": center_image_path,
                    "saved_image": "",
                    "score": float(score),
                    "matched_object": str(frame_info.get("matched_object", "") or ""),
                    "matched_from": str(frame_info.get("matched_from", "") or ""),
                    "matched_count": float(frame_info.get("matched_count", 0.0)),
                    "matched_ratio": float(frame_info.get("matched_ratio", 0.0)),
                    "qualified_view_count": int(frame_info.get("qualified_view_count", 0) or 0),
                    "locator_relation_satisfied": bool(frame_info.get("locator_relation_satisfied", True)),
                    "track_len": int(frame_info.get("track_len", 0) or 0),
                    "center_dist": float(frame_info.get("center_dist", 0.0)),
                    "center_dist_norm": float(frame_info.get("center_dist_norm", 0.0)),
                    "bbox_area": float(frame_info.get("bbox_area", 0.0)),
                    "mask_score": float(frame_info.get("mask_score", 0.0)),
                    "main_obj_fully_visible": bool(frame_info.get("main_obj_fully_visible", False)),
                    "touches_image_edge": bool(frame_info.get("touches_image_edge", False)),
                    "edge_margin_px": float(frame_info.get("edge_margin_px", 0.0)),
                    "edge_margin_norm": float(frame_info.get("edge_margin_norm", 0.0)),
                    "projected_visible_ratio": float(frame_info.get("projected_visible_ratio", 0.0) or 0.0),
                    "bbox": frame_info.get("bbox", []),
                    "locator_hits": frame_info.get("locator_hits", []),
                    "locator_score": float(frame_info.get("locator_score", 0.0)),
                    "relation_score": float(frame_info.get("relation_score", 0.0)),
                    "matched_relations": frame_info.get("matched_relations", []),
                    "camera_center": frame_info.get("camera_center"),
                    "camera_view_dir": frame_info.get("camera_view_dir"),
                    "main_world_center": frame_info.get("main_world_center"),
                    "track_names": frame_info.get("track_names", []),
                    "merge_view": frame_info.get("merge_view"),
                    "relation_views_for_llm": frame_info.get("relation_views_for_llm", []),
                }
                if bool(args.use_llm_track_verify) and str(desc_text).strip() and bool(cur_detail.get("locator_relation_satisfied", True)):
                    if (llm_verify_limit <= 0) or (rank_i <= llm_verify_limit):
                        cur_detail["llm_track_verify"] = _verify_track_with_llm(
                            desc_dir=desc_dir,
                            candidate_rank=int(rank_i),
                            desc_text=desc_text,
                            frame_info=cur_detail,
                            args=args,
                        )
                    else:
                        cur_detail["llm_track_verify"] = {
                            "status": "skipped",
                            "match": None,
                            "confidence": 0.0,
                            "reason": f"exceeds llm_verify_topk={llm_verify_limit}",
                        }
                else:
                    skip_reason = "" if str(desc_text).strip() else "empty description"
                    if bool(args.use_llm_track_verify) and (not bool(cur_detail.get("locator_relation_satisfied", True))):
                        skip_reason = "locator/relation not satisfied"
                    cur_detail["llm_track_verify"] = {
                        "status": "disabled" if not bool(args.use_llm_track_verify) else "skipped",
                        "match": None,
                        "confidence": 0.0,
                        "reason": skip_reason,
                    }
                candidate_rows.append(cur_detail)

            llm_error_detail = next(
                (
                    cur_detail
                    for cur_detail in candidate_rows
                    if str((cur_detail.get("llm_track_verify") or {}).get("status", "")).strip().lower() == "error"
                ),
                None,
            )
            if llm_error_detail is not None:
                llm_error_info = llm_error_detail.get("llm_track_verify") or {}
                llm_error_reason = str(llm_error_info.get("reason", "") or "").strip() or "unknown llm error"
                print(
                    "[skip_save_due_to_llm_error] "
                    f"scene_id={scene_id} desc_id={desc_id} rank={llm_error_detail.get('rank')} "
                    f"track_idx={llm_error_detail.get('track_idx')} reason={llm_error_reason}"
                )
                return {
                    "visit_id": str(scene_id),
                    "desc_id": str(desc_id),
                    "annot_ids": [],
                    "text": desc_text,
                    "best": None,
                    "saved": [],
                    "num_candidates": int(num_candidates),
                    "error": llm_error_reason,
                }

            candidate_rows.sort(
                key=lambda x: (
                    -_llm_track_verify_priority(x.get("llm_track_verify")),
                    -float((x.get("llm_track_verify") or {}).get("confidence", 0.0) or 0.0),
                    int(x.get("orig_rank", 10**9) or 10**9),
                )
            )

            picked_rows = []
            for rank_i, cur_detail in enumerate(candidate_rows, start=1):
                center_image_path = str(cur_detail.get("image_path", "") or "")
                track_idx = int(cur_detail.get("track_idx", -1))
                merged_id = str(cur_detail.get("merged_id", "") or "")
                frame_id = str(cur_detail.get("frame_id", "") or "")
                video_id = str(cur_detail.get("video_id", "") or "")
                saved_img = ""
                if center_image_path and Path(center_image_path).is_file():
                    src = Path(center_image_path)
                    suf = src.suffix if src.suffix else ".jpg"
                    out_path = desc_dir / (
                        f"rank_{rank_i:02d}_trackidx_{track_idx:04d}_track_{_safe(str(merged_id), 32)}"
                        f"_t_{_safe(str(frame_id), 48)}{suf}"
                    )
                    if _copy_if_needed(src, out_path, overwrite=bool(args.overwrite)):
                        saved_img = str(out_path)
                cur_detail["rank"] = int(rank_i)
                cur_detail["saved_image"] = saved_img
                detail_row = _build_output_row(cur_detail, rank=int(rank_i), saved_image=saved_img)
                details.append(detail_row)
                saved.append(
                    {
                        "rank": int(rank_i),
                        "track_idx": int(track_idx),
                        "merged_id": str(merged_id),
                        "video_id": video_id,
                        "frame_id": str(frame_id),
                        "saved_image": saved_img,
                    }
                )
                picked_rows.append(_build_output_row(cur_detail, rank=int(rank_i), saved_image=saved_img))

                if best is None:
                    best = _build_output_row(cur_detail, rank=int(rank_i), saved_image=saved_img)

            (desc_dir / "picked.json").write_text(
                json.dumps({"picked": picked_rows}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (desc_dir / "details.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
            return {
                "visit_id": str(scene_id),
                "desc_id": str(desc_id),
                "annot_ids": [],
                "text": desc_text,
                "best": best,
                "picked": picked_rows,
                "saved": saved,
                "num_candidates": int(num_candidates),
            }

        rows = []
        worker_count = 1 if bool(args.use_llm_track_verify) else max(1, int(args.num_workers))
        # with ThreadPoolExecutor(max_workers=worker_count) as executor:
        #     futures = {executor.submit(process_desc, desc_id): desc_id for desc_id in desc_ids}
        #     for future in tqdm(as_completed(futures), total=len(desc_ids), desc=f"desc@{scene_id}", leave=False):
        #         row = future.result()
        #         rows.append(row)
        #         all_rows.append(row)
        for desc_id in tqdm(desc_ids, total=len(desc_ids), desc=f"desc@{scene_id}", leave=False):
            row = process_desc(desc_id)
            rows.append(row)
            all_rows.append(row)

        rows.sort(key=lambda x: _num_sort_key(x.get("desc_id", "")))
        (out_scene / "summary.json").write_text(
            json.dumps({"visit_id": str(scene_id), "rows": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (out_root / "summary_all.json").write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
