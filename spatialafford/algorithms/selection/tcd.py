from spatialafford.randomness import base_seed, stable_seed
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

import cvc as base

_CODE = Path(".")

from spatialafford.data.scenefun3d.data_parser import DataParser
from spatialafford.data.scenefun3d.dataset import SceneFunTrackDataset


DEFAULT_SRC_PICK_DIR = Path(
    "."
)
DEFAULT_OUT_DIR = Path(
    "."
)
DEFAULT_DATA_ROOT = Path(".")
DEFAULT_FALLBACK_FILL_DIR = Path(
    "."
)

# DEFAULT_SRC_PICK_DIR = Path(
#     "."
# )
# DEFAULT_OUT_DIR = Path(
#     "."
# )
# DEFAULT_DATA_ROOT = Path(".")
# DEFAULT_FALLBACK_FILL_DIR = Path(
#     "."
# )
_RANKED_IMAGE_RE = re.compile(r"^rank_(\d+)_vid_(.+?)_t_(.+?)(?:_origin)?\.[^.]+$")


def _load_json(path: Path, default):
    p = Path(path)
    if not p.is_file():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _copy_if_needed(src: Path, dst: Path, overwrite: bool):
    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        return False
    if dst.exists() and (not overwrite):
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dst))
    return True


def _safe(s: str, n: int = 80) -> str:
    return base._safe(s, n)


def _num_sort_key(x: str):
    return base._num_sort_key(x)


def _parse_index_range(text: str):
    return base._parse_index_range(text)


def _index_in_ranges(index: int, ranges):
    return base._index_in_ranges(index, ranges)


def _list_scene_ids(src_pick_dir: Path):
    d = Path(src_pick_dir)
    if not d.exists():
        return []
    return sorted([p.name for p in d.iterdir() if p.is_dir()], key=_num_sort_key)


def _load_scene_rows(src_pick_dir: Path, scene_id: str):
    data = _load_json(Path(src_pick_dir) / str(scene_id) / "summary.json", {})
    rows = data.get("rows") if isinstance(data, dict) else None
    return rows if isinstance(rows, list) else []


def _find_desc_dir(scene_dir: Path, desc_id: str):
    scene_dir = Path(scene_dir)
    did = str(desc_id)
    cand = sorted([p for p in scene_dir.iterdir() if p.is_dir() and p.name.startswith(f"{did}_")], key=lambda x: x.name)
    if cand:
        return cand[0]
    p0 = scene_dir / did
    return p0 if p0.is_dir() else None


def _load_desc_text(scene_js: dict, desc_rel: dict, desc_id: str, row: dict):
    text = str((row or {}).get("text", "") or "").strip()
    if text:
        return text
    text = str((desc_rel or {}).get("description", "") or "").strip()
    if text:
        return text
    return str(base._try_get_desc_text(scene_js, desc_id) or "")


def _llm_match_true(rec: dict):
    if not isinstance(rec, dict):
        return False
    if not bool(rec.get("locator_relation_satisfied", False)):
        return False
    info = rec.get("llm_track_verify")
    if not isinstance(info, dict):
        return False
    if str(info.get("status", "") or "").strip().lower() != "success":
        return False
    return info.get("match") is True


def _initial_constraint_satisfied(rec: dict):
    if not isinstance(rec, dict):
        return False
    return bool(rec.get("locator_relation_satisfied", False))


def _build_track_seed_rows(row: dict):
    picked = row.get("picked") if isinstance(row, dict) else None
    if not isinstance(picked, list):
        picked = []
    valid = [it for it in picked if isinstance(it, dict)]
    valid.sort(key=lambda x: int(x.get("rank", 10**9) or 10**9))
    out = []
    seen = set()
    for rec in valid:
        key = (str(rec.get("merged_id", "") or ""), int(rec.get("track_idx", -1)))
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "rank": int(rec.get("rank", len(out) + 1) or (len(out) + 1)),
                "track_idx": int(rec.get("track_idx", -1)),
                "merged_id": str(rec.get("merged_id", "") or ""),
                "video_id": str(rec.get("video_id", "") or ""),
                "frame_id": str(rec.get("frame_id", "") or ""),
                "saved_image": str(rec.get("saved_image", "") or ""),
                "source_image_path": str(rec.get("source_image_path", "") or ""),
                "score": float(rec.get("score", 0.0) or 0.0),
                "matched_object": str(rec.get("matched_object", "") or ""),
                "matched_ratio": float(rec.get("matched_ratio", 0.0) or 0.0),
                "locator_relation_satisfied": bool(rec.get("locator_relation_satisfied", False)),
                "llm_track_verify": rec.get("llm_track_verify") if isinstance(rec.get("llm_track_verify"), dict) else {},
            }
        )
    return out


def _select_track_seeds(seed_rows: list, max_tracks: int):
    llm_rows = [r for r in seed_rows if _llm_match_true(r)]
    init_rows = [r for r in seed_rows if _initial_constraint_satisfied(r)]
    if llm_rows:
        selected = llm_rows
        phase = "llm_positive"
    elif init_rows:
        selected = init_rows
        phase = "initial_constraint_only"
    else:
        selected = seed_rows
        phase = "fallback_final_tracks"
    if int(max_tracks) > 0:
        selected = selected[: int(max_tracks)]
    return selected, phase


def _main_names_from_desc(desc_rel: dict):
    return {name for _, name in base._desc_target_objects(desc_rel)}


def _build_track_frame_candidates(track: dict, frames: dict, desc_rel: dict):
    insts = track.get("instances_in_track", []) or []
    track_points = np.asarray(track.get("track_points", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
    main_names = _main_names_from_desc(desc_rel)

    rows = []
    fallback_rows = []
    seen = set()
    for inst in insts:
        frame_id = str(inst.get("frame_id", "") or "")
        video_id = str(inst.get("video_id", "") or "")
        if not frame_id or not video_id:
            continue
        key = (video_id, frame_id)
        if key in seen:
            continue
        seen.add(key)
        fi = base._get_frame_info(frames, inst.get("frame_id"), inst.get("video_id"))
        img_path = fi.get("image_path") if isinstance(fi, dict) else None
        bbox = inst.get("bbox")
        if not img_path or bbox is None:
            continue
        img_w, img_h = base._img_size(str(img_path))
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        dx = cx - (float(img_w) * 0.5)
        dy = cy - (float(img_h) * 0.5)
        center_dist = float(np.sqrt(dx * dx + dy * dy))
        center_dist_norm = float(
            center_dist / max(1e-6, np.sqrt((float(img_w) * 0.5) ** 2 + (float(img_h) * 0.5) ** 2))
        )
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        vis_stats = base._bbox_visibility_stats(bbox, int(img_w), int(img_h))
        projected_visible_ratio = float(base._compute_projected_visible_ratio(track_points, fi))
        rec = {
            "video_id": video_id,
            "frame_id": frame_id,
            "image_path": str(img_path),
            "source_path": str(img_path),
            "bbox": [float(v) for v in bbox[:4]],
            "prompt_name": str(inst.get("prompt_name", "") or "").strip().lower(),
            "mask_score": float(inst.get("mask_score", 0.0) or 0.0),
            "projected_visible_ratio": float(projected_visible_ratio),
            "bbox_area": float(area),
            "center_dist_norm": float(center_dist_norm),
            "main_obj_fully_visible": bool(vis_stats["main_obj_fully_visible"]),
            "touches_image_edge": bool(vis_stats["touches_image_edge"]),
            "edge_margin_norm": float(vis_stats["edge_margin_norm"]),
        }
        fallback_rows.append(rec)
        if (not main_names) or (str(rec["prompt_name"]) in main_names):
            rows.append(rec)

    use_rows = rows if rows else fallback_rows
    use_rows.sort(key=base._merge_view_sort_key)
    final_rows = []
    for idx, rec in enumerate(use_rows, start=1):
        cur = dict(rec)
        cur["source_rank"] = int(idx)
        final_rows.append(cur)
    return final_rows


def _downsample_points_by_voxel(points: np.ndarray, voxel_size: float):
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
        return np.zeros((0, 3), dtype=np.float32)
    pts = np.asarray(pts[:, :3], dtype=np.float32)
    voxel_size = float(voxel_size)
    if voxel_size <= 0.0:
        return pts
    coords = np.floor(pts / max(voxel_size, 1e-6)).astype(np.int32)
    _, keep_idx = np.unique(coords, axis=0, return_index=True)
    keep_idx = np.sort(keep_idx)
    return np.asarray(pts[keep_idx], dtype=np.float32)


def _project_points_with_orig_idx(points_xyz: np.ndarray, pose: np.ndarray, K: np.ndarray, w: int, h: int, max_points: int, seed: int):
    xyz = np.asarray(points_xyz, np.float32)
    if xyz.ndim != 2 or xyz.shape[0] == 0 or xyz.shape[1] < 3:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )
    xyz = np.asarray(xyz[:, :3], dtype=np.float32)
    n = int(xyz.shape[0])
    orig_idx = np.arange(n, dtype=np.int32)

    if int(max_points) > 0 and n > int(max_points):
        rng = np.random.default_rng(int(seed) % (2**32))
        sel = rng.choice(n, size=int(max_points), replace=False)
        xyz = xyz[sel]
        orig_idx = orig_idx[sel]

    uv, cam_xyz = base._project_world_points(xyz, np.asarray(pose, np.float64), np.asarray(K, np.float64))
    z = cam_xyz.astype(np.float32, copy=False)
    u = np.floor(uv[:, 0] + 0.5).astype(np.int32)
    v = np.floor(uv[:, 1] + 0.5).astype(np.int32)
    valid = (z > 1e-6) & (u >= 0) & (u < int(w)) & (v >= 0) & (v < int(h))
    if not bool(np.any(valid)):
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    return (
        u[valid].astype(np.int32, copy=False),
        v[valid].astype(np.int32, copy=False),
        z[valid].astype(np.float32, copy=False),
        orig_idx[valid].astype(np.int32, copy=False),
    )


def _compute_projected_visible_detail(
    track_points: np.ndarray,
    frame_info: dict | None,
    max_points: int = 80000,
    seed: int | None = None,
    z_band_scale: float = 0.05,
    z_band_bias: float = 0.05,
):
    seed = base_seed() if seed is None else int(seed)
    pts = np.asarray(track_points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return 0.0, np.zeros((0,), dtype=np.int64)
    if not isinstance(frame_info, dict):
        return 0.0, np.zeros((0,), dtype=np.int64)
    pose = np.asarray(frame_info.get("pose"), dtype=np.float64)
    K = np.asarray(frame_info.get("intrinsics") or frame_info.get("intrinsic"), dtype=np.float64)
    img_path = str(frame_info.get("image_path", "") or "").strip()
    if pose.shape != (4, 4) or K.shape != (3, 3) or not img_path:
        return 0.0, np.zeros((0,), dtype=np.int64)
    w, h = base._img_size(img_path)
    u, v, z, orig_idx = _project_points_with_orig_idx(
        points_xyz=pts,
        pose=pose,
        K=K,
        w=int(w),
        h=int(h),
        max_points=int(max_points),
        seed=int(seed),
    )
    if z.size == 0:
        return 0.0, np.zeros((0,), dtype=np.int64)

    z_band_scale = float(max(0.0, z_band_scale))
    z_band_bias = float(max(0.0, z_band_bias))
    lin = v.astype(np.int64) * int(w) + u.astype(np.int64)
    order = np.lexsort((z, lin))
    lin_s = lin[order]
    z_s = z[order]
    idx_s = orig_idx[order]
    visible_orig = []
    start = 0
    total = int(lin_s.shape[0])
    while start < total:
        end = start + 1
        cur_lin = lin_s[start]
        while end < total and lin_s[end] == cur_lin:
            end += 1
        z_min = float(z_s[start])
        z_thr = float(z_min + z_min * z_band_scale + z_band_bias)
        keep = z_s[start:end] <= z_thr
        if bool(np.any(keep)):
            visible_orig.append(idx_s[start:end][keep])
        start = end
    if visible_orig:
        visible_idx = np.unique(np.concatenate(visible_orig, axis=0).astype(np.int64, copy=False))
    else:
        visible_idx = np.zeros((0,), dtype=np.int64)
    if visible_idx.size == 0:
        return 0.0, np.zeros((0,), dtype=np.int64)
    ratio = float(visible_idx.size) / float(int(pts.shape[0]))
    return ratio, visible_idx


def _visible_overlap_ratio(a, b):
    if a is None or b is None:
        return 0.0
    a_idx = np.asarray(a, dtype=np.int64).reshape(-1)
    b_idx = np.asarray(b, dtype=np.int64).reshape(-1)
    if a_idx.size == 0 or b_idx.size == 0:
        return 0.0
    if a_idx.size <= b_idx.size:
        small = {int(x) for x in a_idx.tolist()}
        big = {int(x) for x in b_idx.tolist()}
    else:
        small = {int(x) for x in b_idx.tolist()}
        big = {int(x) for x in a_idx.tolist()}
    inter = sum(1 for x in small if x in big)
    union = int(a_idx.size + b_idx.size - inter)
    return float(inter) / float(max(1, union))


def _desc_candidate_sort_key(rec: dict):
    return (
        base._merge_view_sort_key(rec),
        int(rec.get("source_track_rank", 10**9) or 10**9),
        str(rec.get("merged_id", "") or ""),
        str(rec.get("video_id", "") or ""),
        str(rec.get("frame_id", "") or ""),
    )


def _resolve_selected_tracks(seed_rows: list, tracks: list):
    resolved = []
    for seed in seed_rows or []:
        if not isinstance(seed, dict):
            continue
        track_idx = int(seed.get("track_idx", -1))
        if track_idx < 0 or track_idx >= len(tracks):
            continue
        track = tracks[track_idx]
        if str(track.get("merged_id", "") or "") != str(seed.get("merged_id", "") or ""):
            continue
        resolved.append({"track_idx": int(track_idx), "track": track, "seed": seed})
    return resolved


def _merge_desc_track_points(resolved_tracks: list, merge_voxel_size: float, max_desc_points: int):
    point_list = []
    merged_ids = []
    for item in resolved_tracks or []:
        track = item.get("track") if isinstance(item, dict) else None
        if not isinstance(track, dict):
            continue
        pts = np.asarray(track.get("track_points", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
            continue
        point_list.append(np.asarray(pts[:, :3], dtype=np.float32))
        merged_ids.append(str(track.get("merged_id", "") or ""))
    if not point_list:
        return np.zeros((0, 3), dtype=np.float32), []
    merged_points = np.concatenate(point_list, axis=0)
    merged_points = _downsample_points_by_voxel(merged_points, float(merge_voxel_size))
    if int(max_desc_points) > 0 and merged_points.shape[0] > int(max_desc_points):
        stride = max(1, int(np.ceil(float(merged_points.shape[0]) / float(max_desc_points))))
        merged_points = np.asarray(merged_points[::stride], dtype=np.float32)
    return merged_points, sorted(set(merged_ids), key=_num_sort_key)


def _load_scene_scan_xyz(scene_id: str, data_parser, voxel_size: float, max_points: int):
    if data_parser is None:
        return np.zeros((0, 3), dtype=np.float32)
    try:
        pcd = data_parser.get_laser_scan(str(scene_id))
        pts = np.asarray(pcd.points, dtype=np.float32)
    except Exception:
        return np.zeros((0, 3), dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
        return np.zeros((0, 3), dtype=np.float32)
    pts = np.asarray(pts[:, :3], dtype=np.float32)
    pts = _downsample_points_by_voxel(pts, float(voxel_size))
    if int(max_points) > 0 and pts.shape[0] > int(max_points):
        stride = max(1, int(np.ceil(float(pts.shape[0]) / float(max_points))))
        pts = np.asarray(pts[::stride], dtype=np.float32)
    return pts


def _build_desc_frame_candidates(
    scene_id: str,
    resolved_tracks: list,
    frames: dict,
    desc_rel: dict,
    merged_desc_points: np.ndarray,
    global_scan_points: np.ndarray,
    visible_sample_seed: int,
    global_visible_sample_seed: int,
    visible_z_band_scale: float,
    visible_z_band_bias: float,
):
    merged_desc_points = np.asarray(merged_desc_points, dtype=np.float32)
    if merged_desc_points.ndim != 2 or merged_desc_points.shape[0] == 0:
        return []
    global_scan_points = np.asarray(global_scan_points, dtype=np.float32)
    main_names = _main_names_from_desc(desc_rel)
    best_by_frame = {}
    for item in resolved_tracks or []:
        track = item.get("track") if isinstance(item, dict) else None
        seed = item.get("seed") if isinstance(item, dict) else None
        track_idx = int((item or {}).get("track_idx", -1))
        if not isinstance(track, dict) or not isinstance(seed, dict):
            continue
        for inst in track.get("instances_in_track", []) or []:
            frame_id = str(inst.get("frame_id", "") or "")
            video_id = str(inst.get("video_id", "") or "")
            if not frame_id or not video_id:
                continue
            fi = base._get_frame_info(frames, inst.get("frame_id"), inst.get("video_id"))
            img_path = fi.get("image_path") if isinstance(fi, dict) else None
            bbox = inst.get("bbox")
            if not img_path or bbox is None:
                continue
            prompt_name = str(inst.get("prompt_name", "") or "").strip().lower()
            if main_names and prompt_name not in main_names:
                continue
            img_w, img_h = base._img_size(str(img_path))
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            dx = cx - (float(img_w) * 0.5)
            dy = cy - (float(img_h) * 0.5)
            center_dist = float(np.sqrt(dx * dx + dy * dy))
            center_dist_norm = float(
                center_dist / max(1e-6, np.sqrt((float(img_w) * 0.5) ** 2 + (float(img_h) * 0.5) ** 2))
            )
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            vis_stats = base._bbox_visibility_stats(bbox, int(img_w), int(img_h))
            projected_visible_ratio, visible_idx = _compute_projected_visible_detail(
                merged_desc_points,
                fi,
                seed=int(visible_sample_seed),
                z_band_scale=float(visible_z_band_scale),
                z_band_bias=float(visible_z_band_bias),
            )
            global_visible_ratio, global_visible_idx = _compute_projected_visible_detail(
                global_scan_points,
                fi,
                max_points=int(global_scan_points.shape[0]),
                seed=int(global_visible_sample_seed),
                z_band_scale=float(visible_z_band_scale),
                z_band_bias=float(visible_z_band_bias),
            )
            rec = {
                "track_idx": int(track_idx),
                "merged_id": str(track.get("merged_id", "") or ""),
                "video_id": video_id,
                "frame_id": frame_id,
                "image_path": str(img_path),
                "source_path": str(img_path),
                "bbox": [float(v) for v in bbox[:4]],
                "prompt_name": prompt_name,
                "mask_score": float(inst.get("mask_score", 0.0) or 0.0),
                "projected_visible_ratio": float(projected_visible_ratio),
                "visible_point_count": int(visible_idx.size),
                "visible_point_indices": visible_idx,
                "global_visible_ratio": float(global_visible_ratio),
                "global_visible_point_count": int(global_visible_idx.size),
                "global_visible_point_indices": global_visible_idx,
                "bbox_area": float(area),
                "center_dist_norm": float(center_dist_norm),
                "main_obj_fully_visible": bool(vis_stats["main_obj_fully_visible"]),
                "touches_image_edge": bool(vis_stats["touches_image_edge"]),
                "edge_margin_norm": float(vis_stats["edge_margin_norm"]),
                "source_track_rank": int(seed.get("rank", 10**9) or 10**9),
                "locator_relation_satisfied": bool(seed.get("locator_relation_satisfied", False)),
                "llm_track_verify": seed.get("llm_track_verify") if isinstance(seed.get("llm_track_verify"), dict) else {},
                "src_pick_image_path": str(seed.get("saved_image", "") or ""),
                "selected_phase": "desc_visible_overlap",
            }
            frame_key = (video_id, frame_id)
            old = best_by_frame.get(frame_key)
            if old is None or _desc_candidate_sort_key(rec) < _desc_candidate_sort_key(old):
                best_by_frame[frame_key] = rec
    out = list(best_by_frame.values())
    out.sort(key=_desc_candidate_sort_key)
    final_rows = []
    for idx, rec in enumerate(out, start=1):
        cur = dict(rec)
        cur["source_rank"] = int(idx)
        final_rows.append(cur)
    return final_rows


def _copy_ranked_image(src_img_path: str, dst_dir: Path, rank_i: int, video_id: str, frame_id: str, overwrite: bool):
    src = Path(str(src_img_path))
    if not src.is_file():
        return ""
    suf = src.suffix if src.suffix else ".jpg"
    out_path = dst_dir / f"rank_{rank_i:02d}_vid_{_safe(video_id, 32)}_t_{_safe(frame_id, 48)}{suf}"
    ok = _copy_if_needed(src, out_path, overwrite=bool(overwrite))
    return str(out_path) if ok else ""


def _select_desc_views_by_visible_overlap(candidates: list, num_select: int, max_visible_overlap: float):
    candidates = [it for it in (candidates or []) if isinstance(it, dict)]
    if not candidates or int(num_select) <= 0:
        return []
    max_visible_overlap = float(np.clip(max_visible_overlap, 0.0, 1.0))
    ordered = sorted(
        candidates,
        key=lambda x: (
            int(x.get("source_rank", 10**9) or 10**9),
            str(x.get("video_id", "") or ""),
            str(x.get("frame_id", "") or ""),
        ),
    )
    kept = []
    for cand in ordered:
        if len(kept) >= int(num_select):
            break
        max_overlap = 0.0
        for old in kept:
            cur_overlap = _visible_overlap_ratio(
                cand.get("global_visible_point_indices"),
                old.get("global_visible_point_indices"),
            )
            if cur_overlap > max_overlap:
                max_overlap = float(cur_overlap)
        if kept and max_overlap > max_visible_overlap:
            continue
        row = dict(cand)
        row["select_rank"] = int(len(kept) + 1)
        row["max_visible_overlap_to_selected"] = float(max_overlap)
        kept.append(row)
    return kept


def _save_desc_selected_views(desc_dir: Path, selected: list, overwrite: bool):
    saved_rows = []
    for rank_i, rec in enumerate(selected or [], start=1):
        saved_img = _copy_ranked_image(
            src_img_path=str(rec.get("source_path", "") or rec.get("image_path", "") or ""),
            dst_dir=desc_dir,
            rank_i=int(rank_i),
            video_id=str(rec.get("video_id", "") or ""),
            frame_id=str(rec.get("frame_id", "") or ""),
            overwrite=bool(overwrite),
        )
        if not saved_img:
            continue
        saved_rows.append(
            {
                "rank": int(rank_i),
                "source_rank": int(rec.get("source_rank", rank_i) or rank_i),
                "video_id": str(rec.get("video_id", "") or ""),
                "frame_id": str(rec.get("frame_id", "") or ""),
                "source_image_path": str(rec.get("source_path", "") or rec.get("image_path", "") or ""),
                "saved_image": str(saved_img),
                "projected_visible_ratio": float(rec.get("projected_visible_ratio", 0.0) or 0.0),
                "visible_point_count": int(rec.get("visible_point_count", 0) or 0),
                "global_visible_ratio": float(rec.get("global_visible_ratio", 0.0) or 0.0),
                "global_visible_point_count": int(rec.get("global_visible_point_count", 0) or 0),
                "max_visible_overlap_to_selected": float(rec.get("max_visible_overlap_to_selected", 0.0) or 0.0),
                "bbox_area": float(rec.get("bbox_area", 0.0) or 0.0),
                "center_dist_norm": float(rec.get("center_dist_norm", 0.0) or 0.0),
                "track_idx": int(rec.get("track_idx", -1)),
                "merged_id": str(rec.get("merged_id", "") or ""),
                "source_track_rank": int(rec.get("source_track_rank", 10**9) or 10**9),
                "src_pick_image_path": str(rec.get("src_pick_image_path", "") or ""),
                "locator_relation_satisfied": bool(rec.get("locator_relation_satisfied", False)),
                "llm_track_verify": rec.get("llm_track_verify") if isinstance(rec.get("llm_track_verify"), dict) else {},
            }
        )
    return saved_rows


def _existing_desc_dir_complete(desc_dir: Path, target_k: int):
    data = _load_json(Path(desc_dir) / "selected.json", {})
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        return False, {}
    valid_rows = [it for it in rows if isinstance(it, dict)]
    if not valid_rows:
        return False, {}
    if int(target_k) > 0 and len(valid_rows) < int(target_k):
        return False, {}
    for it in valid_rows:
        p = str(it.get("saved_image", "") or "").strip()
        if not p or (not Path(p).is_file()):
            return False, {}
    return True, {"rows": valid_rows, "meta": data if isinstance(data, dict) else {}}


def _parse_ranked_image_name(name: str):
    m = _RANKED_IMAGE_RE.match(Path(name).name)
    if not m:
        return None
    return {
        "rank": int(m.group(1)),
        "video_id": str(m.group(2)).strip(),
        "frame_id": str(m.group(3)).strip(),
    }


def _target_total_select_count(args):
    base_k = max(0, int(getattr(args, "num_select", 0) or 0))
    extra_k = max(0, int(getattr(args, "extra_fallback_fill_count", 0) or 0))
    return int(base_k + extra_k)


def _row_unique_key(rec: dict):
    if not isinstance(rec, dict):
        return None
    video_id = str(rec.get("video_id", "") or "").strip()
    frame_id = str(rec.get("frame_id", "") or "").strip()
    if video_id or frame_id:
        return ("vf", video_id, frame_id)
    src = str(
        rec.get("source_image_path", "")
        or rec.get("source_path", "")
        or rec.get("image_path", "")
        or rec.get("saved_image", "")
        or ""
    ).strip()
    if src:
        return ("path", src)
    return None


def _load_fallback_desc_rows(fallback_root: Path, scene_id: str, desc_id: str):
    scene_dir = Path(fallback_root) / str(scene_id)
    if not scene_dir.is_dir():
        return []
    desc_dir = _find_desc_dir(scene_dir, str(desc_id))
    if desc_dir is None:
        return []

    rows = []
    picked_data = _load_json(desc_dir / "picked.json", {})
    picked_rows = picked_data.get("picked") if isinstance(picked_data, dict) else None
    if isinstance(picked_rows, list):
        for rec in picked_rows:
            if not isinstance(rec, dict):
                continue
            src = str(
                rec.get("saved_image", "")
                or rec.get("image_path", "")
                or rec.get("source_image_path", "")
                or ""
            ).strip()
            if not src or not Path(src).is_file():
                continue
            rows.append(
                {
                    "rank": int(rec.get("rank", len(rows) + 1) or (len(rows) + 1)),
                    "video_id": str(rec.get("video_id", "") or ""),
                    "frame_id": str(rec.get("frame_id", "") or rec.get("t", "") or ""),
                    "source_image_path": src,
                }
            )

    if not rows:
        for p in sorted([x for x in desc_dir.iterdir() if x.is_file()], key=lambda x: x.name):
            info = _parse_ranked_image_name(p.name)
            if info is None:
                continue
            rows.append(
                {
                    "rank": int(info["rank"]),
                    "video_id": str(info["video_id"]),
                    "frame_id": str(info["frame_id"]),
                    "source_image_path": str(p),
                }
            )

    dedup = {}
    for rec in rows:
        key = (str(rec.get("video_id", "") or ""), str(rec.get("frame_id", "") or ""))
        old = dedup.get(key)
        if old is None or int(rec.get("rank", 10**9) or 10**9) < int(old.get("rank", 10**9) or 10**9):
            dedup[key] = dict(rec)
    out = list(dedup.values())
    out.sort(key=lambda x: (int(x.get("rank", 10**9) or 10**9), str(x.get("video_id", "") or ""), str(x.get("frame_id", "") or "")))
    return out


def _build_original_fill_rows(row: dict, desc_candidates: list | None = None):
    dedup = {}

    def _append(rec: dict, src_path: str, default_rank: int, fill_source: str):
        if not isinstance(rec, dict):
            return
        src = str(src_path or "").strip()
        if not src or not Path(src).is_file():
            return
        out = {
            "rank": int(rec.get("source_rank", rec.get("rank", default_rank)) or default_rank),
            "source_rank": int(rec.get("source_rank", rec.get("rank", default_rank)) or default_rank),
            "video_id": str(rec.get("video_id", "") or ""),
            "frame_id": str(rec.get("frame_id", "") or ""),
            "source_image_path": src,
            "projected_visible_ratio": float(rec.get("projected_visible_ratio", 0.0) or 0.0),
            "visible_point_count": int(rec.get("visible_point_count", 0) or 0),
            "global_visible_ratio": float(rec.get("global_visible_ratio", 0.0) or 0.0),
            "global_visible_point_count": int(rec.get("global_visible_point_count", 0) or 0),
            "bbox_area": float(rec.get("bbox_area", 0.0) or 0.0),
            "center_dist_norm": float(rec.get("center_dist_norm", 0.0) or 0.0),
            "track_idx": int(rec.get("track_idx", -1)),
            "merged_id": str(rec.get("merged_id", "") or ""),
            "source_track_rank": int(rec.get("source_track_rank", rec.get("rank", 10**9)) or 10**9),
            "src_pick_image_path": str(rec.get("src_pick_image_path", rec.get("saved_image", src)) or src),
            "locator_relation_satisfied": bool(rec.get("locator_relation_satisfied", False)),
            "llm_track_verify": rec.get("llm_track_verify") if isinstance(rec.get("llm_track_verify"), dict) else {},
            "fill_source": str(fill_source),
        }
        key = _row_unique_key(out)
        if key is None:
            return
        old = dedup.get(key)
        if old is None or int(out.get("source_rank", 10**9) or 10**9) < int(old.get("source_rank", 10**9) or 10**9):
            dedup[key] = out

    for idx, rec in enumerate(desc_candidates or [], start=1):
        if not isinstance(rec, dict):
            continue
        _append(
            rec=rec,
            src_path=str(rec.get("source_path", "") or rec.get("image_path", "") or rec.get("saved_image", "") or ""),
            default_rank=int(idx),
            fill_source="desc_candidate",
        )

    picked = row.get("picked") if isinstance(row, dict) else None
    if isinstance(picked, list):
        for idx, rec in enumerate(picked, start=1):
            if not isinstance(rec, dict):
                continue
            _append(
                rec=rec,
                src_path=str(
                    rec.get("source_image_path", "")
                    or rec.get("saved_image", "")
                    or rec.get("image_path", "")
                    or ""
                ),
                default_rank=int(rec.get("rank", idx) or idx),
                fill_source="src_pick_row",
            )

    out = list(dedup.values())
    out.sort(
        key=lambda x: (
            int(x.get("source_rank", 10**9) or 10**9),
            str(x.get("video_id", "") or ""),
            str(x.get("frame_id", "") or ""),
            str(x.get("source_image_path", "") or ""),
        )
    )
    return out


def _build_scene_frame_fill_rows(frames: dict):
    rows = []
    if not isinstance(frames, dict):
        return rows
    for video_id, video_frames in frames.items():
        if not isinstance(video_frames, dict):
            continue
        if "image_path" in video_frames:
            img_path = str(video_frames.get("image_path", "") or "").strip()
            if img_path and Path(img_path).is_file():
                rows.append(
                    {
                        "video_id": "",
                        "frame_id": str(video_id),
                        "source_image_path": img_path,
                        "source_rank": 10**9,
                        "fill_source": "scene_all_frames",
                    }
                )
            continue
        for frame_id, fi in video_frames.items():
            if not isinstance(fi, dict):
                continue
            img_path = str(fi.get("image_path", "") or "").strip()
            if not img_path or not Path(img_path).is_file():
                continue
            rows.append(
                {
                    "video_id": str(video_id),
                    "frame_id": str(frame_id),
                    "source_image_path": img_path,
                    "source_rank": 10**9,
                    "fill_source": "scene_all_frames",
                }
            )
    dedup = {}
    for rec in rows:
        key = _row_unique_key(rec)
        if key is None or key in dedup:
            continue
        dedup[key] = dict(rec)
    out = list(dedup.values())
    out.sort(
        key=lambda x: (
            str(x.get("video_id", "") or ""),
            str(x.get("frame_id", "") or ""),
            str(x.get("source_image_path", "") or ""),
        )
    )
    return out


def _list_fallback_desc_ids(fallback_root: Path, scene_id: str):
    scene_dir = Path(fallback_root) / str(scene_id)
    if not scene_dir.is_dir():
        return []
    out = []
    seen = set()
    for p in sorted([x for x in scene_dir.iterdir() if x.is_dir()], key=lambda x: x.name):
        name = p.name
        did = str(name.split("_", 1)[0]).strip()
        if not did or did in seen:
            continue
        seen.add(did)
        out.append(did)
    return out


def _select_desc_views_with_auto_relax(candidates: list, num_select: int, max_visible_overlap: float, relax_step: float):
    ordered = [it for it in (candidates or []) if isinstance(it, dict)]
    if not ordered or int(num_select) <= 0:
        return [], float(max_visible_overlap)
    thr = float(np.clip(max_visible_overlap, 0.0, 1.0))
    step = float(max(1e-6, relax_step))
    best = _select_desc_views_by_visible_overlap(ordered, num_select=int(num_select), max_visible_overlap=thr)
    used_thr = float(thr)
    while len(best) < int(num_select) and used_thr < 1.0 - 1e-9:
        used_thr = float(min(1.0, used_thr + step))
        cur = _select_desc_views_by_visible_overlap(ordered, num_select=int(num_select), max_visible_overlap=used_thr)
        if len(cur) >= len(best):
            best = cur
    return best, float(used_thr)


def _make_fill_saved_row(rec: dict, rank_i: int, saved_img: str, selection_phase: str):
    return {
        "rank": int(rank_i),
        "source_rank": int(rec.get("source_rank", rec.get("rank", 10**9)) or 10**9),
        "video_id": str(rec.get("video_id", "") or ""),
        "frame_id": str(rec.get("frame_id", "") or ""),
        "source_image_path": str(
            rec.get("source_image_path", "")
            or rec.get("source_path", "")
            or rec.get("image_path", "")
            or ""
        ),
        "saved_image": str(saved_img),
        "projected_visible_ratio": float(rec.get("projected_visible_ratio", 0.0) or 0.0),
        "visible_point_count": int(rec.get("visible_point_count", 0) or 0),
        "global_visible_ratio": float(rec.get("global_visible_ratio", 0.0) or 0.0),
        "global_visible_point_count": int(rec.get("global_visible_point_count", 0) or 0),
        "max_visible_overlap_to_selected": float(rec.get("max_visible_overlap_to_selected", 0.0) or 0.0),
        "bbox_area": float(rec.get("bbox_area", 0.0) or 0.0),
        "center_dist_norm": float(rec.get("center_dist_norm", 0.0) or 0.0),
        "track_idx": int(rec.get("track_idx", -1)),
        "merged_id": str(rec.get("merged_id", "") or ""),
        "source_track_rank": int(rec.get("source_track_rank", 10**9) or 10**9),
        "src_pick_image_path": str(
            rec.get("src_pick_image_path", "")
            or rec.get("source_image_path", "")
            or rec.get("source_path", "")
            or rec.get("image_path", "")
            or ""
        ),
        "locator_relation_satisfied": bool(rec.get("locator_relation_satisfied", False)),
        "llm_track_verify": rec.get("llm_track_verify") if isinstance(rec.get("llm_track_verify"), dict) else {},
        "selection_phase": str(selection_phase),
        "fill_source": str(rec.get("fill_source", "") or ""),
    }


def _append_fill_rows(
    desc_dir: Path,
    saved_rows: list,
    candidate_rows: list,
    target_k: int,
    overwrite: bool,
    selection_phase: str,
    shuffle_seed: int | None = None,
):
    rows = [dict(it) for it in (saved_rows or []) if isinstance(it, dict)]
    if int(target_k) <= 0 or len(rows) >= int(target_k):
        return rows, 0
    ordered = [dict(it) for it in (candidate_rows or []) if isinstance(it, dict)]
    if not ordered:
        return rows, 0
    if shuffle_seed is not None and len(ordered) > 1:
        rng = np.random.default_rng(int(shuffle_seed) % (2**32))
        perm = rng.permutation(len(ordered)).tolist()
        ordered = [ordered[i] for i in perm]
    seen = {key for key in (_row_unique_key(it) for it in rows) if key is not None}
    fill_count = 0
    for rec in ordered:
        if len(rows) >= int(target_k):
            break
        key = _row_unique_key(rec)
        if key is None or key in seen:
            continue
        saved_img = _copy_ranked_image(
            src_img_path=str(
                rec.get("source_image_path", "")
                or rec.get("source_path", "")
                or rec.get("image_path", "")
                or rec.get("saved_image", "")
                or ""
            ),
            dst_dir=desc_dir,
            rank_i=int(len(rows) + 1),
            video_id=str(rec.get("video_id", "") or ""),
            frame_id=str(rec.get("frame_id", "") or ""),
            overwrite=bool(overwrite),
        )
        if not saved_img:
            continue
        seen.add(key)
        fill_count += 1
        rows.append(
            _make_fill_saved_row(
                rec=rec,
                rank_i=int(len(rows) + 1),
                saved_img=str(saved_img),
                selection_phase=str(selection_phase),
            )
        )
    return rows, int(fill_count)


def _fill_desc_rows_from_fallback(desc_dir: Path, saved_rows: list, scene_id: str, desc_id: str, args):
    target_k = _target_total_select_count(args)
    rows = [dict(it) for it in (saved_rows or []) if isinstance(it, dict)]
    if target_k <= 0 or len(rows) >= target_k:
        return rows, 0
    fallback_rows = _load_fallback_desc_rows(Path(args.fallback_fill_dir), str(scene_id), str(desc_id))
    if not fallback_rows:
        return rows, 0
    return _append_fill_rows(
        desc_dir=desc_dir,
        saved_rows=rows,
        candidate_rows=fallback_rows,
        target_k=int(target_k),
        overwrite=bool(args.overwrite),
        selection_phase="fallback_fill_from_obj_aff_score",
    )


def _fill_desc_rows_random_from_original(desc_dir: Path, saved_rows: list, source_rows: list, scene_id: str, desc_id: str, args):
    target_k = _target_total_select_count(args)
    rows = [dict(it) for it in (saved_rows or []) if isinstance(it, dict)]
    if target_k <= 0 or len(rows) >= target_k:
        return rows, 0
    shuffle_seed = stable_seed("random_fill_original", str(scene_id), str(desc_id), int(target_k))
    return _append_fill_rows(
        desc_dir=desc_dir,
        saved_rows=rows,
        candidate_rows=source_rows,
        target_k=int(target_k),
        overwrite=bool(args.overwrite),
        selection_phase="random_fill_from_original_source",
        shuffle_seed=int(shuffle_seed),
    )


def _maybe_fill_desc_rows_random_from_original(desc_dir: Path, saved_rows: list, source_rows: list, scene_id: str, desc_id: str, args):
    rows = [dict(it) for it in (saved_rows or []) if isinstance(it, dict)]
    if len(rows) >= _target_total_select_count(args):
        return rows, 0
    return _fill_desc_rows_random_from_original(
        desc_dir=desc_dir,
        saved_rows=rows,
        source_rows=source_rows,
        scene_id=str(scene_id),
        desc_id=str(desc_id),
        args=args,
    )


def _process_desc_row(
    scene_id: str,
    row: dict,
    scene_js: dict,
    tracks: list,
    frames: dict,
    scene_frame_rows: list,
    scan_xyz_raw: np.ndarray,
    out_scene: Path,
    args,
):
    desc_id = str((row or {}).get("desc_id", "") or "")
    desc_rel = (row or {}).get("_desc_rel") or {}
    desc_text = _load_desc_text(scene_js, desc_rel, desc_id, row)
    desc_dir = out_scene / f"{_safe(desc_id, 60)}_{_safe(desc_text, 80)}"
    desc_dir.mkdir(parents=True, exist_ok=True)
    target_total = _target_total_select_count(args)
    original_fill_rows = _build_original_fill_rows(row or {}, desc_candidates=None) + [dict(it) for it in (scene_frame_rows or []) if isinstance(it, dict)]

    seed_rows = _build_track_seed_rows(row or {})
    if not seed_rows:
        saved_rows, fallback_fill_count = _fill_desc_rows_from_fallback(
            desc_dir=desc_dir,
            saved_rows=[],
            scene_id=str(scene_id),
            desc_id=str(desc_id),
            args=args,
        )
        saved_rows, random_fill_count = _maybe_fill_desc_rows_random_from_original(
            desc_dir=desc_dir,
            saved_rows=saved_rows,
            source_rows=original_fill_rows,
            scene_id=str(scene_id),
            desc_id=str(desc_id),
            args=args,
        )
        selected_meta = {
            "visit_id": str(scene_id),
            "desc_id": str(desc_id),
            "text": str(desc_text),
            "selected_phase": "none",
            "selected_track_count": 0,
            "num_input_frames": 0,
            "num_selected_frames": int(len(saved_rows)),
            "target_num_selected_frames": int(target_total),
            "num_merged_desc_points": 0,
            "num_global_scan_points": int(np.asarray(scan_xyz_raw, dtype=np.float32).shape[0]),
            "effective_max_visible_overlap": float(args.max_visible_overlap),
            "fallback_fill_count": int(fallback_fill_count),
            "random_fill_count": int(random_fill_count),
            "merged_track_ids": [],
            "rows": saved_rows,
            "error": "no valid tracks found in source summary",
        }
        _write_json(desc_dir / "selected.json", selected_meta)
        desc_summary = dict(selected_meta)
        desc_summary["reused"] = False
        _write_json(desc_dir / "summary.json", desc_summary)
        return desc_summary

    selected_track_rows, selected_phase = _select_track_seeds(seed_rows, max_tracks=int(args.max_tracks))
    if not bool(args.overwrite):
        can_reuse, cached = _existing_desc_dir_complete(desc_dir, target_k=int(target_total))
        if can_reuse:
            meta = cached.get("meta", {})
            desc_summary = {
                "visit_id": str(scene_id),
                "desc_id": str(desc_id),
                "text": str(desc_text),
                "selected_phase": str(meta.get("selected_phase", selected_phase) or selected_phase),
                "selected_track_count": int(meta.get("selected_track_count", 0) or 0),
                "num_input_frames": int(meta.get("num_input_frames", 0) or 0),
                "num_selected_frames": int(meta.get("num_selected_frames", len(cached.get("rows", []))) or len(cached.get("rows", []))),
                "target_num_selected_frames": int(meta.get("target_num_selected_frames", target_total) or target_total),
                "num_merged_desc_points": int(meta.get("num_merged_desc_points", 0) or 0),
                "fallback_fill_count": int(meta.get("fallback_fill_count", 0) or 0),
                "random_fill_count": int(meta.get("random_fill_count", 0) or 0),
                "merged_track_ids": meta.get("merged_track_ids", []),
                "rows": cached.get("rows", []),
                "reused": True,
            }
            _write_json(desc_dir / "summary.json", desc_summary)
            return desc_summary

    resolved_tracks = _resolve_selected_tracks(selected_track_rows, tracks)
    if not resolved_tracks:
        saved_rows, fallback_fill_count = _fill_desc_rows_from_fallback(
            desc_dir=desc_dir,
            saved_rows=[],
            scene_id=str(scene_id),
            desc_id=str(desc_id),
            args=args,
        )
        saved_rows, random_fill_count = _maybe_fill_desc_rows_random_from_original(
            desc_dir=desc_dir,
            saved_rows=saved_rows,
            source_rows=original_fill_rows,
            scene_id=str(scene_id),
            desc_id=str(desc_id),
            args=args,
        )
        selected_meta = {
            "visit_id": str(scene_id),
            "desc_id": str(desc_id),
            "text": str(desc_text),
            "selected_phase": str(selected_phase),
            "selected_track_count": 0,
            "num_input_frames": 0,
            "num_selected_frames": int(len(saved_rows)),
            "target_num_selected_frames": int(target_total),
            "num_merged_desc_points": 0,
            "num_global_scan_points": int(np.asarray(scan_xyz_raw, dtype=np.float32).shape[0]),
            "effective_max_visible_overlap": float(args.max_visible_overlap),
            "fallback_fill_count": int(fallback_fill_count),
            "random_fill_count": int(random_fill_count),
            "merged_track_ids": [],
            "rows": saved_rows,
            "error": "no valid tracks matched selected track seeds",
        }
        _write_json(desc_dir / "selected.json", selected_meta)
        desc_summary = dict(selected_meta)
        desc_summary["reused"] = False
        _write_json(desc_dir / "summary.json", desc_summary)
        return desc_summary

    merged_desc_points, merged_track_ids = _merge_desc_track_points(
        resolved_tracks,
        merge_voxel_size=float(args.merge_voxel_size),
        max_desc_points=int(args.max_desc_points),
    )
    if merged_desc_points.shape[0] == 0:
        saved_rows, fallback_fill_count = _fill_desc_rows_from_fallback(
            desc_dir=desc_dir,
            saved_rows=[],
            scene_id=str(scene_id),
            desc_id=str(desc_id),
            args=args,
        )
        saved_rows, random_fill_count = _maybe_fill_desc_rows_random_from_original(
            desc_dir=desc_dir,
            saved_rows=saved_rows,
            source_rows=original_fill_rows,
            scene_id=str(scene_id),
            desc_id=str(desc_id),
            args=args,
        )
        selected_meta = {
            "visit_id": str(scene_id),
            "desc_id": str(desc_id),
            "text": str(desc_text),
            "selected_phase": str(selected_phase),
            "selected_track_count": int(len(resolved_tracks)),
            "num_input_frames": 0,
            "num_selected_frames": int(len(saved_rows)),
            "target_num_selected_frames": int(target_total),
            "num_merged_desc_points": 0,
            "num_global_scan_points": int(np.asarray(scan_xyz_raw, dtype=np.float32).shape[0]),
            "effective_max_visible_overlap": float(args.max_visible_overlap),
            "fallback_fill_count": int(fallback_fill_count),
            "random_fill_count": int(random_fill_count),
            "merged_track_ids": list(merged_track_ids),
            "rows": saved_rows,
            "error": "merged desc point cloud is empty",
        }
        _write_json(desc_dir / "selected.json", selected_meta)
        desc_summary = dict(selected_meta)
        desc_summary["reused"] = False
        _write_json(desc_dir / "summary.json", desc_summary)
        return desc_summary

    desc_candidates = _build_desc_frame_candidates(
        scene_id=str(scene_id),
        resolved_tracks=resolved_tracks,
        frames=frames,
        desc_rel=desc_rel,
        merged_desc_points=merged_desc_points,
        global_scan_points=np.asarray(scan_xyz_raw, dtype=np.float32),
        visible_sample_seed=stable_seed("desc_visible_overlap", str(scene_id), str(desc_id)),
        global_visible_sample_seed=stable_seed("scene_global_visible_overlap", str(scene_id)),
        visible_z_band_scale=float(args.visible_z_band_scale),
        visible_z_band_bias=float(args.visible_z_band_bias),
    )
    original_fill_rows = _build_original_fill_rows(row or {}, desc_candidates=desc_candidates) + [dict(it) for it in (scene_frame_rows or []) if isinstance(it, dict)]
    if not desc_candidates:
        saved_rows, fallback_fill_count = _fill_desc_rows_from_fallback(
            desc_dir=desc_dir,
            saved_rows=[],
            scene_id=str(scene_id),
            desc_id=str(desc_id),
            args=args,
        )
        saved_rows, random_fill_count = _maybe_fill_desc_rows_random_from_original(
            desc_dir=desc_dir,
            saved_rows=saved_rows,
            source_rows=original_fill_rows,
            scene_id=str(scene_id),
            desc_id=str(desc_id),
            args=args,
        )
        selected_meta = {
            "visit_id": str(scene_id),
            "desc_id": str(desc_id),
            "text": str(desc_text),
            "selected_phase": str(selected_phase),
            "selected_track_count": int(len(resolved_tracks)),
            "num_input_frames": 0,
            "num_selected_frames": int(len(saved_rows)),
            "target_num_selected_frames": int(target_total),
            "num_merged_desc_points": int(merged_desc_points.shape[0]),
            "num_global_scan_points": int(np.asarray(scan_xyz_raw, dtype=np.float32).shape[0]),
            "effective_max_visible_overlap": float(args.max_visible_overlap),
            "fallback_fill_count": int(fallback_fill_count),
            "random_fill_count": int(random_fill_count),
            "merged_track_ids": list(merged_track_ids),
            "rows": saved_rows,
            "error": "no valid desc-level frame candidates",
        }
        _write_json(desc_dir / "selected.json", selected_meta)
        desc_summary = dict(selected_meta)
        desc_summary["reused"] = False
        _write_json(desc_dir / "summary.json", desc_summary)
        return desc_summary

    selected, used_overlap_thr = _select_desc_views_with_auto_relax(
        candidates=desc_candidates,
        num_select=int(args.num_select),
        max_visible_overlap=float(args.max_visible_overlap),
        relax_step=float(args.overlap_relax_step),
    )
    saved_rows = _save_desc_selected_views(desc_dir=desc_dir, selected=selected, overwrite=bool(args.overwrite))
    saved_rows, fallback_fill_count = _fill_desc_rows_from_fallback(
        desc_dir=desc_dir,
        saved_rows=saved_rows,
        scene_id=str(scene_id),
        desc_id=str(desc_id),
        args=args,
    )
    saved_rows, random_fill_count = _maybe_fill_desc_rows_random_from_original(
        desc_dir=desc_dir,
        saved_rows=saved_rows,
        source_rows=original_fill_rows,
        scene_id=str(scene_id),
        desc_id=str(desc_id),
        args=args,
    )
    selected_meta = {
        "visit_id": str(scene_id),
        "desc_id": str(desc_id),
        "text": str(desc_text),
        "selected_phase": str(selected_phase),
        "selected_track_count": int(len(resolved_tracks)),
        "num_input_frames": int(len(desc_candidates)),
        "num_selected_frames": int(len(saved_rows)),
        "target_num_selected_frames": int(target_total),
        "num_merged_desc_points": int(merged_desc_points.shape[0]),
        "num_global_scan_points": int(np.asarray(scan_xyz_raw, dtype=np.float32).shape[0]),
        "effective_max_visible_overlap": float(used_overlap_thr),
        "fallback_fill_count": int(fallback_fill_count),
        "random_fill_count": int(random_fill_count),
        "merged_track_ids": list(merged_track_ids),
        "rows": saved_rows,
    }
    _write_json(desc_dir / "selected.json", selected_meta)
    desc_summary = dict(selected_meta)
    desc_summary["reused"] = False
    _write_json(desc_dir / "summary.json", desc_summary)
    return desc_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_pick_dir", type=str, default=str(DEFAULT_SRC_PICK_DIR))
    ap.add_argument("--track_data_source_dir", type=str, default=str(base.DEFAULT_TRACK_DATA_SOURCE_DIR))
    ap.add_argument("--scene_json_root", type=str, default=str(base.DEFAULT_SCENE_JSON_ROOT))
    ap.add_argument("--desc_obj_rel_dir", type=str, default=str(base.DEFAULT_DESC_OBJ_REL_DIR))
    ap.add_argument("--data_root", type=str, default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--num_select", type=int, default=20, help="number of discretized views to keep per desc")
    ap.add_argument("--max_tracks", type=int, default=0, help="0 means keep all selected tracks under the highest-priority phase")
    ap.add_argument("--scene_ids", type=str, default="", help="comma-separated; empty=all scenes under src_pick_dir")
    ap.add_argument("--scene_range", type=str, default="", help="scene index range, e.g. 0-20,30-39; empty=all")
    ap.add_argument("--desc_id", type=str, default="", help="empty=all descs")
    ap.add_argument("--desc_range", type=str, default="", help="desc index range per scene, e.g. 0-15,30-39; empty=all")
    ap.add_argument("--max_visible_overlap", type=float, default=0.6, help="skip a candidate if its visible desc-point overlap with any selected view is above this threshold")
    ap.add_argument("--overlap_relax_step", type=float, default=0.1, help="if selected count is still below num_select, increase max_visible_overlap by this step and retry until 1.0")
    ap.add_argument("--merge_voxel_size", type=float, default=0.08, help="voxel size for merging desc-level point clouds; <=0 disables voxel downsampling")
    ap.add_argument("--max_desc_points", type=int, default=80000, help="max number of merged desc points used for visibility estimation; 0 means all")
    ap.add_argument("--global_scan_voxel_size", type=float, default=0.05, help="voxel size for downsampling scene global scan before overlap computation; <=0 disables voxel downsampling")
    ap.add_argument("--max_global_scan_points", type=int, default=300000, help="max number of global scan points kept after voxel downsampling; 0 means all")
    ap.add_argument("--visible_z_band_scale", type=float, default=0.05, help="keep projected points whose depth is within z_min * scale + bias of the nearest point at the same pixel")
    ap.add_argument("--visible_z_band_bias", type=float, default=0.05, help="absolute depth bias (meters) used together with visible_z_band_scale")
    ap.add_argument("--fallback_fill_dir", type=str, default=str(DEFAULT_FALLBACK_FILL_DIR))
    ap.add_argument("--extra_fallback_fill_count", type=int, default=0, help="extra number of views to append from fallback_fill_dir after the main num_select selection")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    src_pick_dir = Path(args.src_pick_dir)
    track_data_source_dir = Path(args.track_data_source_dir)
    scene_json_root = Path(args.scene_json_root)
    desc_obj_rel_dir = Path(args.desc_obj_rel_dir)
    data_parser = DataParser(str(args.data_root))
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    scene_ranges = _parse_index_range(str(args.scene_range))
    desc_ranges = _parse_index_range(str(args.desc_range))

    if str(args.scene_ids).strip():
        scene_ids = [s.strip() for s in str(args.scene_ids).split(",") if s.strip()]
    else:
        scene_ids_all = _list_scene_ids(src_pick_dir)
        scene_ids = [sid for i, sid in enumerate(scene_ids_all) if _index_in_ranges(int(i), scene_ranges)]

    all_rows = []
    for scene_i, scene_id in enumerate(scene_ids):
        print(f"[scene {scene_i + 1}/{len(scene_ids)}] {scene_id}")
        src_rows = _load_scene_rows(src_pick_dir, str(scene_id))
        if not isinstance(src_rows, list):
            src_rows = []
        try:
            scene_js = base._load_scene(str(scene_id), scene_json_root)
        except Exception as e:
            out_scene = out_root / str(scene_id)
            out_scene.mkdir(parents=True, exist_ok=True)
            _write_json(out_scene / "summary.json", {"visit_id": str(scene_id), "error": str(e), "rows": []})
            continue

        scene_desc_rel = base._load_scene_desc_obj_rel(desc_obj_rel_dir, str(scene_id))
        pkl = track_data_source_dir / f"{scene_id}.pkl"
        if (not pkl.is_file()) or (not scene_desc_rel):
            out_scene = out_root / str(scene_id)
            out_scene.mkdir(parents=True, exist_ok=True)
            _write_json(
                out_scene / "summary.json",
                {
                    "visit_id": str(scene_id),
                    "error": "track pkl not found or desc relation json missing",
                    "rows": [],
                },
            )
            continue

        ds = SceneFunTrackDataset(str(pkl), use_depth=False)
        tracks = base._build_all_tracks(ds.data_dict if isinstance(ds.data_dict, dict) else {})
        frames = ds.videos_info if isinstance(ds.videos_info, dict) else {}
        scene_frame_rows = _build_scene_frame_fill_rows(frames)
        scan_xyz_raw = _load_scene_scan_xyz(
            str(scene_id),
            data_parser,
            voxel_size=float(args.global_scan_voxel_size),
            max_points=int(args.max_global_scan_points),
        )
        out_scene = out_root / str(scene_id)
        out_scene.mkdir(parents=True, exist_ok=True)

        row_by_desc = {}
        for row in src_rows:
            if not isinstance(row, dict):
                continue
            did = str(row.get("desc_id", "") or "").strip()
            if not did or did in row_by_desc:
                continue
            row_by_desc[did] = dict(row)
        for did in _list_fallback_desc_ids(Path(args.fallback_fill_dir), str(scene_id)):
            if did in row_by_desc:
                continue
            row_by_desc[did] = {
                "desc_id": str(did),
                "text": str(base._try_get_desc_text(scene_js, did) or ""),
                "picked": [],
            }

        ordered_desc_ids = sorted(row_by_desc.keys(), key=_num_sort_key)
        rows = []
        for row_i, desc_id in enumerate(tqdm(ordered_desc_ids, total=len(ordered_desc_ids), desc=f"desc@{scene_id}", leave=False)):
            if not _index_in_ranges(int(row_i), desc_ranges):
                continue
            if str(args.desc_id).strip() and desc_id != str(args.desc_id).strip():
                continue
            row = row_by_desc.get(desc_id, {}) or {}
            if not isinstance(row, dict):
                continue
            cur = dict(row)
            cur["_desc_rel"] = scene_desc_rel.get(desc_id, {}) or {}
            out_row = _process_desc_row(
                scene_id=str(scene_id),
                row=cur,
                scene_js=scene_js,
                tracks=tracks,
                frames=frames,
                scene_frame_rows=scene_frame_rows,
                scan_xyz_raw=scan_xyz_raw,
                out_scene=out_scene,
                args=args,
            )
            rows.append(out_row)
            all_rows.append(out_row)

        rows.sort(key=lambda x: _num_sort_key(x.get("desc_id", "")))
        _write_json(out_scene / "summary.json", {"visit_id": str(scene_id), "rows": rows})

    _write_json(out_root / "summary_all.json", all_rows)


if __name__ == "__main__":
    main()
