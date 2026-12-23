from spatialafford.randomness import stable_seed
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from tqdm import tqdm

import aggregation_base as export_base
import aggregate as export_lift
import molmo_sam as molmo_impl
import cvc as base
import tcd as td

_CODE = Path(__file__).resolve().parents[3]

from spatialafford.data.scenefun3d.data_parser import DataParser
from spatialafford.data.scenefun3d.dataset import SceneFunTrackDataset

APPEND_PROCESSOR = "select_topk_frames_3dgroup_relation_qwen_aggregate_batch"


def _load_json(path: Path, default):
    p = Path(path)
    if not p.is_file():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _copy_if_needed(src: Path, dst: Path):
    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        return False
    if dst.exists():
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


def _load_candidate_records(project_json_path: Path, scan_n: int, rank_hint: int | None = None):
    if not Path(project_json_path).is_file():
        return []
    obj = _load_json(Path(project_json_path), {})
    if not isinstance(obj, dict):
        return []
    if isinstance(obj.get("error"), str) and str(obj.get("error", "")).strip():
        return []

    video_id = str(obj.get("video_id", "") or "")
    frame_id = str(obj.get("t", "") or obj.get("frame_id", "") or "")
    rank = export_base._parse_rank_from_frame_key(Path(project_json_path).parent.name)
    if rank is None:
        rank = rank_hint

    records = []
    for rec in export_base._load_candidate_records(Path(project_json_path), int(scan_n), include_near_far=False):
        points = rec.get("points", set())
        if (not isinstance(points, set)) or len(points) == 0:
            continue
        cur = dict(rec)
        cur["video_id"] = video_id
        cur["frame_id"] = frame_id
        cur["rank"] = None if rank is None else int(rank)
        records.append(cur)
    return records


def _cluster_binary_mask_by_dbscan(scan_xyz: np.ndarray, mask: np.ndarray, eps: float, min_points: int):
    xyz = np.asarray(scan_xyz, dtype=np.float32)
    active = np.flatnonzero(np.asarray(mask, dtype=np.uint8).reshape(-1) > 0)
    if active.size == 0 or xyz.ndim != 2 or xyz.shape[0] <= int(np.max(active)) or xyz.shape[1] < 3:
        return []

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz[active, :3], dtype=np.float64))
    try:
        labels = np.asarray(
            pcd.cluster_dbscan(
                eps=float(eps),
                min_points=max(1, int(min_points)),
                print_progress=False,
            ),
            dtype=np.int32,
        )
    except Exception:
        labels = np.full((active.size,), -1, dtype=np.int32)

    out = []
    valid = labels >= 0
    if bool(np.any(valid)):
        uniq, counts = np.unique(labels[valid], return_counts=True)
        order = np.argsort(-counts)
        for oi in order:
            lb = int(uniq[oi])
            idx = active[labels == lb].astype(np.int64, copy=False)
            if idx.size > 0:
                out.append(idx)
    else:
        out.append(active.astype(np.int64, copy=False))
    return out


def _aggregate_result_points_by_group(records: list, args):
    if not records:
        return []
    groups = export_base._group_records_by_iou(records, float(args.iou_thr), float(args.contain_thr))
    groups = export_base._sort_groups(groups, str(args.num_points_tiebreak))
    out = []
    for gi, group in enumerate(groups, start=1):
        used_sets = [it.get("points", set()) for it in group if isinstance(it, dict)]
        used_sets = [s for s in used_sets if isinstance(s, set) and len(s) > 0]
        if not used_sets:
            continue
        if str(args.group_point_agg) == "ratio":
            counts = {}
            for s in used_sets:
                for ii in s:
                    counts[ii] = int(counts.get(ii, 0)) + 1
            idx = [ii for ii, cc in counts.items() if (float(cc) / float(len(used_sets))) >= float(args.group_ratio_thr)]
            if not idx:
                idx = sorted(set().union(*used_sets))
        else:
            idx = sorted(set().union(*used_sets))
        if not idx:
            continue
        source_frames = sorted(
            {
                (str(it.get("video_id", "") or ""), str(it.get("frame_id", "") or ""))
                for it in group
                if isinstance(it, dict) and str(it.get("video_id", "") or "") and str(it.get("frame_id", "") or "")
            }
        )
        best = export_base._pick_best_record(group, str(args.num_points_tiebreak))
        best_score = float(best.get("score", 0.0) or 0.0) if isinstance(best, dict) else 0.0
        out.append(
            {
                "result_rank": int(len(out) + 1),
                "aggregation_method": "group",
                "cluster_rank": int(gi),
                "point_indices": np.asarray(idx, dtype=np.int64),
                "num_points": int(len(idx)),
                "num_records": int(len(group)),
                "confidence": float(best_score),
                "source_frames": [{"video_id": v, "frame_id": f} for v, f in source_frames],
                "records": group,
            }
        )
        if int(args.max_results) > 0 and len(out) >= int(args.max_results):
            break
    return out


def _aggregate_result_points_by_dbscan(records: list, scan_xyz: np.ndarray, args):
    if not records:
        return []
    scan_xyz = np.asarray(scan_xyz, dtype=np.float32)
    scan_n = int(scan_xyz.shape[0])
    if scan_n <= 0:
        return []

    used_sets = [it.get("points", set()) for it in records if isinstance(it, dict)]
    used_sets = [s for s in used_sets if isinstance(s, set) and len(s) > 0]
    if not used_sets:
        return []

    acc = np.zeros((scan_n,), dtype=np.float32)
    for s in used_sets:
        idx = np.fromiter(s, dtype=np.int64)
        idx = idx[(idx >= 0) & (idx < scan_n)]
        if idx.size > 0:
            acc[np.unique(idx)] += 1.0
    ratio = export_lift._np_normalize(acc / float(max(1, len(used_sets))))
    pred_mask = (ratio > float(args.lift_ratio_thr)).astype(np.uint8)
    clusters = _cluster_binary_mask_by_dbscan(
        scan_xyz=scan_xyz,
        mask=pred_mask,
        eps=float(args.dbscan_eps),
        min_points=int(args.dbscan_min_points),
    )
    out = []
    for ci, idx in enumerate(clusters, start=1):
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        idx = idx[(idx >= 0) & (idx < scan_n)]
        if idx.size == 0:
            continue
        idx_set = {int(x) for x in idx.tolist()}
        cluster_records = []
        source_frames = set()
        for rec in records:
            pts = rec.get("points", set()) if isinstance(rec, dict) else set()
            if not isinstance(pts, set) or len(pts) == 0:
                continue
            if export_base._intersect_count_sets(pts, idx_set) <= 0:
                continue
            cluster_records.append(rec)
            video_id = str(rec.get("video_id", "") or "")
            frame_id = str(rec.get("frame_id", "") or "")
            if video_id and frame_id:
                source_frames.add((video_id, frame_id))
        conf = float(np.max(ratio[idx])) if idx.size > 0 else 0.0
        out.append(
            {
                "result_rank": int(len(out) + 1),
                "aggregation_method": "dbscan",
                "cluster_rank": int(ci),
                "point_indices": idx.astype(np.int64, copy=False),
                "num_points": int(idx.size),
                "num_records": int(len(cluster_records)),
                "confidence": float(conf),
                "source_frames": [{"video_id": v, "frame_id": f} for v, f in sorted(source_frames)],
                "records": cluster_records,
            }
        )
        if int(args.max_results) > 0 and len(out) >= int(args.max_results):
            break
    return out


def _project_points_visible_stats(
    points_xyz: np.ndarray,
    frame_info: dict | None,
    *,
    max_points: int,
    seed: int,
    z_band_scale: float,
    z_band_bias: float,
):
    pts = np.asarray(points_xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
        return {
            "visible_ratio": 0.0,
            "visible_count": 0,
            "center_dist_norm": 1.0,
            "center_xy": None,
            "main_obj_fully_visible": False,
            "touches_image_edge": True,
            "edge_margin_norm": -1.0,
        }
    if not isinstance(frame_info, dict):
        return {
            "visible_ratio": 0.0,
            "visible_count": 0,
            "center_dist_norm": 1.0,
            "center_xy": None,
            "main_obj_fully_visible": False,
            "touches_image_edge": True,
            "edge_margin_norm": -1.0,
        }
    pose = np.asarray(frame_info.get("pose"), dtype=np.float64)
    K = np.asarray(frame_info.get("intrinsics") or frame_info.get("intrinsic"), dtype=np.float64)
    img_path = str(frame_info.get("image_path", "") or "").strip()
    if pose.shape != (4, 4) or K.shape != (3, 3) or not img_path:
        return {
            "visible_ratio": 0.0,
            "visible_count": 0,
            "center_dist_norm": 1.0,
            "center_xy": None,
            "main_obj_fully_visible": False,
            "touches_image_edge": True,
            "edge_margin_norm": -1.0,
        }
    img_w, img_h = base._img_size(img_path)
    u, v, z, orig_idx = td._project_points_with_orig_idx(
        points_xyz=pts,
        pose=pose,
        K=K,
        w=int(img_w),
        h=int(img_h),
        max_points=int(max_points),
        seed=int(seed),
    )
    if z.size == 0:
        return {
            "visible_ratio": 0.0,
            "visible_count": 0,
            "center_dist_norm": 1.0,
            "center_xy": None,
            "main_obj_fully_visible": False,
            "touches_image_edge": True,
            "edge_margin_norm": -1.0,
        }

    lin = v.astype(np.int64) * int(img_w) + u.astype(np.int64)
    order = np.lexsort((z, lin))
    lin_s = lin[order]
    u_s = u[order]
    v_s = v[order]
    z_s = z[order]
    idx_s = orig_idx[order]
    visible_orig = []
    visible_u = []
    visible_v = []
    start = 0
    total = int(lin_s.shape[0])
    while start < total:
        end = start + 1
        cur_lin = lin_s[start]
        while end < total and lin_s[end] == cur_lin:
            end += 1
        z_min = float(z_s[start])
        z_thr = float(z_min + z_min * float(z_band_scale) + float(z_band_bias))
        keep = z_s[start:end] <= z_thr
        if bool(np.any(keep)):
            visible_orig.append(idx_s[start:end][keep])
            visible_u.append(u_s[start:end][keep].astype(np.float32, copy=False))
            visible_v.append(v_s[start:end][keep].astype(np.float32, copy=False))
        start = end
    if visible_orig:
        visible_idx = np.unique(np.concatenate(visible_orig, axis=0).astype(np.int64, copy=False))
        u_keep = np.concatenate(visible_u, axis=0).astype(np.float32, copy=False)
        v_keep = np.concatenate(visible_v, axis=0).astype(np.float32, copy=False)
    else:
        visible_idx = np.zeros((0,), dtype=np.int64)
        u_keep = np.zeros((0,), dtype=np.float32)
        v_keep = np.zeros((0,), dtype=np.float32)
    if visible_idx.size == 0 or u_keep.size == 0:
        return {
            "visible_ratio": 0.0,
            "visible_count": 0,
            "center_dist_norm": 1.0,
            "center_xy": None,
            "main_obj_fully_visible": False,
            "touches_image_edge": True,
            "edge_margin_norm": -1.0,
        }

    cx = float(np.mean(u_keep))
    cy = float(np.mean(v_keep))
    dx = cx - (float(img_w) * 0.5)
    dy = cy - (float(img_h) * 0.5)
    center_dist = float(np.sqrt(dx * dx + dy * dy))
    center_dist_norm = float(center_dist / max(1e-6, np.sqrt((float(img_w) * 0.5) ** 2 + (float(img_h) * 0.5) ** 2)))
    bx1 = float(np.min(u_keep))
    by1 = float(np.min(v_keep))
    bx2 = float(np.max(u_keep) + 1.0)
    by2 = float(np.max(v_keep) + 1.0)
    vis_stats = base._bbox_visibility_stats([bx1, by1, bx2, by2], int(img_w), int(img_h))
    return {
        "visible_ratio": float(visible_idx.size) / float(int(pts.shape[0])),
        "visible_count": int(visible_idx.size),
        "center_dist_norm": float(center_dist_norm),
        "center_xy": [float(cx), float(cy)],
        "main_obj_fully_visible": bool(vis_stats["main_obj_fully_visible"]),
        "touches_image_edge": bool(vis_stats["touches_image_edge"]),
        "edge_margin_norm": float(vis_stats["edge_margin_norm"]),
    }


def _seed_rows_from_row(row: dict):
    return td._build_track_seed_rows(row or {})


def _resolve_seed_tracks(seed_rows: list, tracks: list):
    resolved = []
    seen = set()
    for seed in seed_rows or []:
        if not isinstance(seed, dict):
            continue
        track_idx = int(seed.get("track_idx", -1))
        if track_idx < 0 or track_idx >= len(tracks):
            continue
        track = tracks[track_idx]
        merged_id = str(track.get("merged_id", "") or "")
        if merged_id != str(seed.get("merged_id", "") or ""):
            continue
        key = (int(track_idx), merged_id)
        if key in seen:
            continue
        seen.add(key)
        resolved.append({"track_idx": int(track_idx), "track": track, "seed": dict(seed)})
    return resolved


def _normalize_saved_row(rec: dict):
    if not isinstance(rec, dict):
        return None
    video_id = str(rec.get("video_id", "") or "").strip()
    frame_id = str(rec.get("frame_id", "") or rec.get("t", "") or "").strip()
    img_path = str(
        rec.get("saved_image", "")
        or rec.get("source_image_path", "")
        or rec.get("image_path", "")
        or ""
    ).strip()
    if (not video_id) or (not frame_id) or (not img_path):
        return None
    out = dict(rec)
    try:
        out["rank"] = int(out.get("rank", 10**9) or 10**9)
    except Exception:
        out["rank"] = 10**9
    out["video_id"] = video_id
    out["frame_id"] = frame_id
    if not str(out.get("saved_image", "") or "").strip():
        out["saved_image"] = img_path
    if not str(out.get("source_image_path", "") or "").strip():
        out["source_image_path"] = img_path
    return out


def _collect_existing_desc_rows(row: dict, desc_dir: Path):
    out = []
    seen = set()

    candidates = []
    if isinstance(row, dict):
        if isinstance(row.get("rows"), list):
            candidates.extend([it for it in row.get("rows", []) if isinstance(it, dict)])
        if isinstance(row.get("picked"), list):
            candidates.extend([it for it in row.get("picked", []) if isinstance(it, dict)])

    selected_obj = _load_json(Path(desc_dir) / "selected.json", {})
    if isinstance(selected_obj, dict) and isinstance(selected_obj.get("rows"), list):
        candidates.extend([it for it in selected_obj.get("rows", []) if isinstance(it, dict)])

    picked_obj = _load_json(Path(desc_dir) / "picked.json", {})
    if isinstance(picked_obj, dict) and isinstance(picked_obj.get("picked"), list):
        candidates.extend([it for it in picked_obj.get("picked", []) if isinstance(it, dict)])

    for rec in candidates:
        cur = _normalize_saved_row(rec)
        if cur is None:
            continue
        key = (
            int(cur.get("rank", 10**9) or 10**9),
            str(cur.get("video_id", "") or ""),
            str(cur.get("frame_id", "") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(cur)

    out.sort(key=lambda x: (int(x.get("rank", 10**9) or 10**9), str(x.get("video_id", "") or ""), str(x.get("frame_id", "") or "")))
    return out


def _max_rank_in_desc_rows(desc_rows: list):
    best = 0
    for rec in desc_rows or []:
        if not isinstance(rec, dict):
            continue
        try:
            rk = int(rec.get("rank", 0) or 0)
        except Exception:
            rk = 0
        best = max(best, rk)
    return int(best)


def _max_rank_in_desc_dir(desc_dir: Path):
    best = 0
    for p in Path(desc_dir).iterdir():
        if not p.is_file():
            continue
        info = molmo_impl._parse_rank_origin_name(p.name) or molmo_impl._parse_rank_rgb_name(p.name)
        if info is None:
            continue
        try:
            best = max(best, int(info.get("rank", 0) or 0))
        except Exception:
            continue
    return int(best)


def _frame_key_set(rows: list):
    out = set()
    for rec in rows or []:
        if not isinstance(rec, dict):
            continue
        video_id = str(rec.get("video_id", "") or "").strip()
        frame_id = str(rec.get("frame_id", "") or rec.get("t", "") or "").strip()
        if (not video_id) or (not frame_id):
            continue
        out.add((video_id, frame_id))
    return out


def _build_updated_summary_row(*, base_row: dict, scene_id: str, desc_id: str, desc_text: str, desc_dir: Path, existing_desc_rows: list, appended_rows: list):
    merged_rows = [dict(it) for it in existing_desc_rows if isinstance(it, dict)] + [dict(it) for it in appended_rows if isinstance(it, dict)]
    merged_rows.sort(key=lambda x: (int(x.get("rank", 10**9) or 10**9), str(x.get("video_id", "") or ""), str(x.get("frame_id", "") or "")))
    out_row = dict(base_row or {})
    out_row["visit_id"] = str(scene_id)
    out_row["desc_id"] = str(desc_id)
    out_row["text"] = str(desc_text)
    out_row["saved"] = merged_rows
    out_row["picked"] = merged_rows
    out_row["rows"] = merged_rows
    out_row["num_selected_frames"] = int(len(merged_rows))
    out_row["desc_dir"] = str(desc_dir)
    return out_row


def _load_desc_summary(desc_dir: Path):
    data = _load_json(Path(desc_dir) / "summary.json", {})
    return data if isinstance(data, dict) else {}


def _is_matching_appended_frame(rec: dict, args):
    if not isinstance(rec, dict):
        return False
    if not bool(rec.get("is_appended_frame", False)):
        return False
    if str(rec.get("append_processor", "") or "") != str(APPEND_PROCESSOR):
        return False
    if str(rec.get("append_proj_dirname", "") or "") != str(args.proj_dirname):
        return False
    if str(rec.get("append_aggregate_mode", "") or "") != str(args.aggregate_mode):
        return False
    return True


def _summary_has_matching_appended_frame(data: dict, args):
    if not isinstance(data, dict):
        return False
    for key in ("rows", "saved", "picked", "appended_rows"):
        rows = data.get(key)
        if not isinstance(rows, list):
            continue
        for rec in rows:
            if _is_matching_appended_frame(rec, args):
                return True
    return False


def _is_desc_already_processed(desc_dir: Path, args):
    data = _load_desc_summary(desc_dir)
    if not isinstance(data, dict) or not data:
        return False
    if _summary_has_matching_appended_frame(data, args):
        return True
    if str(data.get("append_processor", "") or "") != str(APPEND_PROCESSOR):
        return False
    if str(data.get("append_proj_dirname", "") or "") != str(args.proj_dirname):
        return False
    if str(data.get("append_aggregate_mode", "") or "") != str(args.aggregate_mode):
        return False
    return bool(int(data.get("num_appended_rows", 0) or 0) > 0)


def _result_frame_sort_key(rec: dict):
    return (
        float(rec.get("center_dist_norm", 1.0) or 1.0),
        -float(rec.get("visible_ratio", 0.0) or 0.0),
        -int(bool(rec.get("main_obj_fully_visible", False))),
        -float(rec.get("edge_margin_norm", 0.0) or 0.0),
        -float(rec.get("bbox_area", 0.0) or 0.0),
        -float(rec.get("mask_score", 0.0) or 0.0),
        str(rec.get("video_id", "") or ""),
        str(rec.get("frame_id", "") or ""),
    )


def _build_result_frame_candidates(
    result_points_xyz: np.ndarray,
    resolved_tracks: list,
    frames: dict,
    args,
    scene_id: str,
    desc_id: str,
    result_rank: int,
    blocked_keys: set | None = None,
):
    out = []
    seen = set() if blocked_keys is None else set(blocked_keys)
    for item in resolved_tracks or []:
        track = item.get("track") if isinstance(item, dict) else None
        track_idx = int((item or {}).get("track_idx", -1))
        if not isinstance(track, dict):
            continue
        merged_id = str(track.get("merged_id", "") or "")
        for inst in track.get("instances_in_track", []) or []:
            frame_id = str(inst.get("frame_id", "") or "")
            video_id = str(inst.get("video_id", "") or "")
            bbox = inst.get("bbox")
            if not frame_id or not video_id or bbox is None:
                continue
            key = (video_id, frame_id)
            if key in seen:
                continue
            seen.add(key)
            fi = base._get_frame_info(frames, inst.get("frame_id"), inst.get("video_id"))
            img_path = fi.get("image_path") if isinstance(fi, dict) else None
            if not img_path:
                continue
            stats = _project_points_visible_stats(
                result_points_xyz,
                fi,
                max_points=int(args.max_result_points),
                seed=stable_seed("result_visible", str(scene_id), str(desc_id), int(result_rank), video_id, frame_id),
                z_band_scale=float(args.visible_z_band_scale),
                z_band_bias=float(args.visible_z_band_bias),
            )
            if float(stats["visible_ratio"]) < float(args.min_visible_ratio):
                continue
            x1, y1, x2, y2 = [float(v) for v in np.asarray(bbox, np.float32).reshape(-1)[:4]]
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            out.append(
                {
                    "track_idx": int(track_idx),
                    "merged_id": merged_id,
                    "video_id": video_id,
                    "frame_id": frame_id,
                    "image_path": str(img_path),
                    "source_path": str(img_path),
                    "bbox": [x1, y1, x2, y2],
                    "bbox_area": float(area),
                    "mask_score": float(inst.get("mask_score", 0.0) or 0.0),
                    "prompt_name": str(inst.get("prompt_name", "") or "").strip().lower(),
                    "visible_ratio": float(stats["visible_ratio"]),
                    "visible_count": int(stats["visible_count"]),
                    "center_dist_norm": float(stats["center_dist_norm"]),
                    "center_xy": stats["center_xy"],
                    "main_obj_fully_visible": bool(stats["main_obj_fully_visible"]),
                    "touches_image_edge": bool(stats["touches_image_edge"]),
                    "edge_margin_norm": float(stats["edge_margin_norm"]),
                    "selection_phase": "track_visible_select",
                }
            )
    out.sort(key=_result_frame_sort_key)
    final_rows = []
    for idx, rec in enumerate(out, start=1):
        cur = dict(rec)
        cur["source_rank"] = int(idx)
        final_rows.append(cur)
    return final_rows


def _iter_scene_frames(frames: dict):
    if not isinstance(frames, dict):
        return
    for video_key, value in frames.items():
        if not isinstance(value, dict):
            continue
        if any(k in value for k in ("image_path", "pose", "intrinsics", "intrinsic")):
            frame_id = str(value.get("frame_id", video_key) or video_key)
            video_id = str(value.get("video_id", "") or "")
            yield video_id, frame_id, value
            continue
        for frame_key, fi in value.items():
            if not isinstance(fi, dict):
                continue
            if not str(fi.get("image_path", "") or "").strip():
                continue
            yield str(video_key), str(frame_key), fi


def _build_scene_frame_candidates(
    result_points_xyz: np.ndarray,
    frames: dict,
    args,
    scene_id: str,
    desc_id: str,
    result_rank: int,
    blocked_keys: set | None = None,
):
    out = []
    seen = set() if blocked_keys is None else set(blocked_keys)
    for video_id, frame_id, fi in _iter_scene_frames(frames):
        key = (str(video_id), str(frame_id))
        if (not key[0]) or (not key[1]) or key in seen:
            continue
        img_path = str(fi.get("image_path", "") or "").strip()
        if not img_path:
            continue
        stats = _project_points_visible_stats(
            result_points_xyz,
            fi,
            max_points=int(args.max_result_points),
            seed=stable_seed("result_visible_scene", str(scene_id), str(desc_id), int(result_rank), video_id, frame_id),
            z_band_scale=float(args.visible_z_band_scale),
            z_band_bias=float(args.visible_z_band_bias),
        )
        if float(stats["visible_ratio"]) < float(args.min_visible_ratio):
            continue
        seen.add(key)
        out.append(
            {
                "track_idx": -1,
                "merged_id": "",
                "video_id": str(video_id),
                "frame_id": str(frame_id),
                "image_path": img_path,
                "source_path": img_path,
                "bbox": [],
                "bbox_area": 0.0,
                "mask_score": 0.0,
                "prompt_name": "",
                "visible_ratio": float(stats["visible_ratio"]),
                "visible_count": int(stats["visible_count"]),
                "center_dist_norm": float(stats["center_dist_norm"]),
                "center_xy": stats["center_xy"],
                "main_obj_fully_visible": bool(stats["main_obj_fully_visible"]),
                "touches_image_edge": bool(stats["touches_image_edge"]),
                "edge_margin_norm": float(stats["edge_margin_norm"]),
                "selection_phase": "scene_visible_select",
            }
        )
    out.sort(key=_result_frame_sort_key)
    final_rows = []
    for idx, rec in enumerate(out, start=1):
        cur = dict(rec)
        cur["source_rank"] = int(idx)
        final_rows.append(cur)
    return final_rows


def _copy_ranked_image(src_img_path: str, dst_dir: Path, rank_i: int, video_id: str, frame_id: str):
    src = Path(str(src_img_path))
    if not src.is_file():
        return ""
    suf = src.suffix if src.suffix else ".jpg"
    out_path = dst_dir / f"rank_{rank_i:02d}_vid_{_safe(video_id, 32)}_t_{_safe(frame_id, 48)}{suf}"
    ok = _copy_if_needed(src, out_path)
    return str(out_path) if ok else ""


def _save_result_rows(desc_dir: Path, result_meta: dict, selected_rows: list, start_rank: int, blocked_keys: set | None = None, args=None):
    saved_rows = []
    next_rank = int(start_rank)
    blocked = set() if blocked_keys is None else set(blocked_keys)
    for rec in selected_rows or []:
        key = (str(rec.get("video_id", "") or ""), str(rec.get("frame_id", "") or ""))
        if (not key[0]) or (not key[1]) or key in blocked:
            continue
        saved_img = _copy_ranked_image(
            src_img_path=str(rec.get("image_path", "") or rec.get("source_path", "") or ""),
            dst_dir=desc_dir,
            rank_i=int(next_rank),
            video_id=str(rec.get("video_id", "") or ""),
            frame_id=str(rec.get("frame_id", "") or ""),
        )
        if not saved_img:
            continue
        blocked.add(key)
        saved_rows.append(
            {
                "rank": int(next_rank),
                "source_rank": int(rec.get("source_rank", len(saved_rows) + 1) or (len(saved_rows) + 1)),
                "video_id": str(rec.get("video_id", "") or ""),
                "frame_id": str(rec.get("frame_id", "") or ""),
                "source_image_path": str(rec.get("image_path", "") or rec.get("source_path", "") or ""),
                "saved_image": str(saved_img),
                "track_idx": int(rec.get("track_idx", -1)),
                "merged_id": str(rec.get("merged_id", "") or ""),
                "bbox": rec.get("bbox", []),
                "bbox_area": float(rec.get("bbox_area", 0.0) or 0.0),
                "mask_score": float(rec.get("mask_score", 0.0) or 0.0),
                "visible_ratio": float(rec.get("visible_ratio", 0.0) or 0.0),
                "visible_count": int(rec.get("visible_count", 0) or 0),
                "center_dist_norm": float(rec.get("center_dist_norm", 1.0) or 1.0),
                "center_xy": rec.get("center_xy"),
                "main_obj_fully_visible": bool(rec.get("main_obj_fully_visible", False)),
                "touches_image_edge": bool(rec.get("touches_image_edge", False)),
                "edge_margin_norm": float(rec.get("edge_margin_norm", 0.0) or 0.0),
                "selection_phase": str(rec.get("selection_phase", "result_visible_select") or "result_visible_select"),
                "result_rank": int(result_meta.get("result_rank", -1) or -1),
                "aggregation_method": str(result_meta.get("aggregation_method", "") or ""),
                "result_confidence": float(result_meta.get("confidence", 0.0) or 0.0),
                "is_appended_frame": True,
                "append_processor": str(APPEND_PROCESSOR),
                "append_proj_dirname": str(getattr(args, "proj_dirname", "") or ""),
                "append_aggregate_mode": str(getattr(args, "aggregate_mode", "") or ""),
            }
        )
        next_rank += 1
    return saved_rows, int(next_rank)


def _build_desc_result_candidates(desc_dir: Path, scan_xyz_raw: np.ndarray, args):
    scan_xyz_raw = np.asarray(scan_xyz_raw, dtype=np.float32)
    scan_n = int(scan_xyz_raw.shape[0])
    if scan_n <= 0:
        return []

    proj_root = Path(desc_dir) / str(args.proj_dirname)
    layout = str(args.layout)
    if layout == "auto":
        if (proj_root / "projected_candidates.json").exists() or any(
            re.match(r"^top(\d+)$", p.name) for p in (proj_root.iterdir() if proj_root.exists() else []) if p.is_dir()
        ):
            layout = "novel_view_topk"
        else:
            layout = "topframes_origin"
    units = export_base._discover_proj_units(Path(desc_dir), str(args.proj_dirname), layout)
    if int(args.use_frames) > 0:
        units = units[: int(args.use_frames)]

    records = []
    for ui, unit in enumerate(units, start=1):
        pj = Path(unit) / "projected_candidates.json"
        records.extend(_load_candidate_records(pj, scan_n=scan_n, rank_hint=int(ui)))
    if not records:
        return []

    if str(args.aggregate_mode) == "dbscan":
        return _aggregate_result_points_by_dbscan(records=records, scan_xyz=scan_xyz_raw, args=args)
    return _aggregate_result_points_by_group(records=records, args=args)


def _process_desc_row(scene_id: str, row: dict, scene_js: dict, tracks: list, frames: dict, scan_xyz_raw: np.ndarray, src_scene_dir: Path, out_scene: Path, args):
    desc_id = str((row or {}).get("desc_id", "") or "")
    desc_rel = (row or {}).get("_desc_rel") or {}
    desc_text = _load_desc_text(scene_js, desc_rel, desc_id, row)
    src_desc_dir = _find_desc_dir(src_scene_dir, desc_id)
    if src_desc_dir is None:
        src_desc_dir = src_scene_dir / f"{_safe(desc_id, 60)}_{_safe(desc_text, 80)}"
    desc_dir = out_scene / src_desc_dir.name
    desc_dir.mkdir(parents=True, exist_ok=True)

    inplace_mode = False
    try:
        inplace_mode = Path(src_desc_dir).resolve() == Path(desc_dir).resolve()
    except Exception:
        inplace_mode = str(src_desc_dir) == str(desc_dir)

    if bool(args.skip_if_processed) and _is_desc_already_processed(desc_dir, args):
        cached = _load_desc_summary(desc_dir)
        if isinstance(cached, dict) and cached:
            return cached

    seed_rows = _seed_rows_from_row(row or {})
    resolved_tracks = _resolve_seed_tracks(seed_rows, tracks)
    existing_desc_rows = _collect_existing_desc_rows(row=row or {}, desc_dir=desc_dir) if bool(inplace_mode) else []
    result_candidates = _build_desc_result_candidates(
        desc_dir=src_desc_dir,
        scan_xyz_raw=np.asarray(scan_xyz_raw, dtype=np.float32),
        args=args,
    )
    if not result_candidates:
        desc_summary = _build_updated_summary_row(
            base_row=row or {},
            scene_id=str(scene_id),
            desc_id=str(desc_id),
            desc_text=str(desc_text),
            desc_dir=desc_dir,
            existing_desc_rows=existing_desc_rows,
            appended_rows=[],
        )
        desc_summary["aggregate_mode"] = str(args.aggregate_mode)
        desc_summary["num_seed_tracks"] = int(len(resolved_tracks))
        desc_summary["num_results"] = 0
        desc_summary["num_existing_rows_before_append"] = int(len(existing_desc_rows))
        desc_summary["num_appended_rows"] = 0
        desc_summary["results"] = []
        desc_summary["error"] = "no valid aggregated qwen/sam2 results"
        desc_summary["append_processor"] = str(APPEND_PROCESSOR)
        desc_summary["append_proj_dirname"] = str(args.proj_dirname)
        desc_summary["append_aggregate_mode"] = str(args.aggregate_mode)
        _write_json(desc_dir / "summary.json", desc_summary)
        return desc_summary

    result_summaries = []
    appended_rows = []
    next_rank = 1 if not bool(inplace_mode) else max(_max_rank_in_desc_rows(existing_desc_rows), _max_rank_in_desc_dir(desc_dir)) + 1
    blocked_frame_keys = _frame_key_set(existing_desc_rows)
    for result_meta in result_candidates:
        remain_budget = int(args.max_new_images) - int(len(appended_rows)) if int(args.max_new_images) > 0 else int(args.num_select_per_result)
        if int(args.max_new_images) > 0 and remain_budget <= 0:
            break
        result_rank = int(result_meta.get("result_rank", len(result_summaries) + 1) or (len(result_summaries) + 1))

        idx = np.asarray(result_meta.get("point_indices", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
        idx = idx[(idx >= 0) & (idx < int(np.asarray(scan_xyz_raw, dtype=np.float32).shape[0]))]
        if idx.size == 0:
            continue
        result_points_xyz = np.asarray(scan_xyz_raw, dtype=np.float32)[idx]
        target_k = min(int(args.num_select_per_result), int(remain_budget)) if int(args.max_new_images) > 0 else int(args.num_select_per_result)
        if target_k <= 0:
            break
        selected_candidates = _build_result_frame_candidates(
            result_points_xyz=result_points_xyz,
            resolved_tracks=resolved_tracks,
            frames=frames,
            args=args,
            scene_id=str(scene_id),
            desc_id=str(desc_id),
            result_rank=int(result_rank),
            blocked_keys=blocked_frame_keys,
        )
        if len(selected_candidates) < int(target_k):
            stage2_blocked = set(blocked_frame_keys)
            stage2_blocked.update(_frame_key_set(selected_candidates))
            scene_candidates = _build_scene_frame_candidates(
                result_points_xyz=result_points_xyz,
                frames=frames,
                args=args,
                scene_id=str(scene_id),
                desc_id=str(desc_id),
                result_rank=int(result_rank),
                blocked_keys=stage2_blocked,
            )
            need = max(0, int(target_k) - len(selected_candidates))
            if need > 0:
                selected_candidates.extend(scene_candidates[:need])
        selected_candidates = selected_candidates[: max(0, int(target_k))]
        saved_rows, next_rank = _save_result_rows(
            desc_dir=desc_dir,
            result_meta=result_meta,
            selected_rows=selected_candidates,
            start_rank=int(next_rank),
            blocked_keys=blocked_frame_keys,
            args=args,
        )
        blocked_frame_keys.update(_frame_key_set(saved_rows))
        stage2_fill_count = sum(1 for it in saved_rows if str((it or {}).get("selection_phase", "") or "") == "scene_visible_select")
        result_summary = {
            "result_rank": int(result_rank),
            "aggregation_method": str(result_meta.get("aggregation_method", "") or ""),
            "cluster_rank": int(result_meta.get("cluster_rank", result_rank) or result_rank),
            "num_points": int(idx.size),
            "num_records": int(result_meta.get("num_records", 0) or 0),
            "confidence": float(result_meta.get("confidence", 0.0) or 0.0),
            "fallback_fill_count": int(stage2_fill_count),
            "result_dir": str(desc_dir),
            "rows": saved_rows,
            "reused": False,
        }
        result_summaries.append(result_summary)
        appended_rows.extend([dict(it) for it in saved_rows if isinstance(it, dict)])

    desc_summary = _build_updated_summary_row(
        base_row=row or {},
        scene_id=str(scene_id),
        desc_id=str(desc_id),
        desc_text=str(desc_text),
        desc_dir=desc_dir,
        existing_desc_rows=existing_desc_rows,
        appended_rows=appended_rows,
    )
    desc_summary["aggregate_mode"] = str(args.aggregate_mode)
    desc_summary["inplace_mode"] = bool(inplace_mode)
    desc_summary["num_seed_tracks"] = int(len(resolved_tracks))
    desc_summary["num_results"] = int(len(result_summaries))
    desc_summary["num_existing_rows_before_append"] = int(len(existing_desc_rows))
    desc_summary["num_appended_rows"] = int(len(appended_rows))
    desc_summary["max_new_images"] = int(args.max_new_images)
    desc_summary["results"] = result_summaries
    desc_summary["appended_rows"] = [dict(it) for it in appended_rows if isinstance(it, dict)]
    desc_summary["append_processor"] = str(APPEND_PROCESSOR)
    desc_summary["append_proj_dirname"] = str(args.proj_dirname)
    desc_summary["append_aggregate_mode"] = str(args.aggregate_mode)
    _write_json(desc_dir / "summary.json", desc_summary)
    return desc_summary


def main():
    DEFAULT_SRC_PICK_DIR = "."
    DEFAULT_PROJ_DIRNAME = "qwen3_8b_think_sam2_topframe_nofuncobj_topk_fixprompt"
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src_pick_dir",
        type=str,
        default=str(DEFAULT_SRC_PICK_DIR),
        help="single working directory; read existing desc results here and append new images/json updates in place",
    )
    ap.add_argument("--track_data_source_dir", type=str, default=str(base.DEFAULT_TRACK_DATA_SOURCE_DIR))
    ap.add_argument("--scene_json_root", type=str, default=str(base.DEFAULT_SCENE_JSON_ROOT))
    ap.add_argument("--desc_obj_rel_dir", type=str, default=str(base.DEFAULT_DESC_OBJ_REL_DIR))
    ap.add_argument("--data_root", type=str, default=str(td.DEFAULT_DATA_ROOT))
    ap.add_argument("--proj_dirname", type=str, default=str(DEFAULT_PROJ_DIRNAME))
    ap.add_argument("--layout", type=str, default="auto", choices=["auto", "topframes_origin", "novel_view_topk"])
    ap.add_argument("--use_frames", type=int, default=0, help="0 means use all projected frame units")
    ap.add_argument("--aggregate_mode", type=str, default="group", choices=["dbscan", "group"])
    ap.add_argument("--max_results", type=int, default=0, help="0 means keep all aggregated results")
    ap.add_argument("--lift_ratio_thr", type=float, default=0.5, help="threshold after lift-ratio normalization for dbscan mode")
    ap.add_argument("--dbscan_eps", type=float, default=0.02)
    ap.add_argument("--dbscan_min_points", type=int, default=10)
    ap.add_argument("--iou_thr", type=float, default=0.5)
    ap.add_argument("--contain_thr", type=float, default=0.7)
    ap.add_argument("--num_points_tiebreak", type=str, default="max", choices=["max", "min"])
    ap.add_argument("--group_point_agg", type=str, default="union", choices=["union", "ratio"])
    ap.add_argument("--group_ratio_thr", type=float, default=0.5)
    ap.add_argument("--num_select_per_result", type=int, default=3, help="default number of new frames to select per aggregated result")
    ap.add_argument("--max_new_images", type=int, default=30, help="maximum number of newly appended images per desc; 0 means no limit")
    ap.add_argument("--min_visible_ratio", type=float, default=0.01, help="minimum visible ratio of aggregated result points in a frame")
    ap.add_argument("--max_result_points", type=int, default=80000, help="max number of result points used for per-frame visibility estimation; 0 means all")
    ap.add_argument("--visible_z_band_scale", type=float, default=0.05)
    ap.add_argument("--visible_z_band_bias", type=float, default=0.05)
    ap.add_argument("--scene_ids", type=str, default="", help="comma-separated; empty=all scenes under src_pick_dir")
    ap.add_argument("--scene_range", type=str, default="", help="scene index range, e.g. 0-20,30-39; empty=all")
    ap.add_argument("--desc_id", type=str, default="", help="empty=all descs")
    ap.add_argument("--desc_range", type=str, default="", help="desc index range per scene, e.g. 0-15,30-39; empty=all")
    ap.add_argument("--skip_if_processed", dest="skip_if_processed", action="store_true", help="skip desc if this script already processed it with the same proj_dirname and aggregate_mode")
    ap.add_argument("--no_skip_if_processed", dest="skip_if_processed", action="store_false", help="force re-run even if the same desc was already processed by this script")
    ap.set_defaults(skip_if_processed=True)
    args = ap.parse_args()

    src_pick_dir = Path(args.src_pick_dir)
    out_root = Path(args.src_pick_dir)
    track_data_source_dir = Path(args.track_data_source_dir)
    scene_json_root = Path(args.scene_json_root)
    desc_obj_rel_dir = Path(args.desc_obj_rel_dir)
    data_parser = DataParser(str(args.data_root))

    out_root.mkdir(parents=True, exist_ok=True)
    scene_ranges = _parse_index_range(str(args.scene_range))
    desc_ranges = _parse_index_range(str(args.desc_range))

    if str(args.scene_ids).strip():
        scene_ids = [s.strip() for s in str(args.scene_ids).split(",") if s.strip()]
    else:
        scene_ids_all = _list_scene_ids(src_pick_dir)
        if scene_ranges:
            scene_ids = [sid for i, sid in enumerate(scene_ids_all) if _index_in_ranges(int(i), scene_ranges)]
        else:
            scene_ids = scene_ids_all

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
        frames = ds.videos_info if isinstance(ds.videos_info, dict) else (ds.frames_info if isinstance(ds.frames_info, dict) else {})
        try:
            pcd = data_parser.get_laser_scan(str(scene_id))
            scan_xyz_raw = np.asarray(pcd.points, dtype=np.float32)
        except Exception:
            scan_xyz_raw = np.zeros((0, 3), dtype=np.float32)
        out_scene = out_root / str(scene_id)
        out_scene.mkdir(parents=True, exist_ok=True)
        src_scene_dir = src_pick_dir / str(scene_id)

        rows = []
        ordered_rows = [row for row in src_rows if isinstance(row, dict)]
        for row_i, row in enumerate(tqdm(ordered_rows, total=len(ordered_rows), desc=f"desc@{scene_id}", leave=False)):
            if not _index_in_ranges(int(row_i), desc_ranges):
                continue
            desc_id = str(row.get("desc_id", "") or "")
            if str(args.desc_id).strip() and desc_id != str(args.desc_id).strip():
                continue
            cur = dict(row)
            cur["_desc_rel"] = scene_desc_rel.get(desc_id, {}) or {}
            out_row = _process_desc_row(
                scene_id=str(scene_id),
                row=cur,
                scene_js=scene_js,
                tracks=tracks,
                frames=frames,
                scan_xyz_raw=scan_xyz_raw,
                src_scene_dir=src_scene_dir,
                out_scene=out_scene,
                args=args,
            )
            rows.append(out_row)
            all_rows.append(out_row)

        rows.sort(key=lambda x: _num_sort_key(x.get("desc_id", "")))
        _write_json(out_scene / "summary.json", {"visit_id": str(scene_id), "rows": rows})


if __name__ == "__main__":
    main()
