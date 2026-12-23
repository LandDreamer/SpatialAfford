from spatialafford.randomness import stable_seed, seed_everything
import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import SAM

_CODE = Path(".")
sys.path.append(str(Path(__file__).resolve().parent))

from spatialafford.data.scenefun3d.data_parser import DataParser

import aggregation_base as export_base
import render_views as sam3_base

def _parse_id_pair_from_name(path: Path):
    stem = str(Path(path).stem)
    parts = stem.split("_", 1)
    if len(parts) != 2:
        return None, None
    scene_id = str(parts[0]).strip()
    desc_id = str(parts[1]).strip()
    if (not scene_id) or (not desc_id):
        return None, None
    return scene_id, desc_id


def _parse_float_list(text: str):
    out = []
    for s in str(text or "").replace(";", ",").split(","):
        s = s.strip()
        if not s:
            continue
        out.append(float(s))
    return out


def _safe_name(text: str, max_len: int = 80) -> str:
    s = str(text or "").strip().replace("/", "_").replace("\\", "_")
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^0-9A-Za-z_\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[: int(max_len)] if int(max_len) > 0 else s


def _np_normalize(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a
    amin = float(np.nanmin(a))
    amax = float(np.nanmax(a))
    if (not np.isfinite(amin)) or (not np.isfinite(amax)) or (amax - amin) <= 1e-12:
        return np.zeros_like(a, dtype=np.float32)
    out = (a - amin) / (amax - amin)
    out = np.where(np.isfinite(out), out, 0.0)
    return out.astype(np.float32, copy=False)


def _decode_rle_mask_1d(enc: str, n: int) -> np.ndarray:
    mask = np.zeros((int(n),), dtype=np.uint8)
    s = str(enc or "").strip()
    if not s:
        return mask
    vals = [int(x) for x in s.split()]
    if len(vals) % 2 != 0:
        vals = vals[:-1]
    for i in range(0, len(vals), 2):
        start = max(1, int(vals[i]))
        length = max(0, int(vals[i + 1]))
        if length <= 0:
            continue
        s0 = start - 1
        e0 = min(int(n), s0 + length)
        if e0 > s0:
            mask[s0:e0] = 1
    return mask


def _load_seed_mask(seed_result_dir: Path, scene_id: str, desc_id: str, scan_n: int, pred_index: int):
    list_path = Path(seed_result_dir) / f"{scene_id}_{desc_id}.txt"
    if not list_path.is_file():
        return None, 0.0

    rows = []
    for line in list_path.read_text().splitlines():
        ss = str(line).strip()
        if not ss:
            continue
        parts = ss.split()
        if len(parts) < 1:
            continue
        rel = parts[0]
        conf = float(parts[1]) if len(parts) >= 2 else 0.0
        rows.append((rel, conf))
    if not rows:
        return None, 0.0

    pred_index = int(np.clip(int(pred_index), 0, len(rows) - 1))
    rel_path, conf = rows[pred_index]
    mask_path = Path(seed_result_dir) / str(rel_path)
    if not mask_path.is_file():
        return None, float(conf)
    mask = _decode_rle_mask_1d(mask_path.read_text(), int(scan_n))
    return mask, float(conf)


def _build_intrinsics(w: int, h: int, fov_deg: float) -> np.ndarray:
    cx = (float(w) - 1.0) * 0.5
    cy = (float(h) - 1.0) * 0.5
    f = 0.5 * float(w) / max(1e-6, math.tan(math.radians(float(fov_deg)) * 0.5))
    K = np.eye(3, dtype=np.float32)
    K[0, 0] = float(f)
    K[1, 1] = float(f)
    K[0, 2] = float(cx)
    K[1, 2] = float(cy)
    return K


def _make_view_pose(target_xyz: np.ndarray, radius: float, az_deg: float, el_deg: float, up_hint: np.ndarray):
    az = math.radians(float(az_deg))
    el = math.radians(float(el_deg))
    dir_world = np.array(
        [
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        ],
        dtype=np.float32,
    )
    eye = np.asarray(target_xyz, np.float32).reshape(3) + float(radius) * dir_world
    return sam3_base._look_at_pose_cam_to_world(eye, np.asarray(target_xyz, np.float32).reshape(3), up_hint)


def _project_seed_bbox(
    seed_xyz: np.ndarray,
    pose: np.ndarray,
    K: np.ndarray,
    w: int,
    h: int,
    pad_frac: float,
    min_side_px: int,
    shrink_frac: float,
):
    uv, cam_xyz = sam3_base._project_world_to_cam_uv_xyz(
        np.asarray(seed_xyz, np.float32),
        np.asarray(pose, np.float32),
        np.asarray(K, np.float32),
    )
    z = cam_xyz[:, 2]
    valid = (z > 1e-6) & (uv[:, 0] >= 0.0) & (uv[:, 0] < float(w)) & (uv[:, 1] >= 0.0) & (uv[:, 1] < float(h))
    if not np.any(valid):
        return None, None

    uvv = uv[valid]
    x1 = float(np.min(uvv[:, 0]))
    y1 = float(np.min(uvv[:, 1]))
    x2 = float(np.max(uvv[:, 0]))
    y2 = float(np.max(uvv[:, 1]))

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = max(float(min_side_px) * 0.5, bw * float(pad_frac))
    pad_y = max(float(min_side_px) * 0.5, bh * float(pad_frac))

    x1 = max(0.0, x1 - pad_x)
    y1 = max(0.0, y1 - pad_y)
    x2 = min(float(w - 1), x2 + pad_x)
    y2 = min(float(h - 1), y2 + pad_y)

    shrink = float(np.clip(float(shrink_frac), 0.0, 0.95))
    if shrink > 0.0:
        bw2 = max(1.0, x2 - x1)
        bh2 = max(1.0, y2 - y1)
        dx = 0.5 * bw2 * shrink
        dy = 0.5 * bh2 * shrink
        x1 = max(0.0, x1 + dx)
        y1 = max(0.0, y1 + dy)
        x2 = min(float(w - 1), x2 - dx)
        y2 = min(float(h - 1), y2 - dy)
    if x2 <= x1 or y2 <= y1:
        return None, None
    return np.array([x1, y1, x2, y2], dtype=np.float32), uvv


def _select_local_points_box(scan_xyz: np.ndarray, seed_xyz: np.ndarray, pad_xyz: float) -> np.ndarray:
    pts = np.asarray(scan_xyz, np.float32)
    seed = np.asarray(seed_xyz, np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or seed.ndim != 2 or seed.shape[1] != 3 or seed.shape[0] == 0:
        return np.zeros((int(pts.shape[0]) if pts.ndim == 2 else 0,), dtype=bool)
    xyz_min = np.min(seed, axis=0) - float(pad_xyz)
    xyz_max = np.max(seed, axis=0) + float(pad_xyz)
    return np.all((pts >= xyz_min[None, :]) & (pts <= xyz_max[None, :]), axis=1)


def _seed_uv_to_mask(seed_uv: np.ndarray, w: int, h: int, dilate_px: int):
    m = np.zeros((int(h), int(w)), dtype=np.uint8)
    if seed_uv is None or len(seed_uv) == 0:
        return m.astype(bool)
    uu = np.clip(np.round(np.asarray(seed_uv)[:, 0]).astype(np.int32), 0, int(w) - 1)
    vv = np.clip(np.round(np.asarray(seed_uv)[:, 1]).astype(np.int32), 0, int(h) - 1)
    m[vv, uu] = 255
    if int(dilate_px) > 0:
        k = 2 * int(dilate_px) + 1
        m = cv2.dilate(m, np.ones((k, k), np.uint8), 1)
    return m > 0


def _seed_uv_center_xy(seed_uv: np.ndarray, w: int, h: int) -> np.ndarray:
    if seed_uv is None:
        return np.array([0.5 * float(w - 1), 0.5 * float(h - 1)], dtype=np.float32)
    uv = np.asarray(seed_uv, np.float32).reshape(-1, 2)
    if uv.size == 0:
        return np.array([0.5 * float(w - 1), 0.5 * float(h - 1)], dtype=np.float32)
    c = np.median(uv, axis=0).astype(np.float32)
    c[0] = float(np.clip(c[0], 0.0, float(w - 1)))
    c[1] = float(np.clip(c[1], 0.0, float(h - 1)))
    return c


def _render_view(local_xyz: np.ndarray, local_rgb01, local_orig_idx: np.ndarray, pose: np.ndarray, K: np.ndarray, a, seed: int):
    backend = str(a.backend)
    if backend == "auto":
        backend = "pytorch3d"
    if backend == "pytorch3d":
        try:
            img, pix2pt = sam3_base._render_pointcloud_pytorch3d_bgr(
                local_xyz,
                local_rgb01,
                pose,
                K,
                int(a.render_w),
                int(a.render_h),
                int(a.max_points),
                int(seed),
                int(a.bg),
                float(a.point_gain),
                float(a.point_radius),
                int(a.points_per_pixel),
                orig_indices=local_orig_idx,
                return_pix2pt=True,
            )
            non_bg = int(np.count_nonzero(np.any(img != int(a.bg), axis=2)))
            if non_bg > 0:
                return img, pix2pt
        except Exception:
            pass
    return sam3_base._render_pointcloud_zbuffer_bgr(
        local_xyz,
        local_rgb01,
        pose,
        K,
        int(a.render_w),
        int(a.render_h),
        int(a.max_points),
        int(seed),
        int(a.bg),
        int(a.render_dilate_px),
        float(a.point_gain),
        orig_indices=local_orig_idx,
        return_pix2pt=True,
    )


def _run_sam_with_prompt(
    sam: SAM,
    img_bgr: np.ndarray,
    prompt_mode: str,
    bbox_xyxy: np.ndarray | None,
    point_xy: np.ndarray | None,
    seed_uv: np.ndarray,
    select_overlap_dilate: int,
    sam_conf: float,
):
    h, w = img_bgr.shape[:2]
    mode = str(prompt_mode or "bbox").strip().lower()
    if mode not in {"bbox", "point"}:
        mode = "bbox"

    if mode == "point":
        if point_xy is None:
            point_xy = _seed_uv_center_xy(seed_uv, int(w), int(h))
        pxy = np.asarray(point_xy, np.float32).reshape(1, 2)
        results = sam(img_bgr, points=pxy, conf=float(sam_conf), verbose=False)
    else:
        if bbox_xyxy is None:
            return None
        bbox_int = [[int(round(v)) for v in np.asarray(bbox_xyxy, np.float32).tolist()]]
        results = sam(img_bgr, bboxes=bbox_int, conf=float(sam_conf), verbose=False)

    r0 = results[0] if results else None
    masks_t = getattr(getattr(r0, "masks", None), "data", None) if r0 is not None else None
    if masks_t is None:
        return None

    masks01 = masks_t.detach().cpu().numpy()
    if masks01.ndim == 4:
        masks01 = masks01[:, 0]
    masks01 = masks01 > 0.5
    if int(masks01.shape[0]) == 0:
        return None

    boxes_t = getattr(getattr(r0, "boxes", None), "data", None) if r0 is not None else None
    fallback_bbox = np.asarray(
        bbox_xyxy if bbox_xyxy is not None else [0.0, 0.0, float(w - 1), float(h - 1)],
        np.float32,
    )
    if boxes_t is not None:
        bd = boxes_t.detach().cpu().numpy()
        boxes = bd[:, :4].astype(np.float32, copy=False) if bd.ndim == 2 and bd.shape[1] >= 4 else np.tile(fallback_bbox[None, :], (int(masks01.shape[0]), 1))
        scores = bd[:, 4].astype(np.float32, copy=False) if bd.ndim == 2 and bd.shape[1] >= 5 else np.ones((int(masks01.shape[0]),), np.float32)
    else:
        boxes = np.tile(fallback_bbox[None, :], (int(masks01.shape[0]), 1))
        scores = np.ones((int(masks01.shape[0]),), np.float32)

    seed_mask = _seed_uv_to_mask(seed_uv, int(w), int(h), int(select_overlap_dilate))
    seed_area = max(1, int(np.count_nonzero(seed_mask)))

    best_i = -1
    best_key = (-1.0, -1.0)
    for i in range(int(masks01.shape[0])):
        overlap = float(np.count_nonzero(masks01[i] & seed_mask)) / float(seed_area)
        score = float(scores[i]) if i < len(scores) else 0.0
        key = (overlap, score)
        if key > best_key:
            best_key = key
            best_i = i

    if best_i < 0:
        return None
    return {
        "mask": masks01[best_i].astype(bool, copy=False),
        "bbox": np.asarray(boxes[best_i], np.float32),
        "score": float(scores[best_i]) if best_i < len(scores) else 0.0,
        "seed_overlap": float(best_key[0]),
    }


def _compute_seed_visibility_by_zbuffer(
    scene_xyz: np.ndarray,
    seed_xyz: np.ndarray,
    pose: np.ndarray,
    K: np.ndarray,
    w: int,
    h: int,
    depth_tol_abs: float = 0.03,
    depth_tol_rel: float = 0.02,
    dilate_px: int = 1,
):
    scene_xyz = np.asarray(scene_xyz, np.float32)
    seed_xyz = np.asarray(seed_xyz, np.float32)

    zbuf = np.full((int(h), int(w)), np.inf, dtype=np.float32)

    uv_scene, cam_scene = sam3_base._project_world_to_cam_uv_xyz(scene_xyz, pose, K)
    zs = cam_scene[:, 2]
    us = np.round(uv_scene[:, 0]).astype(np.int32)
    vs = np.round(uv_scene[:, 1]).astype(np.int32)

    valid_scene = (zs > 1e-6) & (us >= 0) & (us < int(w)) & (vs >= 0) & (vs < int(h))
    us = us[valid_scene]
    vs = vs[valid_scene]
    zs = zs[valid_scene]

    if zs.size > 0:
        flat_idx = vs.astype(np.int64) * int(w) + us.astype(np.int64)
        np.minimum.at(zbuf.reshape(-1), flat_idx, zs.astype(np.float32))

    if int(dilate_px) > 0:
        k = 2 * int(dilate_px) + 1
        ztmp = zbuf.copy()
        ztmp[~np.isfinite(ztmp)] = 1e9
        ztmp = cv2.erode(ztmp, np.ones((k, k), np.uint8), iterations=1)
        ztmp[ztmp >= 1e9] = np.inf
        zbuf = ztmp

    seed_uv, cam_seed = sam3_base._project_world_to_cam_uv_xyz(seed_xyz, pose, K)
    z_seed = cam_seed[:, 2]
    u_seed = np.round(seed_uv[:, 0]).astype(np.int32)
    v_seed = np.round(seed_uv[:, 1]).astype(np.int32)

    onscreen = (z_seed > 1e-6) & (u_seed >= 0) & (u_seed < int(w)) & (v_seed >= 0) & (v_seed < int(h))
    visible_mask = np.zeros((seed_xyz.shape[0],), dtype=bool)
    if np.any(onscreen):
        zz = zbuf[v_seed[onscreen], u_seed[onscreen]]
        tol = np.maximum(float(depth_tol_abs), float(depth_tol_rel) * zz)
        ok = np.isfinite(zz) & (z_seed[onscreen] <= zz + tol)
        visible_mask[onscreen] = ok

    onscreen_count = int(np.count_nonzero(onscreen))
    visible_count = int(np.count_nonzero(visible_mask))
    visible_ratio = float(visible_count) / float(max(1, onscreen_count))

    return {
        "visible_ratio": float(visible_ratio),
        "visible_count": int(visible_count),
        "onscreen_count": int(onscreen_count),
        "seed_uv": seed_uv.astype(np.float32, copy=False),
        "seed_z": z_seed.astype(np.float32, copy=False),
        "seed_onscreen_mask": onscreen,
        "seed_visible_mask": visible_mask,
        "zbuf": zbuf,
    }


def _draw_prompt_overlay(
    img_bgr: np.ndarray,
    prompt_mode: str,
    bbox_xyxy: np.ndarray | None,
    point_xy: np.ndarray | None,
    seed_uv: np.ndarray,
):
    overlay = img_bgr.copy()
    mode = str(prompt_mode or "bbox").strip().lower()
    if mode == "bbox" and bbox_xyxy is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in np.asarray(bbox_xyxy, np.float32).tolist()]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
    if mode == "point":
        if point_xy is None:
            point_xy = _seed_uv_center_xy(seed_uv, overlay.shape[1], overlay.shape[0])
        px = int(np.clip(round(float(point_xy[0])), 0, overlay.shape[1] - 1))
        py = int(np.clip(round(float(point_xy[1])), 0, overlay.shape[0] - 1))
        cv2.circle(overlay, (px, py), 6, (0, 255, 0), 2)
    if seed_uv is not None and len(seed_uv) > 0:
        pts = np.asarray(seed_uv, np.float32)
        step = max(1, int(len(pts) // 1000) if len(pts) > 1000 else 1)
        for pxy in pts[::step]:
            px = int(np.clip(round(float(pxy[0])), 0, overlay.shape[1] - 1))
            py = int(np.clip(round(float(pxy[1])), 0, overlay.shape[0] - 1))
            cv2.circle(overlay, (px, py), 1, (255, 0, 0), -1)
    return overlay


def _draw_mask_overlay(
    img_bgr: np.ndarray,
    sam_mask: np.ndarray | None,
    sam_bbox_xyxy: np.ndarray | None = None,
    color=(0, 0, 255),
    alpha: float = 0.40,
):
    overlay = img_bgr.copy()
    if sam_mask is not None and np.asarray(sam_mask).size:
        yy, xx = np.where(np.asarray(sam_mask) > 0)
        if len(yy) > 0:
            color_arr = np.array(color, dtype=np.float32)
            overlay[yy, xx] = (1.0 - float(alpha)) * overlay[yy, xx].astype(np.float32) + float(alpha) * color_arr
            overlay = overlay.astype(np.uint8, copy=False)
    if sam_bbox_xyxy is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in np.asarray(sam_bbox_xyxy, np.float32).tolist()]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 165, 255), 2)
    return overlay


def _save_view_debug(
    view_dir: Path,
    img_bgr: np.ndarray,
    prompt_overlay: np.ndarray,
    sam_overlay: np.ndarray,
    sam_mask: np.ndarray,
    pix2pt: np.ndarray,
):
    view_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(view_dir / "render.jpg"), img_bgr)
    cv2.imwrite(str(view_dir / "prompt_overlay.jpg"), prompt_overlay)
    cv2.imwrite(str(view_dir / "sam_overlay.jpg"), sam_overlay)
    cv2.imwrite(str(view_dir / "overlay.jpg"), sam_overlay)
    np.save(str(view_dir / "pix2pt.npy"), np.asarray(pix2pt, dtype=np.int32))
    if sam_mask is not None and np.asarray(sam_mask).size:
        cv2.imwrite(str(view_dir / "sam_mask.png"), (np.asarray(sam_mask).astype(np.uint8) * 255))
    return sam_overlay


def _aggregate_predictions(acc: np.ndarray, n_views: int, agg_method: str, threshold: float):
    acc = np.asarray(acc, np.float32).reshape(-1)
    method = str(agg_method or "normalized_vote").strip().lower()
    if method not in {"normalized_vote", "voting", "union", "intersection"}:
        method = "normalized_vote"

    # print(f"agg_method: {method}, threshold: {threshold}")
    if method == "union":
        score_map = (acc > 0).astype(np.float32)
        pred_mask = score_map.astype(np.uint8)
        return pred_mask, score_map, method

    if method == "intersection":
        need = max(1, int(n_views))
        score_map = np.zeros_like(acc, dtype=np.float32) if need <= 0 else np.clip(acc / float(need), 0.0, 1.0)
        pred_mask = (acc >= float(need)).astype(np.uint8)
        return pred_mask, score_map, method

    denom = max(1, int(n_views))
    score_map = np.clip(acc / float(denom), 0.0, 1.0)
    if method == "voting":
        pred_mask = (score_map > float(threshold)).astype(np.uint8)
        return pred_mask, score_map, method

    score_map = _np_normalize(score_map)
    pred_mask = (score_map > float(threshold)).astype(np.uint8)
    return pred_mask, score_map, method


def _finalize_prediction(pred_mask, score_map, seed_idx, seed_conf, keep_seed):
    if keep_seed:
        pred_mask[seed_idx] = 1

    conf = float(score_map[pred_mask > 0].max()) if pred_mask.any() else float(seed_conf)
    # A retained seed with no supporting votes keeps its original confidence.
    if keep_seed and conf == 0.0:
        conf = float(seed_conf)
    return pred_mask, conf


def _load_desc_text_map(p: DataParser, scene_id: str):
    out = {}
    try:
        with open(p.get_data_asset_path("descriptions", str(scene_id)), "r") as f:
            descs = json.load(f).get("descriptions", [])
    except Exception:
        descs = []

    for d in descs:
        if not isinstance(d, dict):
            continue
        did = str(d.get("desc_id") or d.get("annot_id") or "").strip()
        if not did:
            continue
        txt = ""
        for k in ("desc", "description", "text", "caption", "sentence", "utterance"):
            v = d.get(k)
            if isinstance(v, str) and v.strip():
                txt = v.strip()
                break
        out[did] = txt
    return out


def _make_debug_contact_sheet(title: str, view_items: list[tuple[str, np.ndarray]], out_path: Path):
    if not view_items:
        return

    thumb_w = 420
    thumb_h = 420
    label_h = 32
    cols = min(3, max(1, int(math.ceil(math.sqrt(len(view_items))))))
    rows = int(math.ceil(len(view_items) / float(cols)))
    canvas = np.full((rows * (thumb_h + label_h), cols * thumb_w, 3), 255, dtype=np.uint8)

    for i, (name, img) in enumerate(view_items):
        rr = i // cols
        cc = i % cols
        y0 = rr * (thumb_h + label_h)
        x0 = cc * thumb_w
        if img is None or img.size == 0:
            tile = np.full((thumb_h, thumb_w, 3), 240, dtype=np.uint8)
        else:
            ih, iw = img.shape[:2]
            scale = min(float(thumb_w) / max(1, iw), float(thumb_h) / max(1, ih))
            nw = max(1, int(round(iw * scale)))
            nh = max(1, int(round(ih * scale)))
            tile = np.full((thumb_h, thumb_w, 3), 245, dtype=np.uint8)
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            oy = (thumb_h - nh) // 2
            ox = (thumb_w - nw) // 2
            tile[oy : oy + nh, ox : ox + nw] = resized
        canvas[y0 : y0 + thumb_h, x0 : x0 + thumb_w] = tile
        cv2.putText(
            canvas,
            str(name),
            (x0 + 8, y0 + thumb_h + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        str(title),
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _iter_seed_tasks(seed_result_dir: Path, visit_ids: set[str], desc_filter: str):
    for pp in sorted(Path(seed_result_dir).glob("*.txt")):
        if pp.parent.name == "predicted_masks":
            continue
        scene_id, desc_id = _parse_id_pair_from_name(pp)
        if scene_id is None:
            continue
        if visit_ids and scene_id not in visit_ids:
            continue
        if str(desc_filter).strip() and str(desc_id) != str(desc_filter).strip():
            continue
        yield scene_id, desc_id


def main():
    seed_everything(include_torch=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_result_dir", required=True, help="Existing lift result dir that contains scene_desc txt and predicted_masks/")
    ap.add_argument("--data_root", default=".")
    ap.add_argument("--save_dir", required=True, help="Output eval txt dir for refined 3D masks")
    ap.add_argument("--debug_dir", default="", help="Optional dir to save rendered views and per-view debug artifacts")
    ap.add_argument("--visit_ids", default="")
    ap.add_argument("--desc_id", default="")
    ap.add_argument("--max_descs", type=int, default=0)
    ap.add_argument("--seed_pred_index", type=int, default=0)

    ap.add_argument("--sam_ckpt", default=".")
    ap.add_argument("--sam_bbox_conf", type=float, default=0.0)
    ap.add_argument("--prompt_mode", default="bbox", choices=["bbox", "point"])

    ap.add_argument("--render_w", type=int, default=768)
    ap.add_argument("--render_h", type=int, default=768)
    ap.add_argument("--render_fov_deg", type=float, default=65.0)
    ap.add_argument("--backend", default="numpy", choices=["auto", "numpy", "pytorch3d"])
    ap.add_argument("--max_points", type=int, default=0)
    ap.add_argument("--bg", type=int, default=255)
    ap.add_argument("--point_gain", type=float, default=1.0)
    ap.add_argument("--point_radius", type=float, default=0.008)
    ap.add_argument("--points_per_pixel", type=int, default=12)
    ap.add_argument("--render_dilate_px", type=int, default=1)

    ap.add_argument("--num_azimuths", type=int, default=3)
    ap.add_argument("--elevations_deg", default="0,20,-20")
    ap.add_argument("--view_radius_scale", type=float, default=6.0)
    ap.add_argument("--context_radius_scale", type=float, default=5.0)
    ap.add_argument("--min_context_radius", type=float, default=0.25)
    ap.add_argument("--max_context_radius", type=float, default=3.5)
    ap.add_argument("--min_view_radius", type=float, default=0.35)
    ap.add_argument("--max_view_radius", type=float, default=6.5)

    ap.add_argument("--bbox_pad_frac", type=float, default=0.00)
    ap.add_argument("--bbox_min_side_px", type=int, default=0)
    ap.add_argument("--bbox_shrink_frac", type=float, default=0.00)
    ap.add_argument("--max_bbox_area_frac", type=float, default=0.75)
    ap.add_argument("--min_visible_seed_points", type=int, default=30)
    ap.add_argument("--seed_uv_dilate_px", type=int, default=5)
    ap.add_argument("--min_view_lift_points", type=int, default=20)
    ap.add_argument("--enable_seed_visibility_check", dest="enable_seed_visibility_check", action="store_true")
    ap.add_argument("--disable_seed_visibility_check", dest="enable_seed_visibility_check", action="store_false")
    ap.set_defaults(enable_seed_visibility_check=True)
    ap.add_argument("--min_seed_visible_ratio", type=float, default=0.30)
    ap.add_argument("--min_seed_visible_count", type=int, default=30)
    ap.add_argument("--visibility_depth_tol_abs", type=float, default=0.01)
    ap.add_argument("--visibility_depth_tol_rel", type=float, default=0.01)
    ap.add_argument("--visibility_dilate_px", type=int, default=1)

    ap.add_argument("--agg_method", default="normalized_vote", choices=["normalized_vote", "voting", "union", "intersection"])
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--union_render_agg_with_seed", dest="union_render_agg_with_seed", action="store_true")
    ap.add_argument("--no_union_render_agg_with_seed", dest="union_render_agg_with_seed", action="store_false")
    ap.add_argument("--keep_seed", dest="union_render_agg_with_seed", action="store_true")
    ap.add_argument("--no_keep_seed", dest="union_render_agg_with_seed", action="store_false")
    ap.set_defaults(union_render_agg_with_seed=False)

    ap.add_argument("--overwrite", dest="overwrite", action="store_true")
    ap.add_argument("--no_overwrite", dest="overwrite", action="store_false")
    ap.set_defaults(overwrite=True)
    a = ap.parse_args()

    seed_result_dir = Path(a.seed_result_dir)
    save_dir = Path(a.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = save_dir / "predicted_masks"
    pred_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = Path(a.debug_dir) if str(a.debug_dir).strip() else None

    visit_ids = {s.strip() for s in str(a.visit_ids).split(",") if s.strip()}
    tasks = list(_iter_seed_tasks(seed_result_dir, visit_ids, str(a.desc_id)))
    if int(a.max_descs) > 0:
        tasks = tasks[: int(a.max_descs)]

    p = DataParser(a.data_root)
    sam = SAM(str(a.sam_ckpt))
    try:
        sam.overrides["verbose"] = False
    except Exception:
        pass
    K = _build_intrinsics(int(a.render_w), int(a.render_h), float(a.render_fov_deg))
    elevs = _parse_float_list(str(a.elevations_deg))
    if not elevs:
        elevs = [0.0, 20.0]

    scan_cache = {}
    color_cache = {}
    desc_text_cache = {}

    for scene_id, desc_id in tqdm(tasks, total=len(tasks), desc="refine_sam", unit="desc"):
        out_list_txt = save_dir / f"{scene_id}_{desc_id}.txt"
        if out_list_txt.exists() and (not bool(a.overwrite)):
            continue

        if scene_id not in scan_cache:
            scan_xyz_raw, scan_rgb01 = sam3_base._load_scan_xyz_rgb01(p, str(scene_id))
            scan_cache[scene_id] = np.asarray(scan_xyz_raw, np.float32)
            color_cache[scene_id] = None if scan_rgb01 is None else np.asarray(scan_rgb01, np.float32)
            desc_text_cache[scene_id] = _load_desc_text_map(p, str(scene_id))

        scan_xyz = np.asarray(scan_cache[scene_id], np.float32)
        scan_rgb01 = color_cache[scene_id]
        scan_n = int(scan_xyz.shape[0])
        desc_text = str((desc_text_cache.get(scene_id) or {}).get(str(desc_id), "") or "").strip()

        seed_mask, seed_conf = _load_seed_mask(seed_result_dir, scene_id, desc_id, scan_n, int(a.seed_pred_index))
        if seed_mask is None:
            continue

        seed_idx = np.flatnonzero(np.asarray(seed_mask, np.uint8) > 0)
        if seed_idx.size == 0:
            export_base._write_pred_files(save_dir, pred_dir, scene_id, desc_id, [np.zeros((scan_n,), np.uint8)], [0.0], bool(a.overwrite))
            continue

        seed_xyz = scan_xyz[seed_idx]
        target = np.median(seed_xyz, axis=0).astype(np.float32)
        dist_seed = np.linalg.norm(seed_xyz - target[None, :], axis=1)
        seed_radius = float(np.percentile(dist_seed, 85)) if dist_seed.size else 0.05
        seed_radius = max(seed_radius, 0.05)
        context_radius = float(np.clip(seed_radius * float(a.context_radius_scale), float(a.min_context_radius), float(a.max_context_radius)))
        view_radius = float(np.clip(seed_radius * float(a.view_radius_scale), float(a.min_view_radius), float(a.max_view_radius)))
        view_radius = max(view_radius, context_radius * 0.9)

        local_mask = _select_local_points_box(scan_xyz, seed_xyz, float(context_radius))
        local_mask[seed_idx] = True
        local_idx = np.flatnonzero(local_mask)
        local_xyz = scan_xyz[local_idx]
        local_rgb01 = None if scan_rgb01 is None else scan_rgb01[local_idx]

        acc = np.zeros((scan_n,), dtype=np.float32)
        n_views = 0

        accepted_views = []
        debug_views = []
        up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        azimuths = np.linspace(0.0, 360.0, num=max(1, int(a.num_azimuths)), endpoint=False)

        for el_deg in elevs:
            for az_deg in azimuths:
                view_name = f"az{int(round(float(az_deg))):03d}_el{int(round(float(el_deg))):+03d}"
                pose = _make_view_pose(target, float(view_radius), float(az_deg), float(el_deg), up_hint)
                vis_info = _compute_seed_visibility_by_zbuffer(
                    scene_xyz=local_xyz,
                    seed_xyz=seed_xyz,
                    pose=pose,
                    K=K,
                    w=int(a.render_w),
                    h=int(a.render_h),
                    depth_tol_abs=float(a.visibility_depth_tol_abs),
                    depth_tol_rel=float(a.visibility_depth_tol_rel),
                    dilate_px=int(a.visibility_dilate_px),
                )
                visible_seed_xyz = seed_xyz[np.asarray(vis_info["seed_visible_mask"], dtype=bool)]
                if int(visible_seed_xyz.shape[0]) <= 0:
                    continue

                bbox_xyxy, seed_uv = _project_seed_bbox(
                    visible_seed_xyz,
                    pose,
                    K,
                    int(a.render_w),
                    int(a.render_h),
                    float(a.bbox_pad_frac),
                    int(a.bbox_min_side_px),
                    float(a.bbox_shrink_frac),
                )
                if bbox_xyxy is None or seed_uv is None or int(seed_uv.shape[0]) < int(a.min_visible_seed_points):
                    continue

                if bool(a.enable_seed_visibility_check):
                    if int(vis_info["visible_count"]) < int(a.min_seed_visible_count):
                        continue
                    if float(vis_info["visible_ratio"]) < float(a.min_seed_visible_ratio):
                        continue

                point_xy = _seed_uv_center_xy(seed_uv, int(a.render_w), int(a.render_h))

                area_frac = float((bbox_xyxy[2] - bbox_xyxy[0]) * (bbox_xyxy[3] - bbox_xyxy[1])) / float(int(a.render_w) * int(a.render_h))
                if area_frac > float(a.max_bbox_area_frac):
                    continue

                seed = stable_seed(str(scene_id), str(desc_id), view_name, "refine")
                img_bgr, pix2pt = _render_view(local_xyz, local_rgb01, local_idx.astype(np.int32), pose, K, a, int(seed))
                sam_best = _run_sam_with_prompt(
                    sam,
                    img_bgr,
                    str(a.prompt_mode),
                    bbox_xyxy,
                    point_xy,
                    seed_uv,
                    int(a.seed_uv_dilate_px),
                    float(a.sam_bbox_conf),
                )
                if sam_best is None:
                    continue

                mask_bool = np.asarray(sam_best["mask"], dtype=bool)
                hit = np.asarray(pix2pt, np.int32).reshape(-1)[mask_bool.reshape(-1)]
                hit = hit[hit >= 0]
                if hit.size == 0:
                    continue
                hit = np.unique(hit.astype(np.int64, copy=False))
                hit = hit[(hit >= 0) & (hit < int(scan_n))]
                if hit.size < int(a.min_view_lift_points):
                    continue

                acc[hit] += 1.0
                n_views += 1

                accepted_views.append(
                    {
                        "view_name": view_name,
                        "az_deg": float(az_deg),
                        "el_deg": float(el_deg),
                        "prompt_mode": str(a.prompt_mode),
                        "prompt_point_xy": [float(point_xy[0]), float(point_xy[1])],
                        "visible_seed_points": int(seed_uv.shape[0]),
                        "bbox_xyxy": [float(x) for x in bbox_xyxy.tolist()],
                        "bbox_shrink_frac": float(a.bbox_shrink_frac),
                        "sam_bbox_xyxy": [float(x) for x in np.asarray(sam_best["bbox"], np.float32).tolist()],
                        "bbox_area_frac": float(area_frac),
                        "sam_score": float(sam_best["score"]),
                        "seed_overlap": float(sam_best["seed_overlap"]),
                        "seed_visible_ratio": float(vis_info["visible_ratio"]),
                        "seed_visible_count": int(vis_info["visible_count"]),
                        "seed_onscreen_count": int(vis_info["onscreen_count"]),
                        "lift_points": int(hit.size),
                        "view_contrib": 1.0,
                    }
                )

                if debug_dir is not None:
                    desc_dir_name = f"{desc_id}_{_safe_name(desc_text, 80)}" if desc_text else str(desc_id)
                    view_dir = debug_dir / str(scene_id) / str(desc_dir_name) / str(view_name)
                    prompt_overlay = _draw_prompt_overlay(
                        img_bgr,
                        str(a.prompt_mode),
                        bbox_xyxy,
                        point_xy,
                        seed_uv,
                    )
                    sam_overlay = _draw_mask_overlay(
                        prompt_overlay,
                        mask_bool,
                        np.asarray(sam_best["bbox"], np.float32),
                        color=(0, 0, 255),
                        alpha=0.38,
                    )
                    overlay = _save_view_debug(
                        view_dir,
                        img_bgr,
                        prompt_overlay,
                        sam_overlay,
                        mask_bool,
                        pix2pt,
                    )
                    debug_views.append((str(view_name), overlay))

        pred_mask, p_f, agg_method = _aggregate_predictions(acc, int(n_views), str(a.agg_method), float(a.threshold))
        pred_mask, conf = _finalize_prediction(
            pred_mask, p_f, seed_idx, seed_conf, a.union_render_agg_with_seed
        )
        export_base._write_pred_files(save_dir, pred_dir, scene_id, desc_id, [pred_mask], [conf], bool(a.overwrite))

        if debug_dir is not None:
            desc_dir_name = f"{desc_id}_{_safe_name(desc_text, 80)}" if desc_text else str(desc_id)
            desc_dir = debug_dir / str(scene_id) / str(desc_dir_name)
            desc_dir.mkdir(parents=True, exist_ok=True)
            summary = {
                "scene_id": str(scene_id),
                "desc_id": str(desc_id),
                "desc_text": str(desc_text),
                "seed_points": int(seed_idx.size),
                "seed_conf": float(seed_conf),
                "seed_radius": float(seed_radius),
                "context_radius": float(context_radius),
                "view_radius": float(view_radius),
                "local_points": int(local_idx.size),
                "n_views": int(n_views),
                "accepted_views": accepted_views,
                "accepted_view_count": int(len(accepted_views)),
                "final_points": int(np.count_nonzero(pred_mask)),
                "threshold": float(a.threshold),
                "agg_method": str(agg_method),
                "union_render_agg_with_seed": bool(a.union_render_agg_with_seed),
                "prompt_mode": str(a.prompt_mode),
                "seed_visibility_check": {
                    "enabled": bool(a.enable_seed_visibility_check),
                    "min_seed_visible_ratio": float(a.min_seed_visible_ratio),
                    "min_seed_visible_count": int(a.min_seed_visible_count),
                    "visibility_depth_tol_abs": float(a.visibility_depth_tol_abs),
                    "visibility_depth_tol_rel": float(a.visibility_depth_tol_rel),
                    "visibility_dilate_px": int(a.visibility_dilate_px),
                },
            }
            (desc_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            _make_debug_contact_sheet(
                f"{scene_id} / {desc_id} / {desc_text}",
                debug_views,
                desc_dir / "merged_views.jpg",
            )

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
