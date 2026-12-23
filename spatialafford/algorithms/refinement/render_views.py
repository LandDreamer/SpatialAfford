from spatialafford.randomness import stable_seed, seed_everything
import argparse
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import tqdm
from pycocotools import mask as mask_utils

from ultralytics.models.sam import SAM3SemanticPredictor
from segment_anything.utils.amg import coco_encode_rle, mask_to_rle_pytorch

_CODE = Path(".")

from spatialafford.data.scenefun3d.data_parser import DataParser


def _safe(s: str, n: int = 80):
    s = "".join([c if c.isalnum() or c in "-_" else "_" for c in str(s or "")])
    return s[: int(n)]


def _suffix_out_name(out_name: str, suffix: str):
    stem, ext = os.path.splitext(str(out_name))
    ext = ext if ext else ".jpg"
    return f"{stem}_{suffix}{ext}"


def _pix2pt_out_path(image_path: Path):
    image_path = Path(image_path)
    return image_path.with_name(f"{image_path.stem}_pix2pt.npy")


def _get_nearest_key(keys, t: str):
    try:
        tv = float(t)
    except Exception:
        return None

    best_k = None
    best_d = None
    for k in list(keys or []):
        try:
            kv = float(k)
        except Exception:
            continue
        d = abs(kv - tv)
        if best_d is None or d < best_d:
            best_d = d
            best_k = k
    return best_k


def _guess_k_asset(best: dict):
    rgbp = str(best.get("rgb_path") or best.get("image_path") or "")
    if "lowres_wide" in rgbp or "/lowres_" in rgbp:
        return "lowres_wide_intrinsics"
    return "hires_wide_intrinsics"


def _guess_t_from_path(path: str) -> str:
    stem = Path(str(path)).stem
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", stem)
    return str(nums[-1]) if nums else ""


def _guess_video_id_from_path(visit_id: str, path: str) -> str:
    p = Path(str(path))
    parts = list(p.parts)
    for i, part in enumerate(parts):
        if str(part) == str(visit_id) and i + 1 < len(parts):
            return str(parts[i + 1])

    parent = p.parent
    if parent.name in {
        "hires_wide",
        "lowres_wide",
        "hires_depth",
        "lowres_depth",
        "hires_wide_intrinsics",
        "lowres_wide_intrinsics",
    }:
        try:
            return str(parent.parent.name)
        except Exception:
            return ""

    try:
        if parent.parent.name == str(visit_id):
            return str(parent.name)
    except Exception:
        pass

    return ""


def _fill_best_camera_info(p: DataParser, visit_id: str, best: dict, intr_cache: dict, pose_cache: dict):
    if not isinstance(best, dict):
        return

    video_id = str(best.get("video_id") or "").strip()
    t = str(best.get("t") or "").strip()

    if not t:
        for k in ("frame_id", "frame", "timestamp", "time"):
            v = best.get(k)
            if v is not None and str(v).strip():
                t = str(v).strip()
                best["t"] = t
                break

    if not video_id:
        for k in ("rgb_path", "image_path"):
            pp = str(best.get(k) or "")
            if pp.strip():
                video_id = _guess_video_id_from_path(str(visit_id), pp)
                if video_id:
                    best["video_id"] = str(video_id)
                    break

    if not t:
        for k in ("rgb_path", "image_path"):
            pp = str(best.get(k) or "")
            if pp.strip():
                t = _guess_t_from_path(pp)
                if t:
                    best["t"] = t
                    break

    if not video_id or not t:
        return

    if not best.get("k_path"):
        primary = _guess_k_asset(best)
        candidates = [primary]
        other = "lowres_wide_intrinsics" if primary == "hires_wide_intrinsics" else "hires_wide_intrinsics"
        candidates.append(other)

        for k_asset in candidates:
            ikey = (str(visit_id), str(video_id), str(k_asset))
            ks = intr_cache.get(ikey)
            if ks is None:
                try:
                    ks = p.get_camera_intrinsics(str(visit_id), str(video_id), str(k_asset))
                except Exception:
                    ks = {}
                intr_cache[ikey] = ks

            if isinstance(ks, dict) and ks:
                kp = ks.get(t)
                if not kp:
                    nk = _get_nearest_key(list(ks.keys()), t)
                    if nk is not None:
                        kp = ks.get(nk)
                if kp:
                    best["k_path"] = str(kp)
                    break

    if best.get("pose") is None:
        for pose_source in ["colmap", "arkit"]:
            pkey = (str(visit_id), str(video_id), str(pose_source))
            poses = pose_cache.get(pkey)
            if poses is None:
                try:
                    poses = p.get_camera_trajectory(str(visit_id), str(video_id), pose_source=str(pose_source))
                except Exception:
                    poses = None
                pose_cache[pkey] = poses

            if not isinstance(poses, dict) or (not poses):
                continue

            try:
                pose0 = p.get_nearest_pose(t, poses)
            except Exception:
                pose0 = None
            if pose0 is not None:
                best["pose"] = np.asarray(pose0, np.float32).reshape(4, 4).tolist()
                break


def _atomic_npz(path: Path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **kwargs)
    os.replace(tmp, path)


def _apply_transform(xyz: np.ndarray, T: np.ndarray) -> np.ndarray:
    xyz_h = np.concatenate([xyz, np.ones((xyz.shape[0], 1), np.float32)], 1)
    xyz_t = xyz_h @ T.T
    w = xyz_t[:, 3:4]
    w[w == 0] = 1
    return (xyz_t[:, :3] / w).astype(np.float32)


def _project_world_to_cam_uv_xyz(world_xyz: np.ndarray, cam_to_world: np.ndarray, K: np.ndarray):
    world_to_cam = np.linalg.pinv(cam_to_world)
    pts_h = np.concatenate([world_xyz, np.ones((world_xyz.shape[0], 1), dtype=np.float32)], axis=1)
    cam = (world_to_cam @ pts_h.T).T[:, :3]
    uvw = (K @ cam.T).T
    uv = uvw[:, :2] / uvw[:, 2:3]
    return uv.astype(np.float32, copy=False), cam.astype(np.float32, copy=False)


def _scale_intrinsics(K: np.ndarray, sx: float, sy: float):
    K = np.asarray(K, dtype=np.float32).copy()
    K[0, 0] *= float(sx)
    K[1, 1] *= float(sy)
    K[0, 2] *= float(sx)
    K[1, 2] *= float(sy)
    return K


def _count_visible(sample_xyz: np.ndarray, pose: np.ndarray, K: np.ndarray, w: int, h: int) -> int:
    uv, cam_xyz = _project_world_to_cam_uv_xyz(sample_xyz, pose.astype(np.float32, copy=False), K.astype(np.float32, copy=False))
    z = cam_xyz[:, 2]
    m = (z > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] < float(w)) & (uv[:, 1] >= 0) & (uv[:, 1] < float(h))
    return int(np.count_nonzero(m))


def _pick_scan_xyz_by_mode(p: DataParser, visit_id: str, video_id: str, scan_xyz_raw: np.ndarray, scan_mode: str, pose: np.ndarray, K: np.ndarray, w: int, h: int):
    scan_mode = str(scan_mode)
    if scan_mode == "raw":
        return scan_xyz_raw
    T = p.get_transform(str(visit_id), str(video_id)).astype(np.float32)
    scan_xyz_trans = _apply_transform(scan_xyz_raw, T)
    if scan_mode == "transformed":
        return scan_xyz_trans
    n = int(scan_xyz_raw.shape[0])
    m = min(20000, n)
    idx = np.random.default_rng(stable_seed(str(visit_id), str(video_id), "render_auto")).choice(n, size=m, replace=False)
    c_raw = _count_visible(scan_xyz_raw[idx], np.asarray(pose, np.float32), np.asarray(K, np.float32), int(w), int(h))
    c_tr = _count_visible(scan_xyz_trans[idx], np.asarray(pose, np.float32), np.asarray(K, np.float32), int(w), int(h))
    return scan_xyz_trans if c_tr >= c_raw else scan_xyz_raw


def _render_pointcloud_zbuffer_bgr(
    world_xyz: np.ndarray,
    rgb01,
    pose: np.ndarray,
    K: np.ndarray,
    w: int,
    h: int,
    max_points: int,
    seed: int,
    bg: int,
    dilate_px: int,
    point_gain: float,
    orig_indices=None,
    return_pix2pt: bool = False,
):
    world_xyz = np.asarray(world_xyz, dtype=np.float32)
    n = int(world_xyz.shape[0])

    if orig_indices is None:
        orig_indices = np.arange(n, dtype=np.int32)
    else:
        orig_indices = np.asarray(orig_indices, dtype=np.int32).reshape(-1)
        if int(orig_indices.shape[0]) != n:
            orig_indices = np.arange(n, dtype=np.int32)

    if max_points > 0 and n > int(max_points):
        rng = np.random.default_rng(int(seed) % (2**32))
        sel = rng.choice(n, size=int(max_points), replace=False)
        world_xyz = world_xyz[sel]
        orig_indices = orig_indices[sel]
        if rgb01 is not None and int(getattr(rgb01, "shape", [0])[0]) == n:
            rgb01 = rgb01[sel]

    uv, cam_xyz = _project_world_to_cam_uv_xyz(world_xyz, np.asarray(pose, np.float32), np.asarray(K, np.float32))
    z = cam_xyz[:, 2]
    u = np.floor(uv[:, 0] + 0.5).astype(np.int32)
    v = np.floor(uv[:, 1] + 0.5).astype(np.int32)
    m = (z > 1e-6) & (u >= 0) & (u < int(w)) & (v >= 0) & (v < int(h))

    img = np.full((int(h), int(w), 3), int(bg), np.uint8)
    pix2pt = np.full((int(h), int(w)), -1, np.int32) if bool(return_pix2pt) else None

    if not np.any(m):
        return (img, pix2pt) if bool(return_pix2pt) else img

    u = u[m]
    v = v[m]
    z = z[m].astype(np.float32, copy=False)
    orig_idx_vis = orig_indices[m]

    if rgb01 is None or np.asarray(rgb01).size == 0 or int(np.asarray(rgb01).shape[0]) != int(world_xyz.shape[0]):
        rgb_u8 = None
    else:
        rgb_u8 = (np.clip(np.asarray(rgb01)[m], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    idx = v.astype(np.int64) * int(w) + u.astype(np.int64)
    order = np.lexsort((z, idx))
    idx_s = idx[order]
    keep = np.concatenate([np.array([True]), idx_s[1:] != idx_s[:-1]])
    pick = order[keep]

    if rgb_u8 is None:
        z0 = z[pick]
        z0 = np.clip(z0, 0.1, 20.0)
        g0 = (1.0 - (z0 - z0.min()) / max(1e-6, (z0.max() - z0.min())))
        c = (np.clip(g0, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        img[v[pick], u[pick], :] = c[:, None]
    else:
        img[v[pick], u[pick], 0] = rgb_u8[pick, 2]
        img[v[pick], u[pick], 1] = rgb_u8[pick, 1]
        img[v[pick], u[pick], 2] = rgb_u8[pick, 0]

    if pix2pt is not None:
        pix2pt[v[pick], u[pick]] = orig_idx_vis[pick].astype(np.int32, copy=False)

    if int(dilate_px) > 0:
        k = 2 * int(dilate_px) + 1
        kernel = np.ones((k, k), np.uint8)
        m0 = np.zeros((int(h), int(w)), np.uint8)
        m0[v[pick], u[pick]] = 255
        md = cv2.dilate(m0, kernel, 1)
        cimg = np.zeros_like(img)
        cimg[v[pick], u[pick]] = img[v[pick], u[pick]]
        for ch in range(3):
            cimg[:, :, ch] = cv2.dilate(cimg[:, :, ch], kernel, 1)
        img[md > 0] = cimg[md > 0]

    gg = float(point_gain)
    if gg != 1.0:
        img = np.clip(img.astype(np.float32) * gg, 0.0, 255.0).astype(np.uint8)

    return (img, pix2pt) if bool(return_pix2pt) else img


def _render_pointcloud_pytorch3d_bgr(
    world_xyz: np.ndarray,
    rgb01,
    pose: np.ndarray,
    K: np.ndarray,
    w: int,
    h: int,
    max_points: int,
    seed: int,
    bg: int,
    point_gain: float,
    point_radius: float,
    points_per_pixel: int,
    orig_indices=None,
    return_pix2pt: bool = False,
):
    try:
        from pytorch3d.structures import Pointclouds
        from pytorch3d.renderer import (
            AlphaCompositor,
            FoVPerspectiveCameras,
            PointsRasterizationSettings,
            PointsRasterizer,
            PointsRenderer,
            look_at_view_transform,
        )
    except Exception as e:
        raise RuntimeError(f"pytorch3d backend requested but import failed: {e}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    xyz = np.asarray(world_xyz, np.float32)
    n = int(xyz.shape[0])

    if orig_indices is None:
        orig_indices = np.arange(n, dtype=np.int32)
    else:
        orig_indices = np.asarray(orig_indices, dtype=np.int32).reshape(-1)
        if int(orig_indices.shape[0]) != n:
            orig_indices = np.arange(n, dtype=np.int32)

    if max_points > 0 and n > int(max_points):
        rng = np.random.default_rng(int(seed) % (2**32))
        sel = rng.choice(n, size=int(max_points), replace=False)
        xyz = xyz[sel]
        orig_indices = orig_indices[sel]
        if rgb01 is not None and int(np.asarray(rgb01).shape[0]) == n:
            rgb01 = np.asarray(rgb01)[sel]

    if rgb01 is None or np.asarray(rgb01).size == 0:
        feats = np.full((xyz.shape[0], 3), 0.75, np.float32)
    else:
        feats = np.clip(np.asarray(rgb01, np.float32), 0.0, 1.0)
        if feats.shape[0] != xyz.shape[0]:
            feats = np.full((xyz.shape[0], 3), 0.75, np.float32)

    pts = torch.from_numpy(xyz).to(device)
    feats_t = torch.from_numpy(feats).to(device)
    pc = Pointclouds(points=[pts], features=[feats_t])

    cam_to_world = np.asarray(pose, np.float32).reshape(4, 4)
    eye = cam_to_world[:3, 3].astype(np.float32)
    Rcw = cam_to_world[:3, :3].astype(np.float32)

    forward_world = (Rcw @ np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32)
    up_world = (Rcw @ np.array([0.0, -1.0, 0.0], np.float32)).astype(np.float32)
    at = (eye + forward_world).astype(np.float32)

    eye_t = torch.from_numpy(eye).to(device).view(1, 3)
    at_t = torch.from_numpy(at).to(device).view(1, 3)
    up_t = torch.from_numpy(up_world).to(device).view(1, 3)

    R, T = look_at_view_transform(eye=eye_t, at=at_t, up=(up_t[0].tolist(),))

    K33 = np.asarray(K, np.float32).reshape(3, 3)
    fy = float(K33[1, 1])
    if fy <= 1e-6:
        fov_y = 60.0
    else:
        fov_y = 2.0 * float(np.degrees(np.arctan((float(h) * 0.5) / fy)))
        fov_y = float(np.clip(fov_y, 20.0, 120.0))

    cameras = FoVPerspectiveCameras(device=device, R=R, T=T, fov=float(fov_y), znear=0.01, zfar=1000.0)

    raster_settings = PointsRasterizationSettings(
        image_size=(int(h), int(w)),
        radius=float(point_radius),
        points_per_pixel=int(points_per_pixel),
    )
    rasterizer = PointsRasterizer(cameras=cameras, raster_settings=raster_settings)
    renderer = PointsRenderer(
        rasterizer=rasterizer,
        compositor=AlphaCompositor(background_color=float(bg) / 255.0),
    )

    img01 = renderer(pc)[0, ..., :3].detach().cpu().numpy()
    img = (np.clip(img01, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    pix2pt = None
    if bool(return_pix2pt):
        frags = rasterizer(pc)
        idx = frags.idx[0].detach().cpu().numpy()
        zbuf = frags.zbuf[0].detach().cpu().numpy()
        valid = idx >= 0
        if valid.ndim == 3 and valid.shape[-1] > 0 and np.any(valid):
            z = np.where(valid, zbuf, np.inf)
            kmin = np.argmin(z, axis=-1)
            hh, ww = int(z.shape[0]), int(z.shape[1])
            rr = np.arange(hh, dtype=np.int64)[:, None]
            cc = np.arange(ww, dtype=np.int64)[None, :]
            best = idx[rr, cc, kmin]
            anyv = np.any(valid, axis=-1)
            pix2pt = np.full((hh, ww), -1, np.int32)
            best = best.astype(np.int64, copy=False)
            ok = anyv & (best >= 0) & (best < int(orig_indices.shape[0]))
            pix2pt[ok] = orig_indices[best[ok]].astype(np.int32, copy=False)
        else:
            pix2pt = np.full((int(h), int(w)), -1, np.int32)

    gg = float(point_gain)
    if gg != 1.0:
        img = np.clip(img.astype(np.float32) * gg, 0.0, 255.0).astype(np.uint8)

    img = img[:, :, ::-1]
    return (img, pix2pt) if bool(return_pix2pt) else img


def _estimate_visible_median_depth(world_xyz: np.ndarray, pose: np.ndarray, K: np.ndarray, w: int, h: int, sample_n: int, seed: int):
    xyz = np.asarray(world_xyz, np.float32)
    n = int(xyz.shape[0])
    if n == 0:
        return 1.0
    if int(sample_n) > 0 and n > int(sample_n):
        rng = np.random.default_rng(int(seed) % (2**32))
        sel = rng.choice(n, size=int(sample_n), replace=False)
        xyz = xyz[sel]

    uv, cam_xyz = _project_world_to_cam_uv_xyz(xyz, np.asarray(pose, np.float32), np.asarray(K, np.float32))
    z = cam_xyz[:, 2]
    m = (z > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] < float(w)) & (uv[:, 1] >= 0) & (uv[:, 1] < float(h))
    if not np.any(m):
        return 1.0
    z_med = float(np.median(z[m]))
    if not np.isfinite(z_med) or z_med <= 1e-6:
        return 1.0
    return z_med


def _look_at_pose_cam_to_world(eye: np.ndarray, target: np.ndarray, up_world_hint: np.ndarray):
    eye = np.asarray(eye, np.float32).reshape(3)
    target = np.asarray(target, np.float32).reshape(3)
    up = np.asarray(up_world_hint, np.float32).reshape(3)

    z = target - eye
    nz = float(np.linalg.norm(z))
    if nz < 1e-6:
        z = np.array([0.0, 0.0, 1.0], np.float32)
        nz = 1.0
    z = z / nz

    nu = float(np.linalg.norm(up))
    if nu < 1e-6:
        up = np.array([0.0, 1.0, 0.0], np.float32)
        nu = 1.0
    up = up / nu

    x = np.cross(up, z)
    nx = float(np.linalg.norm(x))
    if nx < 1e-6:
        x = np.cross(np.array([0.0, 1.0, 0.0], np.float32), z)
        nx = float(np.linalg.norm(x))
        if nx < 1e-6:
            x = np.array([1.0, 0.0, 0.0], np.float32)
            nx = 1.0
    x = x / nx

    y_up = np.cross(z, x)
    y_down = (-y_up).astype(np.float32)

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = np.stack([x, y_down, z], axis=1)
    pose[:3, 3] = eye
    return pose


def _pose_from_pose_and_target(cam_to_world_44: np.ndarray, target_xyz: np.ndarray, dist_scale: float):
    cam_to_world_44 = np.asarray(cam_to_world_44, np.float32).reshape(4, 4)
    target = np.asarray(target_xyz, np.float32).reshape(3)

    eye = cam_to_world_44[:3, 3].astype(np.float32)
    Rcw = cam_to_world_44[:3, :3].astype(np.float32)
    up_world = (Rcw @ np.array([0.0, -1.0, 0.0], dtype=np.float32)).astype(np.float32)

    v = target - eye
    d0 = float(np.linalg.norm(v))
    if d0 < 1e-6:
        d0 = 1.0
        v = np.array([0.0, 0.0, 1.0], np.float32)
    dirn = v / max(1e-6, float(np.linalg.norm(v)))

    d = float(np.clip(d0 * float(dist_scale), 0.3, 50.0))
    new_eye = (target - dirn * d).astype(np.float32)
    return _look_at_pose_cam_to_world(new_eye, target, up_world)


def _estimate_target_from_bbox(world_xyz: np.ndarray, pose: np.ndarray, K: np.ndarray, bbox, sample_n: int, seed: int):
    if bbox is None or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox]
    xyz = np.asarray(world_xyz, np.float32)
    n = int(xyz.shape[0])
    if n == 0:
        return None

    if int(sample_n) > 0 and n > int(sample_n):
        rng = np.random.default_rng(int(seed) % (2**32))
        sel = rng.choice(n, size=int(sample_n), replace=False)
        xyz = xyz[sel]

    uv, cam_xyz = _project_world_to_cam_uv_xyz(xyz, np.asarray(pose, np.float32), np.asarray(K, np.float32))
    z = cam_xyz[:, 2]
    m = (z > 1e-6) & (uv[:, 0] >= x1) & (uv[:, 0] <= x2) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)
    if not np.any(m):
        return None

    tgt = np.median(xyz[m], axis=0).astype(np.float32)
    if not np.all(np.isfinite(tgt)):
        return None
    return tgt


def _load_scan_xyz_rgb01(p: DataParser, visit_id: str):
    pcd = p.get_laser_scan(visit_id)
    xyz = np.asarray(pcd.points).astype(np.float32)
    rgb = np.asarray(pcd.colors)
    if rgb is None or rgb.size == 0:
        rgb01 = None
    else:
        rgb01 = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    return xyz, rgb01


def _dedupe_preserve_order_case_insensitive(names: list[str]):
    seen = set()
    out = []
    for n in names:
        if not isinstance(n, str):
            continue
        nn = n.strip()
        if not nn:
            continue
        k = nn.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(nn)
    return out


def _extract_text_list(obj, field: str):
    items = []
    if isinstance(obj, dict):
        items = obj.get(field, []) or []

    names = []
    for it in items:
        if isinstance(it, str):
            names.append(it)
        elif isinstance(it, dict):
            for key in ("name", "object", "label", "text", "affordance", "action"):
                v = it.get(key)
                if isinstance(v, str):
                    names.append(v)
                    break

    return _dedupe_preserve_order_case_insensitive([str(x) for x in names])


def _get_desc_llm_rec(llm_data: dict, visit_id: str, desc_id: str):
    if not isinstance(llm_data, dict):
        return None

    scene = llm_data.get(str(visit_id))
    if scene is None and str(visit_id).isdigit():
        scene = llm_data.get(int(str(visit_id)))
    if not isinstance(scene, dict):
        return None

    rec = scene.get(str(desc_id))
    if rec is None and str(desc_id).isdigit():
        rec = scene.get(int(str(desc_id)))
    if not isinstance(rec, dict):
        return None

    return rec


def _get_desc_affordance_prompts(llm_data: dict, visit_id: str, desc_id: str):
    rec = _get_desc_llm_rec(llm_data, str(visit_id), str(desc_id))
    if not isinstance(rec, dict):
        return []

    out = []
    out.extend(_extract_text_list(rec, "affordances"))

    aff = rec.get("affordance_obj")
    if isinstance(aff, dict):
        out.extend(_extract_text_list(aff, "affordances"))

    return _dedupe_preserve_order_case_insensitive(out)


def _masks_to_rles_any(masks: torch.Tensor):
    if not isinstance(masks, torch.Tensor):
        masks = torch.as_tensor(masks)
    if masks.ndim == 4:
        masks = masks[:, 0]
    masks_bool = masks.to(torch.bool) if masks.dtype == torch.bool else (masks > 0.5).to(torch.bool)
    raw = mask_to_rle_pytorch(masks_bool.cpu())
    return [coco_encode_rle(r) for r in raw]


def _load_pil_rgb(path: str):
    img = Image.open(path).convert("RGB")
    return img, img.size


def _empty_sam(frame_name: str, ow: int, oh: int, pw: int, ph: int):
    return {
        "frame_name": frame_name,
        "orig_width": ow,
        "orig_height": oh,
        "proc_width": pw,
        "proc_height": ph,
        "mask_width": pw,
        "mask_height": ph,
        "prompt_ids": np.zeros((0,), dtype=np.int32),
        "boxes": np.zeros((0, 4), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "mask_rles": np.array([], dtype=object),
    }


def _infer_one(image_path: str, predictor: SAM3SemanticPredictor, prompts: list[str], scale: float):
    frame_name = os.path.basename(image_path)
    img, (ow, oh) = _load_pil_rgb(image_path)
    pw = max(1, int(round(ow * scale)))
    ph = max(1, int(round(oh * scale)))

    if float(scale) == 1.0:
        predictor.set_image(image_path)
    else:
        imgp = img.resize((pw, ph), Image.BILINEAR)
        try:
            predictor.set_image(np.asarray(imgp))
        except Exception:
            predictor.set_image(image_path)
            pw, ph = ow, oh

    results = predictor(text=[str(x) for x in prompts])
    if not results:
        return _empty_sam(frame_name, ow, oh, pw, ph)

    r0 = results[0]
    if getattr(r0, "masks", None) is None or getattr(r0.masks, "data", None) is None or getattr(r0, "boxes", None) is None:
        return _empty_sam(frame_name, ow, oh, pw, ph)

    masks = r0.masks.data
    boxes_xyxy = r0.boxes.xyxy
    scores_t = getattr(r0.boxes, "conf", None)
    cls_t = getattr(r0.boxes, "cls", None)

    n = min(int(masks.shape[0]), int(boxes_xyxy.shape[0]))
    if n <= 0:
        return _empty_sam(frame_name, ow, oh, pw, ph)

    masks = masks[:n]
    boxes_xyxy = boxes_xyxy[:n]
    scores_t = (torch.ones((n,), device=boxes_xyxy.device, dtype=boxes_xyxy.dtype) if scores_t is None else scores_t[:n])
    cls_t = (torch.zeros((n,), device=boxes_xyxy.device, dtype=boxes_xyxy.dtype) if cls_t is None else cls_t[:n])

    mask_h, mask_w = int(masks.shape[-2]), int(masks.shape[-1])
    mask_rles = _masks_to_rles_any(masks)

    prompt_max = max(0, len(prompts) - 1)
    prompt_ids = (
        cls_t.detach().to(torch.float32).round().to(torch.int64).clamp(0, prompt_max).cpu().numpy().astype(np.int32)
    )

    return {
        "frame_name": frame_name,
        "orig_width": ow,
        "orig_height": oh,
        "proc_width": pw,
        "proc_height": ph,
        "mask_width": mask_w,
        "mask_height": mask_h,
        "prompt_ids": prompt_ids,
        "boxes": boxes_xyxy.detach().float().cpu().numpy().astype(np.float32),
        "scores": scores_t.detach().float().cpu().numpy().astype(np.float32),
        "mask_rles": np.array(mask_rles, dtype=object),
    }


def _decode_mask_rles_to_bool(mask_rles, h: int, w: int):
    if mask_rles is None or len(mask_rles) == 0:
        return np.zeros((0, int(h), int(w)), dtype=bool)
    rles = []
    for r in list(mask_rles):
        rr = r.item() if isinstance(r, np.ndarray) else r
        if isinstance(rr, dict) and isinstance(rr.get("counts"), str):
            rr = {**rr, "counts": rr["counts"].encode("utf-8")}
        rles.append(rr)
    m = mask_utils.decode(rles)
    if m.ndim == 2:
        m = m[:, :, None]
    return (m.transpose(2, 0, 1) > 0)


def _resize_bool_masks_nearest(masks_bool: np.ndarray, out_w: int, out_h: int):
    if masks_bool.shape[0] == 0:
        return masks_bool
    out = []
    for i in range(masks_bool.shape[0]):
        mi = (masks_bool[i].astype(np.uint8) * 255)
        mi = cv2.resize(mi, (int(out_w), int(out_h)), interpolation=cv2.INTER_NEAREST)
        out.append(mi > 0)
    return np.stack(out, axis=0)


def _pix2pt_to_proc(pix2pt_hw: np.ndarray, proc_w: int, proc_h: int):
    pix2pt_hw = np.asarray(pix2pt_hw)
    if pix2pt_hw.ndim == 3:
        pix2pt_hw = pix2pt_hw[:, :, 0]
    if pix2pt_hw.ndim != 2:
        return None
    pix2pt_hw = pix2pt_hw.astype(np.int32, copy=False)
    if (int(pix2pt_hw.shape[1]), int(pix2pt_hw.shape[0])) == (int(proc_w), int(proc_h)):
        return pix2pt_hw.reshape(-1)
    resized = cv2.resize(pix2pt_hw, (int(proc_w), int(proc_h)), interpolation=cv2.INTER_NEAREST)
    return np.asarray(resized, dtype=np.int32).reshape(-1)


def _view_tag_from_stem(stem: str):
    s = str(stem)
    if s.endswith("_near"):
        return "near"
    if s.endswith("_far"):
        return "far"
    return "base"


def _project_one_npz_to_points(scan_n: int, pix2pt_flat: np.ndarray, npz_data) -> list[dict]:
    proc_w = int(npz_data.get("proc_width", 0))
    proc_h = int(npz_data.get("proc_height", 0))
    if proc_w <= 0 or proc_h <= 0:
        return []

    mask_w = int(npz_data.get("mask_width", proc_w))
    mask_h = int(npz_data.get("mask_height", proc_h))

    mask_rles = npz_data.get("mask_rles", None)
    if mask_rles is None:
        return []

    masks = _decode_mask_rles_to_bool(mask_rles, int(mask_h), int(mask_w))
    if (mask_w, mask_h) != (proc_w, proc_h):
        masks = _resize_bool_masks_nearest(masks, int(proc_w), int(proc_h))

    boxes = np.asarray(npz_data.get("boxes", np.zeros((0, 4), np.float32)), dtype=np.float32)
    scores = np.asarray(npz_data.get("scores", np.zeros((0,), np.float32)), dtype=np.float32)
    prompt_names = npz_data.get("prompt_names", None)
    prompt_groups = npz_data.get("prompt_groups", None)

    out = []
    for i in range(int(masks.shape[0])):
        m = masks[i]
        if m is None or m.size == 0:
            continue
        flat = m.reshape(-1)
        hit = pix2pt_flat[flat]
        hit = hit[hit >= 0]
        if hit.size == 0:
            continue
        hit = np.unique(hit.astype(np.int64, copy=False))
        hit = hit[(hit >= 0) & (hit < int(scan_n))]
        if hit.size == 0:
            continue
        out.append(
            {
                "mask_i": int(i),
                "score": float(scores[i]) if i < len(scores) else 0.0,
                "bbox": boxes[i].astype(np.float32).tolist() if i < len(boxes) else [0.0, 0.0, 0.0, 0.0],
                "prompt_name": str(prompt_names[i]) if prompt_names is not None and i < len(prompt_names) else "",
                "prompt_group": str(prompt_groups[i]) if prompt_groups is not None and i < len(prompt_groups) else "",
                "point_indices": hit.tolist(),
            }
        )

    return out


def rle_encode(mask: np.ndarray):
    mask = np.concatenate([[0], mask.astype(np.uint8, copy=False), [0]])
    runs = np.where(mask[1:] != mask[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(int(x)) for x in runs.tolist())


def _iter_scene_summaries(best_dir: Path, visit_ids):
    for visit_id in visit_ids:
        p = best_dir / str(visit_id) / "summary.json"
        if p.exists():
            yield str(visit_id), p


def _load_all_desc_ids(p: DataParser, visit_id: str):
    with open(p.get_data_asset_path("descriptions", str(visit_id)), "r") as f:
        descs = json.load(f).get("descriptions", [])
    out = []
    for d in descs:
        did = str(d.get("desc_id"))
        if did:
            out.append(did)
    return out


def _parse_vid_t_from_saved_path(path: str):
    s = str(path or "")
    m = re.search(r"_vid_([^_\\/]+)_t_([^/\\]+?)(?:_origin)?\\.(?:jpg|jpeg|png)$", s, flags=re.IGNORECASE)
    if m:
        return str(m.group(1)), str(m.group(2))
    m = re.search(r"_t_([^/\\]+?)(?:_origin)?\\.(?:jpg|jpeg|png)$", s, flags=re.IGNORECASE)
    return "", (str(m.group(1)) if m else "")


def _guess_dataset_rgb_path(data_root: str, visit_id: str, video_id: str, t: str):
    data_root = Path(str(data_root))
    return str(data_root / str(visit_id) / str(video_id) / "hires_wide" / f"{video_id}_{t}.jpg")


def _select_best_from_summary_row(row: dict, rk: int, data_root: str, visit_id: str):
    rk = int(rk)
    if rk <= 1:
        best = row.get("best")
        return best if isinstance(best, dict) else None

    saved = row.get("saved") or []
    if not isinstance(saved, (list, tuple)) or len(saved) < rk:
        return None

    sp = str(saved[rk - 1])
    vid, t = _parse_vid_t_from_saved_path(sp)
    if not str(vid).strip() or not str(t).strip():
        return None

    return {
        "video_id": str(vid),
        "t": str(t),
        "frame_id": str(t),
        "rgb_path": _guess_dataset_rgb_path(str(data_root), str(visit_id), str(vid), str(t)),
    }


def _write_pred_files(save_dir: Path, pred_dir: Path, scene_id: str, desc_id: str, pred_mask: np.ndarray, conf: float, overwrite: bool):
    out_list_txt = Path(save_dir) / f"{scene_id}_{desc_id}.txt"
    if out_list_txt.exists() and (not bool(overwrite)):
        return

    enc = rle_encode(np.asarray(pred_mask, dtype=np.uint8).reshape(-1))
    mask_txt = Path(pred_dir) / f"{scene_id}_{desc_id}_{0}.txt"
    with open(mask_txt, "w") as f:
        f.write(enc)

    with open(out_list_txt, "w") as f_scene:
        rel = f"predicted_masks/{scene_id}_{desc_id}_{0}.txt"
        f_scene.write(f"{rel} {float(conf)}\n")


def main():
    seed_everything(include_torch=True)
    default_best_dir = "."
    default_data_root = "."
    default_llm_pkl = "."
    default_checkpoint = "."

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=default_data_root)
    ap.add_argument("--best_dir", default=default_best_dir)
    ap.add_argument("--out_dir", default="", help="Empty = best_dir")

    ap.add_argument(
        "--save_dir",
        default=".",
        help="Match project_sam3_desc_novel_view_masks_to_scene_points.py output layout",
    )

    ap.add_argument("--llm_pkl", default=default_llm_pkl)

    ap.add_argument("--visit_ids", default="", help="Empty = all visits under best_dir")
    ap.add_argument("--max_scenes", type=int, default=0, help="Only process first N visits. 0 = no limit")
    ap.add_argument("--desc_id", default="", help="Empty = all descriptions")
    ap.add_argument("--max_descs", type=int, default=0, help="0 = no limit")

    ap.add_argument("--scan_mode", default="raw", choices=["raw", "transformed", "auto"])

    ap.add_argument("--out_name", default="render_novel_view_top1.jpg")
    ap.add_argument("--proj_dirname", default="sam3_desc_aff")
    ap.add_argument("--rk", type=int, default=1)
    ap.add_argument("--max_points", type=int, default=0)
    ap.add_argument("--max_side", type=int, default=0)
    ap.add_argument("--dilate_px", type=int, default=1)
    ap.add_argument("--bg", type=int, default=255)
    ap.add_argument("--point_gain", type=float, default=1.0)

    ap.add_argument("--backend", default="auto", choices=["auto", "numpy", "pytorch3d"])
    ap.add_argument("--point_radius", type=float, default=0.008)
    ap.add_argument("--points_per_pixel", type=int, default=12)

    ap.add_argument("--near_far", dest="near_far", action="store_true")
    ap.add_argument("--no_near_far", dest="near_far", action="store_false")
    ap.set_defaults(near_far=False)
    ap.add_argument("--near_dist_scale", type=float, default=0.4)
    ap.add_argument("--far_dist_scale", type=float, default=1.2)
    ap.add_argument("--target_sample_n", type=int, default=200000)

    ap.add_argument("--near_point_radius", type=float, default=0.015)
    ap.add_argument("--near_points_per_pixel", type=int, default=16)
    ap.add_argument("--far_point_radius", type=float, default=0.008)
    ap.add_argument("--far_points_per_pixel", type=int, default=12)

    ap.add_argument("--checkpoint", default=default_checkpoint)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--imgsz", type=int, default=1036)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--half", dest="half", action="store_true")
    ap.add_argument("--no_half", dest="half", action="store_false")
    ap.set_defaults(half=True)
    ap.add_argument("--ultra_save", action="store_true")

    ap.add_argument("--min_points", type=int, default=30)

    ap.add_argument("--overwrite", dest="overwrite", action="store_true")
    ap.add_argument("--no_overwrite", dest="overwrite", action="store_false")
    ap.set_defaults(overwrite=False)

    ap.add_argument("--save_project_json", dest="save_project_json", action="store_true")
    ap.add_argument("--no_save_project_json", dest="save_project_json", action="store_false")
    ap.set_defaults(save_project_json=True)

    ap.add_argument("--save_pred_mask", dest="save_pred_mask", action="store_true")
    ap.add_argument("--no_save_pred_mask", dest="save_pred_mask", action="store_false")
    ap.set_defaults(save_pred_mask=True)

    ap.add_argument("--emit_pred_rle", dest="emit_pred_rle", action="store_true")
    ap.add_argument("--no_emit_pred_rle", dest="emit_pred_rle", action="store_false")
    ap.set_defaults(emit_pred_rle=False)

    ap.add_argument("--print_render_time", dest="print_render_time", action="store_true")
    ap.add_argument("--no_print_render_time", dest="print_render_time", action="store_false")
    ap.set_defaults(print_render_time=False)

    a = ap.parse_args()

    p = DataParser(a.data_root)
    best_dir = Path(a.best_dir)
    out_root = Path(a.out_dir) if str(a.out_dir).strip() else best_dir

    intr_cache = {}
    pose_cache = {}

    save_dir = Path(a.save_dir)
    pred_dir = save_dir / "predicted_masks"

    if not bool(a.save_pred_mask):
        def _write_pred_files_noop(*_args, **_kwargs):
            return

        globals()["_write_pred_files"] = _write_pred_files_noop

    if bool(a.save_pred_mask):
        save_dir.mkdir(parents=True, exist_ok=True)
        pred_dir.mkdir(parents=True, exist_ok=True)

    with open(a.llm_pkl, "rb") as f:
        llm_data = pickle.load(f)

    if str(a.visit_ids).strip():
        visits = [s.strip() for s in str(a.visit_ids).split(",") if s.strip()]
    else:
        visits = sorted([p0.name for p0 in best_dir.iterdir() if p0.is_dir()])

    if int(getattr(a, "max_scenes", 0)) > 0:
        visits = visits[: int(a.max_scenes)]

    backend = str(a.backend)
    if backend == "auto":
        try:
            import pytorch3d  # noqa: F401

            backend = "pytorch3d"
        except Exception:
            backend = "numpy"

    predictor = SAM3SemanticPredictor(
        overrides=dict(
            conf=float(a.conf),
            task="segment",
            mode="predict",
            model=str(a.checkpoint),
            half=bool(a.half and torch.cuda.is_available()),
            save=bool(a.ultra_save),
            imgsz=int(a.imgsz),
        )
    )

    done = 0

    for visit_id, sum_path in _iter_scene_summaries(best_dir, visits):
        scene_id = str(visit_id)

        with open(sum_path, "r") as f:
            scene_sum = json.load(f)
        rows = scene_sum.get("rows", [])
        sum_rows = {str(x.get("desc_id")): x for x in rows if str(x.get("desc_id"))}

        try:
            all_desc_ids = _load_all_desc_ids(p, scene_id)
        except Exception:
            all_desc_ids = []

        try:
            scan_xyz_raw, scan_rgb01_raw = _load_scan_xyz_rgb01(p, scene_id)
            scan_n = int(scan_xyz_raw.shape[0])
        except Exception:
            scan_xyz_raw = np.zeros((1, 3), np.float32)
            scan_rgb01_raw = None
            scan_n = 1

        for desc_id in tqdm.tqdm(all_desc_ids, desc=f"{visit_id}", unit="desc"):
            desc_id = str(desc_id)
            if str(a.desc_id).strip() and desc_id != str(a.desc_id).strip():
                continue

            if bool(a.save_pred_mask):
                out_list_txt = save_dir / f"{scene_id}_{desc_id}.txt"
                if out_list_txt.exists() and (not bool(a.overwrite)):
                    done += 1
                    if int(a.max_descs) > 0 and done >= int(a.max_descs):
                        return
                    continue

            r = sum_rows.get(str(desc_id), {})
            desc_text = str(r.get("text") or "")
            rk = int(getattr(a, "rk", 1))
            best = _select_best_from_summary_row(r, rk, str(a.data_root), str(visit_id))
            print(f"Desc {desc_id} (rk={rk}): {desc_text}")

            if not best:
                _write_pred_files(save_dir, pred_dir, scene_id, desc_id, np.zeros((scan_n,), np.uint8), 0.0, bool(a.overwrite))
                done += 1
                if int(a.max_descs) > 0 and done >= int(a.max_descs):
                    return
                continue

            prompts = _get_desc_affordance_prompts(llm_data, str(visit_id), str(desc_id))
            if not prompts:
                _write_pred_files(save_dir, pred_dir, scene_id, desc_id, np.zeros((scan_n,), np.uint8), 0.0, bool(a.overwrite))
                done += 1
                if int(a.max_descs) > 0 and done >= int(a.max_descs):
                    return
                continue

            desc_dir = out_root / str(visit_id) / f"{desc_id}_{_safe(desc_text, 80)}"
            desc_dir.mkdir(parents=True, exist_ok=True)

            _fill_best_camera_info(p, str(visit_id), best, intr_cache, pose_cache)

            k_path = best.get("k_path")
            if not k_path:
                _write_pred_files(save_dir, pred_dir, scene_id, desc_id, np.zeros((scan_n,), np.uint8), 0.0, bool(a.overwrite))
                done += 1
                if int(a.max_descs) > 0 and done >= int(a.max_descs):
                    return
                continue

            if best.get("pose") is None:
                _write_pred_files(save_dir, pred_dir, scene_id, desc_id, np.zeros((scan_n,), np.uint8), 0.0, bool(a.overwrite))
                done += 1
                if int(a.max_descs) > 0 and done >= int(a.max_descs):
                    return
                continue

            try:
                w, h, *_ = p.read_camera_intrinsics(k_path, format="tuple")
                K = p.read_camera_intrinsics(k_path, format="matrix").astype(np.float32)
            except Exception:
                _write_pred_files(save_dir, pred_dir, scene_id, desc_id, np.zeros((scan_n,), np.uint8), 0.0, bool(a.overwrite))
                done += 1
                if int(a.max_descs) > 0 and done >= int(a.max_descs):
                    return
                continue

            pose0 = np.asarray(best.get("pose"), np.float32).reshape(4, 4)

            max_side = int(a.max_side)
            if max_side > 0 and max(int(w), int(h)) > max_side:
                s = float(max_side) / float(max(int(w), int(h)))
                K = _scale_intrinsics(K, s, s)
                w = int(round(float(w) * s))
                h = int(round(float(h) * s))

            scan_xyz = _pick_scan_xyz_by_mode(
                p,
                str(visit_id),
                str(best.get("video_id")),
                scan_xyz_raw,
                str(a.scan_mode),
                pose0,
                K,
                int(w),
                int(h),
            )
            rgb01 = scan_rgb01_raw

            seed = stable_seed("render", str(visit_id), str(desc_id))
            orig_idx = np.arange(int(scan_xyz.shape[0]), dtype=np.int32)

            def _render_one(pose_44: np.ndarray, point_radius=None, points_per_pixel=None):
                pr = float(a.point_radius) if point_radius is None else float(point_radius)
                ppp = int(a.points_per_pixel) if points_per_pixel is None else int(points_per_pixel)

                if backend == "pytorch3d":
                    out_ = _render_pointcloud_pytorch3d_bgr(
                        scan_xyz,
                        rgb01,
                        pose_44,
                        K,
                        int(w),
                        int(h),
                        int(a.max_points),
                        int(seed),
                        int(a.bg),
                        float(a.point_gain),
                        float(pr),
                        int(ppp),
                        orig_indices=orig_idx,
                        return_pix2pt=True,
                    )
                    img_, pix2pt_ = out_
                    non_bg = int(np.count_nonzero(np.any(img_ != int(a.bg), axis=2)))
                    if non_bg == 0:
                        img_, pix2pt_ = _render_pointcloud_zbuffer_bgr(
                            scan_xyz,
                            rgb01,
                            pose_44,
                            K,
                            int(w),
                            int(h),
                            int(a.max_points),
                            int(seed),
                            int(a.bg),
                            int(a.dilate_px),
                            float(a.point_gain),
                            orig_indices=orig_idx,
                            return_pix2pt=True,
                        )
                    return img_, pix2pt_

                return _render_pointcloud_zbuffer_bgr(
                    scan_xyz,
                    rgb01,
                    pose_44,
                    K,
                    int(w),
                    int(h),
                    int(a.max_points),
                    int(seed),
                    int(a.bg),
                    int(a.dilate_px),
                    float(a.point_gain),
                    orig_indices=orig_idx,
                    return_pix2pt=True,
                )

            def _maybe_render_and_save(img_path: Path, pose_44: np.ndarray, point_radius=None, points_per_pixel=None):
                pix2pt_path = _pix2pt_out_path(img_path)
                need_img = (not img_path.exists()) or bool(a.overwrite)
                need_pix = (not pix2pt_path.exists()) or bool(a.overwrite)
                if not (need_img or need_pix):
                    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                    pix2pt = np.load(str(pix2pt_path))
                    return img, pix2pt

                t0 = time.time() if bool(a.print_render_time) else None
                img, pix2pt = _render_one(pose_44, point_radius=point_radius, points_per_pixel=points_per_pixel)
                if t0 is not None:
                    dt = time.time() - float(t0)
                    print(f"[render] {img_path.name} {int(img.shape[1])}x{int(img.shape[0])} dt={dt:.3f}s")

                if need_img:
                    cv2.imwrite(str(img_path), img)
                if need_pix:
                    np.save(str(pix2pt_path), np.asarray(pix2pt, dtype=np.int32))
                return img, pix2pt

            base_img_path = desc_dir / str(a.out_name)
            base_img, base_pix2pt = _maybe_render_and_save(base_img_path, pose0)

            view_specs = [("base", pose0, base_img_path, base_pix2pt)]

            if bool(a.near_far):
                target = _estimate_target_from_bbox(scan_xyz, pose0, K, best.get("bbox"), int(a.target_sample_n), int(seed))
                if target is None:
                    z_med = _estimate_visible_median_depth(scan_xyz, pose0, K, int(w), int(h), 50000, int(seed))
                    Rcw = pose0[:3, :3].astype(np.float32)
                    forward_world = (Rcw @ np.array([0.0, 0.0, 1.0], np.float32)).astype(np.float32)
                    target = (pose0[:3, 3].astype(np.float32) + forward_world * float(z_med)).astype(np.float32)

                near_pose = _pose_from_pose_and_target(pose0, target, float(a.near_dist_scale))
                far_pose = _pose_from_pose_and_target(pose0, target, float(a.far_dist_scale))

                near_img_path = desc_dir / _suffix_out_name(str(a.out_name), "near")
                far_img_path = desc_dir / _suffix_out_name(str(a.out_name), "far")

                _, near_pix2pt = _maybe_render_and_save(
                    near_img_path,
                    near_pose,
                    point_radius=float(a.near_point_radius),
                    points_per_pixel=int(a.near_points_per_pixel),
                )
                _, far_pix2pt = _maybe_render_and_save(
                    far_img_path,
                    far_pose,
                    point_radius=float(a.far_point_radius),
                    points_per_pixel=int(a.far_points_per_pixel),
                )

                view_specs.extend(
                    [
                        ("near", near_pose, near_img_path, near_pix2pt),
                        ("far", far_pose, far_img_path, far_pix2pt),
                    ]
                )

            proj_dir = desc_dir / str(a.proj_dirname)
            proj_dir.mkdir(parents=True, exist_ok=True)

            all_candidates = []

            for view_tag, _pose_unused, img_path, pix2pt_hw in view_specs:
                stem = os.path.splitext(os.path.basename(str(img_path)))[0]
                out_npz = proj_dir / f"{stem}.npz"

                pix2pt_path = _pix2pt_out_path(img_path)
                pix2pt_path_str = str(pix2pt_path) if pix2pt_path.exists() else ""

                need_sam = bool(a.overwrite) or (not out_npz.exists())
                data = None

                if not need_sam:
                    try:
                        data = np.load(out_npz, allow_pickle=True)
                        if str(data.get("image_path", "")) != str(img_path):
                            need_sam = True
                        if str(data.get("pix2pt_path", "") or "") != str(pix2pt_path_str):
                            need_sam = True
                    except Exception:
                        need_sam = True
                        data = None

                if not need_sam:
                    try:
                        m_npz = float(out_npz.stat().st_mtime)
                        if img_path.exists() and float(img_path.stat().st_mtime) > m_npz:
                            need_sam = True
                        if pix2pt_path.exists() and float(pix2pt_path.stat().st_mtime) > m_npz:
                            need_sam = True
                    except Exception:
                        need_sam = True

                if need_sam:
                    r2 = _infer_one(str(img_path), predictor, prompts, float(a.scale))
                    prompt_names = np.array([prompts[int(i)] for i in r2["prompt_ids"]], dtype=object)
                    prompt_group_names = np.array(["affordance"] * int(prompt_names.shape[0]), dtype=object)

                    _atomic_npz(
                        out_npz,
                        image_path=str(img_path),
                        pix2pt_path=str(pix2pt_path_str),
                        frame_name=r2["frame_name"],
                        orig_width=r2["orig_width"],
                        orig_height=r2["orig_height"],
                        proc_width=r2["proc_width"],
                        proc_height=r2["proc_height"],
                        mask_width=r2["mask_width"],
                        mask_height=r2["mask_height"],
                        desc_objects=np.array([], dtype=object),
                        desc_affordances=np.array(prompts, dtype=object),
                        prompt_ids=r2["prompt_ids"],
                        prompt_names=prompt_names,
                        prompt_groups=prompt_group_names,
                        boxes=r2["boxes"],
                        scores=r2["scores"],
                        mask_rles=r2["mask_rles"],
                    )

                    data = np.load(out_npz, allow_pickle=True)

                if data is None:
                    continue

                proc_w = int(data.get("proc_width", 0))
                proc_h = int(data.get("proc_height", 0))
                if proc_w <= 0 or proc_h <= 0:
                    continue

                pix2pt_hw_use = pix2pt_hw
                if pix2pt_path.exists():
                    try:
                        pix2pt_hw_use = np.load(str(pix2pt_path))
                    except Exception:
                        pix2pt_hw_use = pix2pt_hw

                pix2pt_flat = _pix2pt_to_proc(pix2pt_hw_use, int(proc_w), int(proc_h))
                if pix2pt_flat is None:
                    continue

                cands = _project_one_npz_to_points(int(scan_xyz_raw.shape[0]), pix2pt_flat, data)
                for c in cands:
                    c["view_tag"] = str(view_tag)
                    c["sam3_npz"] = str(out_npz)

                if int(a.min_points) > 0:
                    cands = [c for c in cands if int(len(c.get("point_indices", []))) >= int(a.min_points)]

                all_candidates.extend(cands)

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if bool(a.save_project_json):
                out_json = proj_dir / "projected_candidates.json"
                with open(out_json, "w") as f:
                    json.dump(
                        {
                            "visit_id": str(visit_id),
                            "desc_id": str(desc_id),
                            "desc_text": str(desc_text),
                            "candidates": all_candidates,
                        },
                        f,
                    )
            
            print(f"Total candidates: {len(all_candidates)}")
            best_c = None
            best_score = -1.0
            best_n = -1
            for c in all_candidates:
                sc = float(c.get("score", 0.0))
                nn = int(len(c.get("point_indices", [])))
                if (sc > best_score) or (sc == best_score and nn > best_n):
                    best_score = sc
                    best_n = nn
                    best_c = c

            pred_mask = np.zeros((scan_n,), dtype=np.uint8)
            conf = 0.0
            if best_c is not None:
                idx = np.asarray(best_c.get("point_indices", []), np.int64).reshape(-1)
                idx = idx[(idx >= 0) & (idx < int(pred_mask.shape[0]))]
                pred_mask[idx] = 1
                conf = 1.0

            _write_pred_files(save_dir, pred_dir, scene_id, desc_id, pred_mask, conf, bool(a.overwrite))

            if bool(a.emit_pred_rle):
                out_txt = proj_dir / "predicted_mask_points_rle.txt"
                with open(out_txt, "w") as f:
                    f.write(rle_encode(pred_mask))

            done += 1
            if int(a.max_descs) > 0 and done >= int(a.max_descs):
                return


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
