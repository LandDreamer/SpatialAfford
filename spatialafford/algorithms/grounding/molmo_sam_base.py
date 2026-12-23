from spatialafford.randomness import stable_seed, seed_everything
import argparse
import concurrent.futures
import json
import os
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from pycocotools import mask as mask_utils

from ultralytics import SAM
from segment_anything.utils.amg import coco_encode_rle, mask_to_rle_pytorch

_CODE = Path(__file__).resolve().parents[3]

from spatialafford.data.scenefun3d.data_parser import DataParser
from spatialafford.models.legacy_interfaces import Doubao1_5ThinkingVisionPro_2

_VLM_WORKERS = 6


def _atomic_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _atomic_npz(path: Path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **kwargs)
    os.replace(tmp, path)


def _parse_json_loose(text):
    if text is None:
        return None
    s = str(text).strip()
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


def _to_xyxy_pixels(box, w: int, h: int):
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    mx = max(x1, y1, x2, y2)
    if mx <= 1.5:
        x1, x2 = x1 * w, x2 * w
        y1, y2 = y1 * h, y2 * h
    elif mx <= 1000.0:
        x1, x2 = (x1 / 1000.0) * w, (x2 / 1000.0) * w
        y1, y2 = (y1 / 1000.0) * h, (y2 / 1000.0) * h
    x1, x2 = sorted([x1, x2])
    y1, y2 = sorted([y1, y2])
    x1 = max(0.0, min(w - 1.0, x1))
    y1 = max(0.0, min(h - 1.0, y1))
    x2 = max(0.0, min(w - 1.0, x2))
    y2 = max(0.0, min(h - 1.0, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _vlm_find_boxes(vlm, img_rgb: np.ndarray, desc_text: str, tries: int, debug: bool):
    schema = '{"boxes":[{"label":"<string>","box":[x1,y1,x2,y2],"confidence":0.0-1.0}, ...]}'

    prompt = (
        "You are given a natural-language instruction describing an interaction (affordance) in a scene.\n"
        "Find the specific interactable part(s) needed to execute the instruction (e.g., knobs, handles, switches, buttons, door handles, drawer pulls).\n"
        "Return bounding boxes for ALL visible instances (0, 1, or multiple).\n"
        "Return JSON only (no extra text, no markdown).\n"
        f"Output schema: {schema}\n"
        "Coordinates must be normalized to [0,1] relative to the full image size.\n"
        "Box format: [x1,y1,x2,y2] with (x1,y1)=top-left and (x2,y2)=bottom-right.\n"
        "Constraints: 0<=x1<x2<=1 and 0<=y1<y2<=1.\n"
        "Do not output near-duplicate boxes for the same instance; keep the best one.\n"
        "Sort boxes by confidence descending.\n"
        'If not found, return exactly {"boxes":[]}.\n'
        f"Instruction: {desc_text}\n"
        "Question: Which object/part should be interacted with to complete the instruction?\n"
    )

    last_resp = None

    def _one_call():
        vlm_res = vlm.get_result(prompt, images=img_rgb)
        print(vlm_res)
        return vlm_res

    remaining = max(1, int(tries))
    workers = max(1, int(_VLM_WORKERS))

    while remaining > 0:
        k = min(workers, remaining)
        remaining -= k
        with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
            futs = [ex.submit(_one_call) for _ in range(k)]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    resp = fut.result()
                except Exception:
                    continue

                last_resp = resp
                obj = _parse_json_loose(resp)
                if not isinstance(obj, dict):
                    continue
                items = obj.get("boxes")
                if not isinstance(items, list):
                    continue

                out = []
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    b = it.get("box")
                    if debug:
                        print(obj)
                    if not isinstance(b, (list, tuple)) or len(b) < 4:
                        continue
                    conf = float(it.get("confidence") or 0.0)
                    if conf <= 0.0:
                        continue
                    out.append({"box": b[:4], "confidence": conf})

                if len(out) == 0:
                    print(f"VLMParser: bad, retry={remaining}")
                    continue

                out.sort(key=lambda x: x["confidence"], reverse=True)
                return out, resp

    return [], last_resp


def _masks_to_rles_any(masks: torch.Tensor):
    if not isinstance(masks, torch.Tensor):
        masks = torch.as_tensor(masks)
    if masks.ndim == 4:
        masks = masks[:, 0]
    masks_bool = masks.to(torch.bool) if masks.dtype == torch.bool else (masks > 0.5).to(torch.bool)
    raw = mask_to_rle_pytorch(masks_bool.cpu())
    return [coco_encode_rle(r) for r in raw]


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


def _infer_one(image_path: str, vlm, sam: SAM, prompt_text: str, scale: float, vlm_tries: int, debug_vlm: bool):
    frame_name = os.path.basename(image_path)
    img = Image.open(image_path).convert("RGB")
    ow, oh = img.size
    pw = max(1, int(round(ow * float(scale))))
    ph = max(1, int(round(oh * float(scale))))
    if float(scale) != 1.0:
        img = img.resize((pw, ph), Image.BILINEAR)

    img_rgb = np.asarray(img)
    boxes_norm, vlm_resp = _vlm_find_boxes(vlm, img_rgb, str(prompt_text), int(vlm_tries), bool(debug_vlm))

    bboxes, scores = [], []
    for it in boxes_norm:
        bb = _to_xyxy_pixels(it.get("box"), pw, ph)
        if bb is None:
            continue
        bboxes.append([int(round(bb[0])), int(round(bb[1])), int(round(bb[2])), int(round(bb[3]))])
        scores.append(float(it.get("confidence", 0.0)))

    out = _empty_sam(frame_name, ow, oh, pw, ph)
    if not bboxes:
        return out, boxes_norm, vlm_resp

    bgr = img_rgb[:, :, ::-1].copy()
    results = sam(bgr, bboxes=bboxes)
    r0 = results[0] if results else None
    masks = getattr(getattr(r0, "masks", None), "data", None) if r0 is not None else None
    if masks is None:
        out["boxes"] = np.asarray(bboxes, np.float32)
        out["scores"] = np.asarray(scores, np.float32)
        return out, boxes_norm, vlm_resp

    if masks.ndim == 4:
        masks = masks[:, 0]
    n = min(int(masks.shape[0]), int(len(bboxes)))
    if n <= 0:
        return out, boxes_norm, vlm_resp

    masks = masks[:n]
    mh, mw = int(masks.shape[-2]), int(masks.shape[-1])
    out["mask_width"], out["mask_height"] = mw, mh
    out["prompt_ids"] = np.zeros((n,), np.int32)
    out["boxes"] = np.asarray(bboxes[:n], np.float32)
    out["scores"] = np.asarray(scores[:n], np.float32)
    out["mask_rles"] = np.array(_masks_to_rles_any(masks), dtype=object)
    return out, boxes_norm, vlm_resp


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
    idx = np.random.default_rng(stable_seed(str(visit_id), str(video_id), "origin_auto")).choice(n, size=m, replace=False)
    c_raw = _count_visible(scan_xyz_raw[idx], np.asarray(pose, np.float32), np.asarray(K, np.float32), int(w), int(h))
    c_tr = _count_visible(scan_xyz_trans[idx], np.asarray(pose, np.float32), np.asarray(K, np.float32), int(w), int(h))
    return scan_xyz_trans if c_tr >= c_raw else scan_xyz_raw


def _build_pix2pt_zbuffer(scan_xyz: np.ndarray, pose: np.ndarray, K: np.ndarray, w: int, h: int, max_points: int, seed: int):
    xyz = np.asarray(scan_xyz, np.float32)
    n = int(xyz.shape[0])
    orig_idx = np.arange(n, dtype=np.int32)

    if int(max_points) > 0 and n > int(max_points):
        rng = np.random.default_rng(int(seed) % (2**32))
        sel = rng.choice(n, size=int(max_points), replace=False)
        xyz = xyz[sel]
        orig_idx = orig_idx[sel]

    uv, cam_xyz = _project_world_to_cam_uv_xyz(xyz, np.asarray(pose, np.float32), np.asarray(K, np.float32))
    z = cam_xyz[:, 2]
    u = np.floor(uv[:, 0] + 0.5).astype(np.int32)
    v = np.floor(uv[:, 1] + 0.5).astype(np.int32)
    m = (z > 1e-6) & (u >= 0) & (u < int(w)) & (v >= 0) & (v < int(h))

    pix2pt = np.full((int(h), int(w)), -1, np.int32)
    if not np.any(m):
        return pix2pt

    u = u[m]
    v = v[m]
    z = z[m].astype(np.float32, copy=False)
    oi = orig_idx[m]

    lin = v.astype(np.int64) * int(w) + u.astype(np.int64)
    order = np.lexsort((z, lin))
    lin_s = lin[order]
    keep = np.concatenate([np.array([True]), lin_s[1:] != lin_s[:-1]])
    pick = order[keep]

    pix2pt[v[pick], u[pick]] = oi[pick].astype(np.int32, copy=False)
    return pix2pt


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


def _select_uniform_indices(n: int, k: int):
    n = int(n)
    k = int(k)
    if n <= 0 or k <= 0:
        return []
    if n <= k:
        return list(range(n))
    idx = np.linspace(0, n - 1, num=k)
    idx = np.unique(np.round(idx).astype(int))
    if int(idx.shape[0]) < k:
        extra = [i for i in range(n) if i not in set(idx.tolist())]
        idx = np.concatenate([idx, np.array(extra[: (k - int(idx.shape[0]))], dtype=int)], axis=0)
    return [int(x) for x in idx[:k].tolist()]


def _parse_rank_origin_name(name: str):
    m = re.match(r"rank_(\d+)_vid_(.+?)_t_(.+?)_origin\.(jpg|png)$", str(name))
    if not m:
        return None
    return {"rank": int(m.group(1)), "video_id": str(m.group(2)), "t": str(m.group(3))}


def _get_nearest_key(keys, t: str):
    try:
        tf = float(t)
    except Exception:
        return None
    best_k = None
    best_d = None
    for k in keys:
        try:
            kf = float(k)
        except Exception:
            continue
        d = abs(kf - tf)
        if best_d is None or d < best_d:
            best_d = d
            best_k = k
    return best_k


def _build_desc_text_map(best_dir: Path):
    best_dir = Path(best_dir)
    out = {}
    if not best_dir.exists():
        return out

    for sd in sorted([p for p in best_dir.iterdir() if p.is_dir()]):
        sp = sd / "summary.json"
        if not sp.exists():
            continue
        rows = json.loads(sp.read_text()).get("rows", []) or []
        scene = {}
        for r in rows:
            did = str(r.get("desc_id") or "")
            if not did:
                continue
            scene[did] = str(r.get("text") or "")
        out[str(sd.name)] = scene

    return out


def main():
    seed_everything(include_torch=True)
    default_data_root = "."
    default_best_dir = "."

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=default_data_root)
    ap.add_argument("--best_dir", default=default_best_dir)
    ap.add_argument("--out_dir", default="", help="Empty = best_dir")
    ap.add_argument("--visit_ids", default="", help="Empty = all visits under best_dir")
    ap.add_argument("--desc_id", default="", help="Empty = all descriptions")
    ap.add_argument("--max_descs", type=int, default=0, help="0 = no limit")

    ap.add_argument("--pose_source", default="colmap", choices=["colmap", "arkit"])
    ap.add_argument("--scan_mode", default="raw", choices=["raw", "transformed", "auto"])
    ap.add_argument("--hires", dest="hires", action="store_true")
    ap.add_argument("--lowres", dest="hires", action="store_false")
    ap.set_defaults(hires=True)

    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--num_frames", type=int, default=3)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max_points", type=int, default=0)

    ap.add_argument("--sam_ckpt", default="sam2.1_l.pt")
    ap.add_argument("--thinking", default="enabled", choices=["enabled", "disabled"])
    ap.add_argument("--vlm_tries", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4, help="Parallel VLM requests per image")
    ap.add_argument("--debug_vlm", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--strict", action="store_true", help="Raise exceptions instead of silently skipping failures")

    ap.add_argument("--overwrite", dest="overwrite", action="store_true")
    ap.add_argument("--no_overwrite", dest="overwrite", action="store_false")
    ap.set_defaults(overwrite=False)

    a = ap.parse_args()

    strict = bool(getattr(a, "strict", False))

    global _VLM_WORKERS
    _VLM_WORKERS = int(a.workers)

    best_dir = Path(a.best_dir)
    out_root = Path(a.out_dir) if str(a.out_dir).strip() else best_dir
    out_root.mkdir(parents=True, exist_ok=True)

    if str(a.visit_ids).strip():
        visits = [s.strip() for s in str(a.visit_ids).split(",") if s.strip()]
    else:
        visits = sorted([p.name for p in best_dir.iterdir() if p.is_dir()])

    p = DataParser(a.data_root)
    desc_text_map = _build_desc_text_map(best_dir)

    vlm = Doubao1_5ThinkingVisionPro_2(thinking_type=str(a.thinking))
    sam = SAM(str(a.sam_ckpt))

    verbose = not bool(a.quiet)
    done_desc = 0

    stats = {
        "visits": 0,
        "desc_dirs": 0,
        "desc_processed": 0,
        "frames_selected": 0,
        "frames_processed": 0,
        "skip_desc_no_origin": 0,
        "skip_desc_bad_name": 0,
        "skip_frame_bad_image": 0,
        "skip_frame_no_pose_or_K": 0,
        "skip_frame_read_K_fail": 0,
        "skip_frame_npz_load_fail": 0,
        "skip_frame_bad_proc": 0,
    }

    if verbose:
        print(f"best_dir={best_dir}")
        print(f"out_dir={out_root}")
        print(f"visits={len(visits)}")

    for visit_id in visits:
        scene_dir = best_dir / str(visit_id)
        if not scene_dir.exists():
            continue
        stats["visits"] += 1
        if verbose:
            print(f"visit={visit_id}")

        try:
            pcd = p.get_laser_scan(str(visit_id))
            scan_xyz_raw = np.asarray(pcd.points).astype(np.float32)
        except Exception as e:
            if strict:
                raise
            scan_xyz_raw = np.zeros((1, 3), np.float32)

        for desc_dir in sorted([d for d in scene_dir.iterdir() if d.is_dir()]):
            stats["desc_dirs"] += 1
            parts = str(desc_dir.name).split("_", 1)
            if len(parts) < 2 or (not parts[0].strip()):
                stats["skip_desc_bad_name"] += 1
                continue
            desc_id = str(parts[0]).strip()
            if str(a.desc_id).strip() and desc_id != str(a.desc_id).strip():
                continue

            if int(a.max_descs) > 0 and int(done_desc) >= int(a.max_descs):
                return

            desc_text = (desc_text_map.get(str(visit_id)) or {}).get(str(desc_id))
            if desc_text is None:
                desc_text = ""

            origin_imgs = []
            for ip in desc_dir.iterdir():
                if not ip.is_file():
                    continue
                info = _parse_rank_origin_name(ip.name)
                if info is None:
                    continue
                origin_imgs.append((info["rank"], ip, info))

            if not origin_imgs:
                stats["skip_desc_no_origin"] += 1
                continue

            if verbose:
                print(f"  desc_text={desc_text} frames_in_dir={len(origin_imgs)}")

            origin_imgs.sort(key=lambda x: int(x[0]))
            origin_imgs = origin_imgs[: max(1, int(a.topk))]
            sel_idx = _select_uniform_indices(len(origin_imgs), int(a.num_frames))

            k_asset = "hires_wide_intrinsics" if bool(a.hires) else "lowres_wide_intrinsics"

            stats["frames_selected"] += int(len(sel_idx))
            for i in sel_idx:
                rank_i, img_path, info = origin_imgs[int(i)]
                stats["frames_processed"] += 1
                frame_key = f"rank_{int(rank_i):02d}_vid_{info['video_id']}_t_{info['t']}"
                frame_dir = out_root / str(visit_id) / desc_dir.name / "origin_vlm_sam2_proj" / frame_key
                frame_dir.mkdir(parents=True, exist_ok=True)

                img_copy_path = frame_dir / "image.jpg"
                if (not img_copy_path.exists()) or bool(a.overwrite):
                    try:
                        shutil.copy2(str(img_path), str(img_copy_path))
                    except Exception:
                        shutil.copy(str(img_path), str(img_copy_path))

                try:
                    img0 = Image.open(str(img_copy_path)).convert("RGB")
                    ow, oh = img0.size
                except Exception:
                    stats["skip_frame_bad_image"] += 1
                    continue

                video_id = str(info["video_id"])
                t = str(info["t"])

                try:
                    ks = p.get_camera_intrinsics(str(visit_id), str(video_id), k_asset)
                    k_path = ks.get(t)
                    if not k_path:
                        kt = _get_nearest_key(list(ks.keys()), t)
                        k_path = ks.get(kt) if kt is not None else None
                except Exception as e:
                    if strict:
                        raise
                    k_path = None

                try:
                    poses = p.get_camera_trajectory(str(visit_id), str(video_id), pose_source=str(a.pose_source))
                    pose0 = p.get_nearest_pose(t, poses)
                except Exception as e:
                    if strict:
                        raise
                    pose0 = None

                if k_path is None or pose0 is None:
                    stats["skip_frame_no_pose_or_K"] += 1
                    _atomic_json(
                        frame_dir / "frame_meta.json",
                        {
                            "error": "missing_pose_or_intrinsics",
                            "visit_id": str(visit_id),
                            "desc_id": str(desc_id),
                            "video_id": video_id,
                            "t": t,
                            "image_path": str(img_path),
                        },
                    )
                    continue

                try:
                    w0, h0, *_ = p.read_camera_intrinsics(k_path, format="tuple")
                    K0 = p.read_camera_intrinsics(k_path, format="matrix").astype(np.float32)
                except Exception:
                    stats["skip_frame_read_K_fail"] += 1
                    _atomic_json(
                        frame_dir / "frame_meta.json",
                        {
                            "error": "failed_read_intrinsics",
                            "visit_id": str(visit_id),
                            "desc_id": str(desc_id),
                            "video_id": video_id,
                            "t": t,
                            "k_path": str(k_path),
                            "image_path": str(img_path),
                        },
                    )
                    continue

                if int(w0) > 0 and int(h0) > 0 and (int(w0) != int(ow) or int(h0) != int(oh)):
                    sx0 = float(ow) / float(w0)
                    sy0 = float(oh) / float(h0)
                    K0 = _scale_intrinsics(K0, sx0, sy0)

                proc_w = max(1, int(round(float(ow) * float(a.scale))))
                proc_h = max(1, int(round(float(oh) * float(a.scale))))
                sx1 = float(proc_w) / float(ow)
                sy1 = float(proc_h) / float(oh)
                Kp = _scale_intrinsics(K0, sx1, sy1)

                pose0 = np.asarray(pose0, np.float32).reshape(4, 4)

                scan_xyz = _pick_scan_xyz_by_mode(
                    p,
                    str(visit_id),
                    str(video_id),
                    np.asarray(scan_xyz_raw, np.float32),
                    str(a.scan_mode),
                    pose0,
                    Kp,
                    int(proc_w),
                    int(proc_h),
                )

                seed = stable_seed("origin_proj", str(visit_id), str(desc_id), frame_key)

                pix2pt_path = frame_dir / "pix2pt.npy"
                if (not pix2pt_path.exists()) or bool(a.overwrite):
                    pix2pt = _build_pix2pt_zbuffer(scan_xyz, pose0, Kp, int(proc_w), int(proc_h), int(a.max_points), int(seed))
                    np.save(str(pix2pt_path), np.asarray(pix2pt, dtype=np.int32))
                else:
                    try:
                        pix2pt = np.load(str(pix2pt_path))
                    except Exception:
                        pix2pt = _build_pix2pt_zbuffer(scan_xyz, pose0, Kp, int(proc_w), int(proc_h), int(a.max_points), int(seed))
                        np.save(str(pix2pt_path), np.asarray(pix2pt, dtype=np.int32))

                meta = {
                    "visit_id": str(visit_id),
                    "desc_id": str(desc_id),
                    "desc_text": str(desc_text),
                    "frame_key": frame_key,
                    "rank": int(rank_i),
                    "video_id": str(video_id),
                    "t": str(t),
                    "image_path": str(img_path),
                    "image_copy": str(img_copy_path),
                    "k_path": str(k_path),
                    "pose": pose0.astype(float).tolist(),
                    "K_proc": Kp.astype(float).tolist(),
                    "proc_width": int(proc_w),
                    "proc_height": int(proc_h),
                    "scan_mode": str(a.scan_mode),
                    "pose_source": str(a.pose_source),
                }
                _atomic_json(frame_dir / "frame_meta.json", meta)

                out_npz = frame_dir / "sam2.npz"

                need_sam_reason = ""
                if bool(a.overwrite):
                    need_sam = True
                    need_sam_reason = "overwrite"
                elif not out_npz.exists():
                    need_sam = True
                    need_sam_reason = "missing_npz"
                else:
                    need_sam = False

                if not need_sam:
                    try:
                        d0 = np.load(out_npz, allow_pickle=True)
                        boxes0 = np.asarray(d0.get("boxes", np.zeros((0, 4), np.float32)))
                        mr0 = d0.get("mask_rles", None)
                        empty0 = (int(boxes0.shape[0]) == 0) or (mr0 is None) or (len(mr0) == 0)
                        if bool(empty0):
                            need_sam = True
                            need_sam_reason = "empty_npz"
                    except Exception as e:
                        need_sam = True
                        need_sam_reason = f"npz_load_fail:{e}"

                if verbose:
                    if need_sam:
                        print(f"    sam2: run ({need_sam_reason})")
                    else:
                        print("    sam2: cache hit")

                if need_sam:
                    r2, vlm_boxes, vlm_resp = _infer_one(str(img_copy_path), vlm, sam, str(desc_text), float(a.scale), int(a.vlm_tries), bool(a.debug_vlm))

                    with open(frame_dir / "vlm_response.txt", "w") as f:
                        f.write(str(vlm_resp or ""))
                    _atomic_json(frame_dir / "vlm_boxes.json", vlm_boxes)

                    if verbose:
                        s = str(vlm_resp or "")
                        if len(s) > 3000:
                            s = s[:3000] + "\n...<truncated>...\n"
                        print(f"\n[VLM raw] visit={visit_id} desc_id={desc_id} frame={frame_key}\n{s}\n")

                    prompt_text = str(desc_text).strip() or str(desc_id)
                    prompts = [prompt_text]
                    prompt_names = np.array([prompt_text] * int(r2["prompt_ids"].shape[0]), dtype=object)
                    prompt_group_names = np.array(["desc"] * int(prompt_names.shape[0]), dtype=object)

                    _atomic_npz(
                        out_npz,
                        image_path=str(img_copy_path),
                        pix2pt_path=str(pix2pt_path),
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

                try:
                    data = np.load(out_npz, allow_pickle=True)
                except Exception:
                    stats["skip_frame_npz_load_fail"] += 1
                    continue

                proc_w2 = int(data.get("proc_width", 0))
                proc_h2 = int(data.get("proc_height", 0))
                if proc_w2 <= 0 or proc_h2 <= 0:
                    stats["skip_frame_bad_proc"] += 1
                    continue

                pix2pt_hw = np.asarray(pix2pt, dtype=np.int32)
                if (int(pix2pt_hw.shape[1]), int(pix2pt_hw.shape[0])) != (int(proc_w2), int(proc_h2)):
                    pix2pt_hw = cv2.resize(pix2pt_hw, (int(proc_w2), int(proc_h2)), interpolation=cv2.INTER_NEAREST).astype(np.int32)

                pix2pt_flat = pix2pt_hw.reshape(-1)

                mask_w = int(data.get("mask_width", proc_w2))
                mask_h = int(data.get("mask_height", proc_h2))
                masks = _decode_mask_rles_to_bool(data.get("mask_rles", None), int(mask_h), int(mask_w))
                if (int(mask_w), int(mask_h)) != (int(proc_w2), int(proc_h2)):
                    masks = _resize_bool_masks_nearest(masks, int(proc_w2), int(proc_h2))

                boxes = np.asarray(data.get("boxes", np.zeros((0, 4), np.float32)), dtype=np.float32)
                scores = np.asarray(data.get("scores", np.zeros((0,), np.float32)), dtype=np.float32)

                candidates = []
                scan_n = int(scan_xyz_raw.shape[0])

                for mi in range(int(masks.shape[0])):
                    msk = masks[mi]
                    if msk is None or msk.size == 0:
                        continue
                    hit = pix2pt_flat[msk.reshape(-1)]
                    hit = hit[hit >= 0]
                    if hit.size == 0:
                        continue
                    hit = np.unique(hit.astype(np.int64, copy=False))
                    hit = hit[(hit >= 0) & (hit < int(scan_n))]
                    if hit.size == 0:
                        continue

                    candidates.append(
                        {
                            "mask_i": int(mi),
                            "score": float(scores[mi]) if mi < int(scores.shape[0]) else 0.0,
                            "bbox": boxes[mi].astype(np.float32).tolist() if mi < int(boxes.shape[0]) else [0.0, 0.0, 0.0, 0.0],
                            "point_indices": hit.tolist(),
                            "num_points": int(hit.size),
                        }
                    )

                _atomic_json(
                    frame_dir / "projected_candidates.json",
                    {
                        "visit_id": str(visit_id),
                        "desc_id": str(desc_id),
                        "desc_text": str(desc_text),
                        "frame_key": frame_key,
                        "candidates": candidates,
                    },
                )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            done_desc += 1
            stats["desc_processed"] += 1
            if int(a.max_descs) > 0 and done_desc >= int(a.max_descs):
                if verbose:
                    print("max_descs reached")
                if verbose:
                    print(json.dumps(stats, indent=2))
                return

    if verbose:
        print("done")
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()