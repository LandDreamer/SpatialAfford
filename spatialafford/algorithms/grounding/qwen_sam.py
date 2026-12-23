from spatialafford.randomness import stable_seed, seed_everything
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

_CODE = Path(
    os.environ.get(
        "SPATIALAFFORD_CODE_ROOT",
        ".",
    )
).resolve()

from spatialafford.data.scenefun3d.data_parser import DataParser
from spatialafford.io import PROJECTION_DIR
import time

_PACK_ROOT = Path(__file__).resolve().parents[2]
if str(_PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACK_ROOT))
from qwen_backend import LocalQwenVLM
import projection as hal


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


def _to_xyxy_norm1000(box, w: int, h: int):
    px = _to_xyxy_pixels(box, int(w), int(h))
    if px is None:
        return None
    x1, y1, x2, y2 = px
    ww = float(max(1, int(w)))
    hh = float(max(1, int(h)))
    return [
        (float(x1) / ww) * 1000.0,
        (float(y1) / hh) * 1000.0,
        (float(x2) / ww) * 1000.0,
        (float(y2) / hh) * 1000.0,
    ]


def _qwen_prompt_boxes(target_object: str) -> str:
    schema = '{"boxes":[{"label":"<string>","box":[x1,y1,x2,y2],"confidence":0.0-1.0}, ...]}'
    return (
        f"Locate the target interactable part (e.g. knobs, handles, switches, latches) that matches the query ({target_object}) in the image and return the best possible bounding box(es).\n"
        "The target should be the local interactable part itself, not the whole object unless the whole object is explicitly the actionable part.\n"
        "Double check carefully before returning any box. Verify that the candidate is truly the queried part, that it is visually present in the current view, and that its local appearance and surrounding context are consistent with the query.\n"
        "Reject boxes on the whole object body, nearby but irrelevant objects, broad background regions, or parts that only loosely match the query. If multiple candidates exist, prefer the most precise and semantically correct interactable part.\n"
        "When uncertain, when the target part is occluded, too small, too blurry, or the evidence is weak, return no box.\n"
        "Return JSON only (no extra text, no markdown).\n"
        f"Output schema: {schema}\n"
        'If not found, return {"boxes":[]}.\n'
    )


def _extract_valid_boxes_from_obj(obj, w: int, h: int, target_object: str, pred_i: int):
    if not isinstance(obj, dict):
        return None

    if "boxes" in obj:
        items = obj.get("boxes", None)
        if not isinstance(items, list):
            return None
        if len(items) == 0:
            return []

        out = []
        for it in items:
            if not isinstance(it, dict):
                continue

            b = it.get("box", None)
            if not isinstance(b, (list, tuple)) or len(b) < 4:
                continue

            b4 = list(b)[:4]
            try:
                ok = _to_xyxy_norm1000(b4, int(w), int(h))
            except Exception:
                ok = None
            if ok is None:
                continue

            try:
                conf = float(it.get("confidence", 0.0) or 0.0)
            except Exception:
                conf = 0.0
            if not np.isfinite(conf):
                conf = 0.0
            conf = max(0.0, min(1.0, conf))

            out.append(
                {
                    "pred_i": int(pred_i),
                    "label": it.get("label", target_object),
                    "box": ok,
                    "confidence": float(conf),
                }
            )

        return out if out else None

    if "box" in obj:
        b = obj.get("box", None)
        if not isinstance(b, (list, tuple)) or len(b) < 4:
            return None

        b4 = list(b)[:4]
        try:
            ok = _to_xyxy_norm1000(b4, int(w), int(h))
        except Exception:
            ok = None
        if ok is None:
            return None

        try:
            conf = float(obj.get("confidence", 0.0) or 0.0)
        except Exception:
            conf = 0.0
        if not np.isfinite(conf):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))

        return [
            {
                "pred_i": int(pred_i),
                "label": obj.get("label", target_object),
                "box": ok,
                "confidence": float(conf),
            }
        ]

    return None


def _qwen_find_boxes(
    vlm: LocalQwenVLM,
    img_rgb: np.ndarray,
    target_object: str,
    pred_num: int,
    tries: int,
    disable_thinking: bool,
):
    prompt = _qwen_prompt_boxes(str(target_object))

    all_boxes = []
    all_resps = []
    last_resp = ""

    h, w = img_rgb.shape[:2]

    for pred_i in range(max(1, int(pred_num))):
        parsed_boxes = []
        parsed_ok = False

        for try_i in range(max(1, int(tries))):
            
            resp = vlm.get_result(prompt, images=img_rgb, disable_thinking=bool(disable_thinking))
            
            last_resp = str(resp or "")
            obj = _parse_json_loose(last_resp)


            parsed = _extract_valid_boxes_from_obj(obj, int(w), int(h), str(target_object), int(pred_i))
            if parsed is None:
                print(f"retry_qwen pred{int(pred_i) + 1} {int(try_i) + 1}/{int(tries)}")
                continue

            parsed_ok = True
            parsed_boxes = list(parsed)
            parsed_boxes = sorted(parsed_boxes, key=lambda x: x.get("confidence", 0.0), reverse=True)
            break

        if not parsed_ok:
            parsed_boxes = []

        all_resps.append(str(last_resp or ""))
        all_boxes.extend(parsed_boxes)

    return all_boxes, all_resps, prompt


def main():
    seed_everything(include_torch=True)
    ap = argparse.ArgumentParser()

    ap.add_argument("--data_root", default=".")
    ap.add_argument(
        "--pick_dir",
        default=".",
        help="Directory of selected frames. Leave visit_ids and desc_id empty to process all queries.",
    )
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--proj_dirname", default=PROJECTION_DIR)
    ap.add_argument("--visit_ids", default="")
    ap.add_argument("--max_scenes", type=int, default=0, help="Only process first N scenes. 0 = no limit")
    ap.add_argument("--desc_id", default="")

    ap.add_argument("--pose_source", default="colmap", choices=["colmap", "arkit"])
    ap.add_argument("--scan_mode", default="raw", choices=["raw", "transformed", "auto"])
    ap.add_argument("--hires", dest="hires", action="store_true")
    ap.add_argument("--lowres", dest="hires", action="store_false")
    ap.set_defaults(hires=True)

    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--num_frames", type=int, default=10)
    ap.add_argument("--select_strategy", default="top", choices=["top", "uniform"])
    ap.add_argument(
        "--rk_list",
        default="",
        help="Ranks to run. Supports comma/space separated ints and inclusive ranges like '15-20' (e.g. '1,3,5-8'). Empty = select by select_strategy/num_frames",
    )

    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max_points", type=int, default=0)

    ap.add_argument("--sam_ckpt", default="sam2.1_l.pt")
    ap.add_argument("--sam_backend", default="sam2", choices=["sam2", "sam31"])
    ap.add_argument("--sam31_code", default=".")
    ap.add_argument("--sam31_checkpoint", default=".")
    ap.add_argument("--sam31_max_num_objects", type=int, default=128)
    ap.add_argument("--sam31_multiplex_count", type=int, default=16)
    ap.add_argument("--sam31_output_prob_thresh", type=float, default=0.0)
    ap.add_argument("--sam31_text_prompt", default="label", choices=["none", "label", "target"])
    ap.add_argument(
        "--sam31_prompt_mode",
        default="box",
        choices=["box", "point", "instance_box"],
    )

    ap.add_argument("--llm_pkl", default=".")
    ap.add_argument("--use_llm_func_obj", dest="use_llm_func_obj", action="store_true")
    ap.add_argument("--no_llm_func_obj", dest="use_llm_func_obj", action="store_false")
    ap.set_defaults(use_llm_func_obj=False)

    ap.add_argument("--func_obj", default="interactable part")

    ap.add_argument("--qwen_model", default="qwen3-vl-8b-thinking")
    ap.add_argument("--qwen_port", type=int, default=8000)
    ap.add_argument("--qwen_max_tokens", type=int, default=2000)
    ap.add_argument("--qwen_timeout", type=int, default=3600)
    ap.add_argument("--qwen_temperature", type=float, default=0.0)
    ap.add_argument("--qwen_thinking_type", default="enabled", choices=["enabled", "disabled"])
    ap.add_argument("--qwen_disable_thinking", dest="qwen_disable_thinking", action="store_true")
    ap.add_argument("--qwen_enable_thinking", dest="qwen_disable_thinking", action="store_false")
    ap.set_defaults(qwen_disable_thinking=False)
    ap.add_argument("--qwen_tries", type=int, default=5)
    ap.add_argument("--qwen_pred_num", type=int, default=1)
    ap.add_argument(
        "--qwen_replay_proj_dirname",
        default="",
        help="Reuse Qwen boxes/responses from this projection directory under pick_dir; isolates SAM backends.",
    )

    ap.add_argument("--molmo_pred_num", type=int, default=None)
    ap.add_argument("--molmo_point_retries", type=int, default=None)

    ap.add_argument("--overwrite", dest="overwrite", action="store_true")
    ap.add_argument("--no_overwrite", dest="overwrite", action="store_false")
    ap.add_argument("--time_sleep", type=int, default=0)
    ap.set_defaults(overwrite=False)

    a = ap.parse_args()

    time.sleep(a.time_sleep)

    pick_dir = Path(a.pick_dir)
    out_root = Path(a.out_dir) if str(a.out_dir).strip() else pick_dir
    out_root.mkdir(parents=True, exist_ok=True)

    if str(a.visit_ids).strip():
        visits = [s.strip() for s in str(a.visit_ids).split(",") if s.strip()]
    else:
        visits = sorted([p.name for p in pick_dir.iterdir() if p.is_dir()])

    if int(getattr(a, "max_scenes", 0)) > 0:
        visits = visits[: int(a.max_scenes)]

    p = DataParser(a.data_root)
    llm_data = hal.load_llm_data(str(a.llm_pkl)) if bool(a.use_llm_func_obj) else None

    vlm = LocalQwenVLM(
        model=str(a.qwen_model),
        port=int(a.qwen_port),
        max_tokens=int(a.qwen_max_tokens),
        thinking_type=str(a.qwen_thinking_type),
        timeout=int(a.qwen_timeout),
        temperature=float(a.qwen_temperature),
    )
    if str(a.sam_backend) == "sam31":
        from sam31_box_segmentor import SAM31BoxSegmentor

        sam = SAM31BoxSegmentor(
            sam3_code=str(a.sam31_code),
            checkpoint=str(a.sam31_checkpoint),
            max_num_objects=int(a.sam31_max_num_objects),
            multiplex_count=int(a.sam31_multiplex_count),
            output_prob_thresh=float(a.sam31_output_prob_thresh),
        )
    else:
        from ultralytics import SAM

        sam = SAM(str(a.sam_ckpt))

    total_desc = 0
    for visit_id in visits:
        scene_dir = pick_dir / str(visit_id)
        if not scene_dir.exists():
            continue

        sp = scene_dir / "summary.json"
        if sp.is_file():
            try:
                rows = json.loads(sp.read_text()).get("rows", []) or []
            except Exception:
                rows = []
            for r in rows:
                rr = r if isinstance(r, dict) else {}
                did = str(rr.get("desc_id") or "").strip()
                if not did:
                    continue
                if str(a.desc_id).strip() and did != str(a.desc_id).strip():
                    continue
                total_desc += 1
        else:
            for desc_dir in scene_dir.iterdir():
                if not desc_dir.is_dir():
                    continue
                parts = str(desc_dir.name).split("_", 1)
                if not parts or (not parts[0].strip()):
                    continue
                did = str(parts[0]).strip()
                if str(a.desc_id).strip() and did != str(a.desc_id).strip():
                    continue
                total_desc += 1

    pbar = tqdm(total=total_desc, desc="qwen_sam2", unit="desc")

    for visit_id in visits:
        scene_dir = pick_dir / str(visit_id)
        if not scene_dir.exists():
            continue

        try:
            pcd = p.get_laser_scan(str(visit_id))
            scan_xyz_raw = np.asarray(pcd.points).astype(np.float32)
        except Exception:
            scan_xyz_raw = np.zeros((1, 3), np.float32)

        k_asset = "hires_wide_intrinsics" if bool(a.hires) else "lowres_wide_intrinsics"

        sp = scene_dir / "summary.json"
        if sp.is_file():
            try:
                rows = json.loads(sp.read_text()).get("rows", []) or []
            except Exception:
                rows = []

            desc_units = []
            for r in rows:
                rr = r if isinstance(r, dict) else {}
                desc_id = str(rr.get("desc_id") or "").strip()
                if not desc_id:
                    continue
                if str(a.desc_id).strip() and desc_id != str(a.desc_id).strip():
                    continue

                desc_text = str(rr.get("text") or "")
                name_suffix = hal.safe_name(desc_text, 80)
                desc_dir_name = f"{desc_id}_{name_suffix}" if name_suffix else str(desc_id)
                desc_dir = scene_dir / str(desc_dir_name)
                desc_dir.mkdir(parents=True, exist_ok=True)

                frames = hal.frames_from_summary_row(rr)
                if not frames:
                    continue
                desc_units.append((desc_id, desc_text, desc_dir, frames))
        else:
            desc_units = []
            for desc_dir in sorted([d for d in scene_dir.iterdir() if d.is_dir()]):
                parts = str(desc_dir.name).split("_", 1)
                if not parts or (not parts[0].strip()):
                    continue
                desc_id = str(parts[0]).strip()
                if str(a.desc_id).strip() and desc_id != str(a.desc_id).strip():
                    continue

                desc_text = parts[1].replace("_", " ") if len(parts) > 1 else ""
                frames = hal.list_picked_frames(desc_dir)
                if not frames:
                    continue
                desc_units.append((desc_id, desc_text, desc_dir, frames))

        for desc_id, desc_text, desc_dir, frames in desc_units:
            prompt_text = str(desc_text).strip() or str(desc_id)
            pbar.update(1)

            ranks_to_run = hal.parse_rk_list(getattr(a, "rk_list", ""))
            if ranks_to_run:
                by_rank = {}
                for fr0 in frames:
                    rk0 = int(fr0.get("rank", -1))
                    if rk0 >= 1 and rk0 not in by_rank:
                        by_rank[rk0] = fr0
                frames_to_run = [by_rank[rk] for rk in ranks_to_run if rk in by_rank]
            else:
                frames = frames[: max(1, int(a.topk))]
                if str(a.select_strategy) == "uniform":
                    sel_idx = hal.select_uniform_indices(len(frames), int(a.num_frames))
                else:
                    sel_idx = list(range(min(int(a.num_frames), len(frames))))
                frames_to_run = [frames[int(i)] for i in sel_idx]

            for fr in frames_to_run:
                rank_i = int(fr["rank"])
                video_id = str(fr["video_id"])
                t = str(fr["t"])
                picked_img = Path(str(fr["image_path"]))

                frame_key = f"rank_{rank_i:02d}_vid_{video_id}_t_{t}"
                frame_dir = out_root / str(visit_id) / desc_dir.name / str(a.proj_dirname) / frame_key
                frame_dir.mkdir(parents=True, exist_ok=True)

                proj_json = frame_dir / "projected_candidates.json"
                if proj_json.exists() and (not bool(a.overwrite)):
                    continue

                try:
                    img0 = Image.open(str(picked_img)).convert("RGB")
                    ow, oh = img0.size
                except Exception as e:
                    hal.atomic_json(
                        proj_json,
                        {
                            "error": "failed_open_image",
                            "visit_id": str(visit_id),
                            "desc_id": str(desc_id),
                            "desc_text": str(desc_text),
                            "frame_key": str(frame_key),
                            "rank": int(rank_i),
                            "video_id": str(video_id),
                            "t": str(t),
                            "image_path": str(picked_img),
                            "detail": str(e),
                            "candidates": [],
                        },
                    )
                    continue

                try:
                    ks = p.get_camera_intrinsics(str(visit_id), str(video_id), k_asset)
                    k_path = ks.get(t) or ks.get(hal.get_nearest_key(list(ks.keys()), t) or "")
                except Exception:
                    k_path = None

                try:
                    poses = p.get_camera_trajectory(str(visit_id), str(video_id), pose_source=str(a.pose_source))
                    pose0 = p.get_nearest_pose(t, poses)
                except Exception:
                    pose0 = None

                if k_path is None or pose0 is None:
                    hal.atomic_json(
                        proj_json,
                        {
                            "error": "missing_pose_or_intrinsics",
                            "visit_id": str(visit_id),
                            "desc_id": str(desc_id),
                            "desc_text": str(desc_text),
                            "frame_key": str(frame_key),
                            "rank": int(rank_i),
                            "video_id": str(video_id),
                            "t": str(t),
                            "image_path": str(picked_img),
                            "k_path": "" if k_path is None else str(k_path),
                            "pose": None if pose0 is None else np.asarray(pose0).reshape(4, 4).astype(float).tolist(),
                            "candidates": [],
                        },
                    )
                    continue

                try:
                    w0, h0, *_ = p.read_camera_intrinsics(k_path, format="tuple")
                    K0 = p.read_camera_intrinsics(k_path, format="matrix").astype(np.float32)
                except Exception as e:
                    hal.atomic_json(
                        proj_json,
                        {
                            "error": "failed_read_intrinsics",
                            "visit_id": str(visit_id),
                            "desc_id": str(desc_id),
                            "desc_text": str(desc_text),
                            "frame_key": str(frame_key),
                            "rank": int(rank_i),
                            "video_id": str(video_id),
                            "t": str(t),
                            "image_path": str(picked_img),
                            "k_path": str(k_path),
                            "detail": str(e),
                            "candidates": [],
                        },
                    )
                    continue

                if int(w0) > 0 and int(h0) > 0 and (int(w0) != int(ow) or int(h0) != int(oh)):
                    K0 = hal.scale_intrinsics(K0, float(ow) / float(w0), float(oh) / float(h0))

                proc_w = max(1, int(round(float(ow) * float(a.scale))))
                proc_h = max(1, int(round(float(oh) * float(a.scale))))
                Kp = hal.scale_intrinsics(K0, float(proc_w) / float(ow), float(proc_h) / float(oh))
                pose0 = np.asarray(pose0, np.float32).reshape(4, 4)

                scan_xyz = hal.pick_scan_xyz_by_mode(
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

                seed = stable_seed("qwen_proj", str(visit_id), str(desc_id), frame_key)
                pix2pt = hal.build_pix2pt_zbuffer(scan_xyz, pose0, Kp, int(proc_w), int(proc_h), int(a.max_points), int(seed))
                pix2pt_flat = np.asarray(pix2pt, np.int32).reshape(-1)

                img_proc = img0.resize((int(proc_w), int(proc_h)), Image.BILINEAR) if float(a.scale) != 1.0 else img0
                img_rgb = np.asarray(img_proc)

                func_obj = hal.get_func_obj(str(visit_id), str(desc_id), llm_data, str(a.func_obj))
                target_object = f"{func_obj} to {prompt_text}" if str(func_obj).strip() else str(prompt_text)

                qwen_pred_num = int(getattr(a, "qwen_pred_num", 1))
                if getattr(a, "molmo_pred_num", None) is not None:
                    qwen_pred_num = int(a.molmo_pred_num)

                qwen_tries = int(getattr(a, "qwen_tries", 10))
                if getattr(a, "molmo_point_retries", None) is not None:
                    qwen_tries = int(a.molmo_point_retries)

                replay_json = None
                if str(a.qwen_replay_proj_dirname).strip():
                    replay_json = (
                        desc_dir / str(a.qwen_replay_proj_dirname).strip() / frame_key
                        / "projected_candidates.json"
                    )
                qwen_error = ""
                if replay_json is not None and replay_json.is_file():
                    replay = json.loads(replay_json.read_text(encoding="utf-8"))
                    qwen_boxes = list(replay.get("qwen_boxes") or [])
                    qwen_resps = list(replay.get("qwen_responses") or [])
                    qwen_prompt = str(replay.get("qwen_prompt") or _qwen_prompt_boxes(str(target_object)))
                else:
                    try:
                        qwen_boxes, qwen_resps, qwen_prompt = _qwen_find_boxes(
                            vlm,
                            img_rgb,
                            target_object,
                            pred_num=int(qwen_pred_num),
                            tries=int(qwen_tries),
                            disable_thinking=bool(a.qwen_disable_thinking),
                        )
                    except Exception as exc:
                        # A single VLM timeout must not abort the remaining
                        # views of a query. Persist an invalid frame record so
                        # lift can ignore it and continue voting valid views.
                        qwen_boxes = []
                        qwen_resps = []
                        qwen_prompt = _qwen_prompt_boxes(str(target_object))
                        qwen_error = f"{type(exc).__name__}: {exc}"
                        print(
                            f"[qwen_frame_error] visit={visit_id} desc={desc_id} "
                            f"frame={frame_key}: {qwen_error}",
                            flush=True,
                        )

                bboxes = []
                box_meta = []
                for it in qwen_boxes:
                    bb = _to_xyxy_pixels(it.get("box"), int(proc_w), int(proc_h))
                    if bb is None:
                        continue
                    bboxes.append([int(round(bb[0])), int(round(bb[1])), int(round(bb[2])), int(round(bb[3]))])
                    box_meta.append(it)

                masks01 = []
                boxes_out = []
                scores_out = []

                if bboxes:
                    if str(a.sam_backend) == "sam31":
                        if str(a.sam31_text_prompt) == "label":
                            sam31_text_prompt = str(box_meta[0].get("label", "")) if box_meta else ""
                        elif str(a.sam31_text_prompt) == "target":
                            sam31_text_prompt = str(target_object)
                        else:
                            sam31_text_prompt = ""
                        masks01, boxes_out, scores_out = sam.segment(
                            img_rgb,
                            bboxes,
                            text_prompt=sam31_text_prompt,
                            prompt_mode=str(a.sam31_prompt_mode),
                        )
                    else:
                        bgr = img_rgb[:, :, ::-1].copy()
                        results = sam(bgr, bboxes=bboxes)
                        r0 = results[0] if results else None
                        masks_t = getattr(getattr(r0, "masks", None), "data", None) if r0 is not None else None
                        boxes_t = getattr(getattr(r0, "boxes", None), "data", None) if r0 is not None else None

                        if masks_t is not None:
                            masks_np = masks_t.detach().cpu().numpy()
                            if masks_np.ndim == 4:
                                masks_np = masks_np[:, 0]
                            masks01 = (masks_np > 0.5)

                        if boxes_t is not None:
                            bd = boxes_t.detach().cpu().numpy()
                            if bd.ndim == 2 and bd.shape[1] >= 4:
                                boxes_out = bd[:, :4].astype(np.float32, copy=False)
                                if bd.shape[1] >= 5:
                                    scores_out = bd[:, 4].astype(np.float32, copy=False)
                                else:
                                    scores_out = np.ones((int(bd.shape[0]),), np.float32)

                candidates = []
                scan_n = int(scan_xyz_raw.shape[0])

                if isinstance(masks01, np.ndarray) and masks01.size:
                    n = int(masks01.shape[0])
                    for mi in range(n):
                        msk = masks01[mi]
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

                        bbox = [0.0, 0.0, 0.0, 0.0]
                        if isinstance(boxes_out, np.ndarray) and mi < int(boxes_out.shape[0]):
                            bbox = boxes_out[mi].astype(np.float32).tolist()
                        elif mi < len(bboxes):
                            bbox = [float(x) for x in bboxes[mi]]

                        score = 0.0
                        if isinstance(scores_out, np.ndarray) and mi < int(scores_out.shape[0]):
                            score = float(scores_out[mi])
                        elif mi < len(box_meta):
                            score = float(box_meta[mi].get("confidence", 0.0) or 0.0)

                        cand = {
                            "mask_i": int(mi),
                            "score": float(score),
                            "bbox": bbox,
                            "point_indices": hit.tolist(),
                            "num_points": int(hit.size),
                        }
                        if mi < len(box_meta):
                            cand["vlm"] = {
                                "label": str(box_meta[mi].get("label", "")),
                                "box": box_meta[mi].get("box"),
                                "confidence": float(box_meta[mi].get("confidence", 0.0) or 0.0),
                            }
                        candidates.append(cand)

                hal.atomic_json(
                    proj_json,
                    {
                        "visit_id": str(visit_id),
                        "desc_id": str(desc_id),
                        "desc_text": str(desc_text),
                        "frame_key": str(frame_key),
                        "rank": int(rank_i),
                        "video_id": str(video_id),
                        "t": str(t),
                        "image_path": str(picked_img),
                        "qwen_model": str(a.qwen_model),
                        "sam_backend": str(a.sam_backend),
                        "sam_checkpoint": str(a.sam31_checkpoint if str(a.sam_backend) == "sam31" else a.sam_ckpt),
                        "sam31_text_prompt_mode": str(a.sam31_text_prompt),
                        "sam31_prompt_mode": str(a.sam31_prompt_mode),
                        "qwen_prompt": str(qwen_prompt),
                        "qwen_pred_num": int(qwen_pred_num),
                        "qwen_tries": int(qwen_tries),
                        "qwen_temperature": float(a.qwen_temperature),
                        "error": str(qwen_error),
                        "qwen_replay_source": str(replay_json) if replay_json is not None and replay_json.is_file() else "",
                        "qwen_responses": list(qwen_resps),
                        "qwen_boxes": qwen_boxes,
                        "candidates": candidates,
                    },
                )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    pbar.close()


if __name__ == "__main__":
    
    torch.set_grad_enabled(False)
    main()
