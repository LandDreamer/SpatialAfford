from spatialafford.randomness import stable_seed, seed_everything
import argparse, json, re, sys, pickle, time, inspect
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from ultralytics import SAM
from tqdm import tqdm

_CODE = Path(__file__).resolve().parents[3]

from spatialafford.data.scenefun3d.data_parser import DataParser
from spatialafford.io import PROJECTION_DIR
import molmo_sam_base as base


class MolmoVLM:
    def __init__(self, model_name, max_new_tokens=200, temperature=1.0, top_p=1.0, use_fast: bool = False):
        from transformers import AutoModelForCausalLM, AutoProcessor

        seed_everything(include_torch=True)
        dtype = torch.bfloat16
        if torch.cuda.is_available() and (not torch.cuda.is_bf16_supported()):
            dtype = torch.float16

        self.dtype = dtype

        proc_kwargs = {"trust_remote_code": True}
        if "use_fast" in inspect.signature(AutoProcessor.from_pretrained).parameters:
            proc_kwargs["use_fast"] = bool(use_fast)

        self.processor = AutoProcessor.from_pretrained(str(model_name), **proc_kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_name), trust_remote_code=True, torch_dtype=dtype, device_map="auto"
        )
        self.model.eval()
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)

    @staticmethod
    def _top_p_sample(probs: torch.Tensor, top_p: float):
        if float(top_p) >= 1.0:
            return torch.multinomial(probs, num_samples=1)

        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        keep = cum <= float(top_p)
        keep[..., 0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_in_sorted = torch.multinomial(filtered, num_samples=1)
        return torch.gather(sorted_idx, dim=-1, index=sampled_in_sorted)

    @torch.no_grad()
    def get_result(self, text="", images=None):
        if images is None:
            raise ValueError("MolmoVLM requires an image")

        img = images[0] if isinstance(images, (list, tuple)) else images
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img.astype(np.uint8))

        inputs = self.processor.process(images=[img], text=str(text))
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        input_ids = inputs["input_ids"].unsqueeze(0)
        images_t = inputs.get("images", None)
        image_masks = inputs.get("image_masks", None)
        image_input_idx = inputs.get("image_input_idx", None)

        if images_t is not None:
            images_t = images_t.unsqueeze(0).to(self.dtype)
        if image_masks is not None:
            image_masks = image_masks.unsqueeze(0)
        if image_input_idx is not None:
            image_input_idx = image_input_idx.unsqueeze(0)

        max_new_tokens = int(self.max_new_tokens)

        attention_mask = None
        position_ids = None
        append_last_valid_logits = None

        if bool(getattr(self.model.config, "use_position_ids", False)) and attention_mask is None:
            attention_mask = (input_ids != -1)
            position_ids = torch.clamp(torch.cumsum(attention_mask.to(torch.int32), dim=-1) - 1, min=0)
            append_last_valid_logits = attention_mask.long().sum(dim=-1) - 1
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones((1, max_new_tokens))], dim=1)

        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            images=images_t,
            image_masks=image_masks,
            image_input_idx=image_input_idx,
            use_cache=True,
            last_logits_only=True,
            append_last_valid_logits=append_last_valid_logits,
            return_dict=True,
        )

        past = out.past_key_values
        gen_ids = []
        decoded = ""
        eos_id = getattr(self.processor.tokenizer, "eos_token_id", None)

        for _ in range(max_new_tokens):
            logits = out.logits
            if logits.dim() == 3:
                logits = logits[:, -1, :]

            if float(self.temperature) <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits / float(self.temperature), dim=-1)
                next_id = self._top_p_sample(probs, top_p=float(self.top_p))

            tid = int(next_id.item())
            gen_ids.append(tid)

            decoded = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if eos_id is not None and tid == int(eos_id):
                break
            if "<|endoftext|>" in decoded:
                break

            if bool(getattr(self.model.config, "use_position_ids", False)) and position_ids is not None:
                position_ids = position_ids[:, -1:] + 1

            out = self.model(
                input_ids=next_id,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past,
                use_cache=True,
                last_logits_only=True,
                return_dict=True,
            )
            past = out.past_key_values

        return decoded.split("<|endoftext|>")[0]


def _parse_rk_list(s: str):
    s = str(s or "").strip()
    if not s:
        return []

    parts = [p for p in re.split(r"[\s,]+", s) if p.strip()]

    out = []
    for part in parts:
        m = re.match(r"^(\d+)\s*-\s*(\d+)$", part)
        if m:
            a = int(m.group(1))
            b = int(m.group(2))
            step = 1 if a <= b else -1
            out.extend(list(range(a, b + step, step)))
            continue
        if part.isdigit():
            out.append(int(part))

    seen = set()
    dedup = []
    for x in out:
        if x >= 1 and x not in seen:
            seen.add(x)
            dedup.append(x)

    return dedup


def _parse_rank_origin_name(name: str):
    m = re.match(r"rank_(\d+)_vid_(.+?)_t_(.+?)_origin\.(jpg|png)$", str(name))
    if not m:
        return None
    return {"rank": int(m.group(1)), "video_id": str(m.group(2)), "t": str(m.group(3))}


def _parse_rank_rgb_name(name: str):
    m = re.match(r"rank_(\d+)_vid_(.+?)_t_(.+?)\.(jpg|png)$", str(name))
    if not m:
        return None
    return {"rank": int(m.group(1)), "video_id": str(m.group(2)), "t": str(m.group(3))}


def _prefer_origin_image_path(path):
    p = Path(str(path))
    info = _parse_rank_rgb_name(p.name)
    if info is not None and (not p.stem.endswith("_origin")):
        cand = p.with_name(f"{p.stem}_origin{p.suffix}")
        if cand.is_file():
            return str(cand)
    return str(p)


def _frame_from_saved_item(item):
    if isinstance(item, dict):
        rank = item.get("rank")
        video_id = item.get("video_id")
        t = item.get("t")
        if t is None:
            t = item.get("frame_id")
        imgp = (
            item.get("saved_image")
            or item.get("out_image_path")
            or item.get("image_path")
        )
        if rank is None or video_id is None or t is None or (not str(imgp).strip()):
            return None
        return {
            "rank": int(rank),
            "video_id": str(video_id),
            "t": str(t),
            "image_path": _prefer_origin_image_path(imgp),
        }

    p = Path(str(item))
    info = _parse_rank_origin_name(p.name) or _parse_rank_rgb_name(p.name)
    if info is None:
        return None
    return {
        "rank": int(info["rank"]),
        "video_id": str(info["video_id"]),
        "t": str(info["t"]),
        "image_path": _prefer_origin_image_path(p),
    }


def _list_picked_frames(desc_dir: Path):
    desc_dir = Path(desc_dir)
    out = []
    pj = desc_dir / "picked.json"
    if pj.is_file():
        try:
            obj = json.loads(pj.read_text())
        except Exception:
            obj = None
        if isinstance(obj, dict):
            items = obj.get("picked") or []
            if isinstance(items, list):
                for it in items:
                    fr = _frame_from_saved_item(it)
                    if fr is not None:
                        out.append(fr)

    if not out:
        sj = desc_dir / "selected.json"
        if sj.is_file():
            try:
                obj = json.loads(sj.read_text())
            except Exception:
                obj = None
            if isinstance(obj, dict):
                items = obj.get("rows") or []
                if isinstance(items, list):
                    for it in items:
                        fr = _frame_from_saved_item(it)
                        if fr is not None:
                            out.append(fr)

    if not out:
        for ip in desc_dir.iterdir():
            if not ip.is_file():
                continue
            info = _parse_rank_origin_name(ip.name)
            if info is not None:
                out.append({"rank": int(info["rank"]), "video_id": str(info["video_id"]), "t": str(info["t"]), "image_path": _prefer_origin_image_path(ip)})

    if not out:
        for ip in desc_dir.iterdir():
            if not ip.is_file():
                continue
            info = _parse_rank_rgb_name(ip.name)
            if info is not None:
                out.append({"rank": int(info["rank"]), "video_id": str(info["video_id"]), "t": str(info["t"]), "image_path": _prefer_origin_image_path(ip)})

    out.sort(key=lambda x: int(x.get("rank", 10**9)))
    return out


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


def _frames_from_summary_row(row: dict):
    frames = []

    saved = row.get("saved") or []
    if isinstance(saved, (list, tuple)):
        for sp in saved:
            fr = _frame_from_saved_item(sp)
            if fr is not None:
                frames.append(fr)

    if not frames:
        picked = row.get("picked") or []
        if isinstance(picked, (list, tuple)):
            for it in picked:
                fr = _frame_from_saved_item(it)
                if fr is not None:
                    frames.append(fr)

    if not frames:
        rows = row.get("rows") or []
        if isinstance(rows, (list, tuple)):
            for it in rows:
                fr = _frame_from_saved_item(it)
                if fr is not None:
                    frames.append(fr)

    if not frames:
        best = row.get("best") if isinstance(row.get("best"), dict) else {}
        rgb_path = best.get("saved_image") or best.get("rgb_path") or best.get("image_path")
        video_id = str(best.get("video_id") or "")
        t = str(best.get("t") or best.get("frame_id") or "")
        if str(rgb_path).strip() and video_id.strip() and t.strip():
            frames.append({"rank": 1, "video_id": str(video_id), "t": str(t), "image_path": str(rgb_path)})

    frames.sort(key=lambda x: int(x.get("rank", 10**9)))
    return frames





def _molmo_extract_points(molmo_output: str, w: int, h: int):
    pts = []
    for m in re.finditer(r'x\d*="\s*([0-9]+(?:\.[0-9]+)?)"\s+y\d*="\s*([0-9]+(?:\.[0-9]+)?)"', str(molmo_output or "")):
        x = float(m.group(1))
        y = float(m.group(2))
        if (x < 0.0) or (y < 0.0) or (x > 100.0) or (y > 100.0):
            continue
        pts.append([(x / 100.0) * (float(max(1, int(w))) - 1.0), (y / 100.0) * (float(max(1, int(h))) - 1.0)])
    if len(pts) == 0:
        return None
    return np.asarray(pts, dtype=np.float32)


def _sam2_from_points(sam: SAM, img_rgb: np.ndarray, points_xy: np.ndarray, conf: float, max_area_frac: float):
    h, w = img_rgb.shape[:2]
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
    if int(pts.shape[0]) == 0:
        return np.zeros((0, h, w), dtype=bool), np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)

    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)

    bgr = img_rgb[:, :, ::-1].copy()

    out_masks = []
    out_boxes = []
    out_scores = []

    for i in range(int(pts.shape[0])):
        pxy = pts[i : i + 1]
        results = sam(bgr, points=pxy, conf=float(conf))
        r0 = results[0] if results else None
        masks_t = getattr(getattr(r0, "masks", None), "data", None) if r0 is not None else None
        if masks_t is None:
            continue

        masks_np = masks_t.detach().cpu().numpy()
        if masks_np.ndim == 4:
            masks_np = masks_np[:, 0]
        masks01 = (masks_np > 0.5)
        if int(masks01.shape[0]) == 0:
            continue

        boxes_t = getattr(getattr(r0, "boxes", None), "data", None) if r0 is not None else None
        if boxes_t is None:
            boxes = np.zeros((int(masks01.shape[0]), 4), np.float32)
            scores = np.ones((int(masks01.shape[0]),), np.float32)
        else:
            bd = boxes_t.detach().cpu().numpy()
            boxes = bd[:, :4].astype(np.float32, copy=False) if bd.ndim == 2 and bd.shape[1] >= 4 else np.zeros((int(masks01.shape[0]), 4), np.float32)
            scores = bd[:, 4].astype(np.float32, copy=False) if bd.ndim == 2 and bd.shape[1] >= 5 else np.ones((int(masks01.shape[0]),), np.float32)

        areas = masks01.reshape(int(masks01.shape[0]), -1).sum(axis=1).astype(np.float32)
        keep = (areas / float(h * w)) <= float(max_area_frac)
        if not np.any(keep):
            continue

        idxs = np.where(keep)[0]
        best = idxs[int(np.argmax(scores[idxs]))]
        out_masks.append(masks01[best])
        out_boxes.append(boxes[best])
        out_scores.append(scores[best])

    if len(out_masks) == 0:
        return np.zeros((0, h, w), dtype=bool), np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)

    return (
        np.stack(out_masks, axis=0).astype(bool, copy=False),
        np.stack(out_boxes, axis=0).astype(np.float32, copy=False),
        np.asarray(out_scores, np.float32),
    )


def _load_llm_data(llm_pkl_path: str):
    p = Path(str(llm_pkl_path))
    if not p.is_file():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def _get_affordance_tags(scene_id: str, desc_id: str, llm_data):
    if llm_data is None:
        return None

    scene = llm_data.get(str(scene_id), llm_data.get(int(scene_id), None) if str(scene_id).isdigit() else None)
    if not isinstance(scene, dict):
        return None

    rec = scene.get(str(desc_id), scene.get(int(desc_id), None) if str(desc_id).isdigit() else None)
    if not isinstance(rec, dict):
        return None

    def _norm_list(x):
        if isinstance(x, str):
            x = [x]
        if not isinstance(x, list):
            return None
        out = []
        for it in x:
            if isinstance(it, str):
                s = it.strip()
                if s:
                    out.append(s)
        return out

    aff = rec.get("affordance_obj")
    if isinstance(aff, dict):
        for k in ["affordances", "affordance_tags", "affordance_labels", "affordance", "actions", "action_labels"]:
            v = _norm_list(aff.get(k))
            if v:
                return v

    for k in ["affordances", "affordance_tags", "affordance_labels", "affordance", "actions", "action_labels"]:
        v = _norm_list(rec.get(k))
        if v:
            return v

    return None


def _get_func_obj(scene_id: str, desc_id: str, llm_data, fallback: str):
    tags = _get_affordance_tags(scene_id, desc_id, llm_data)

    items = []
    if isinstance(tags, list):
        for it in tags:
            if isinstance(it, str):
                s = it.strip()
                if s:
                    items.append(s)

    if len(items) == 0:
        return str(fallback)
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _infer_points_with_retry(
    vlm: MolmoVLM,
    img_pil: Image.Image,
    molmo_prompt: str,
    retries: int,
    pred_num: int,
    w: int,
    h: int,
):
    preds = []
    last_text = ""

    for pi in range(max(1, int(pred_num))):
        for i in range(int(1 + max(0, int(retries)))):
            if i > 0:
                print(f"Retry {i} times. Last output: {last_text}")

            try:
                start_time = time.time()
                txt = vlm.get_result(str(molmo_prompt), images=img_pil)
                end_time = time.time()
                print(f"VLM Time cost: {end_time - start_time:.2f} s")
            except Exception:
                continue

            last_text = str(txt or "")
            pts = _molmo_extract_points(last_text, w=w, h=h)
            if pts is None:
                continue

            pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
            if pts.size == 0:
                continue

            ok = np.all(np.isfinite(pts), axis=1)
            pts = pts[ok]
            if int(pts.shape[0]) == 0:
                continue

            inside = (pts[:, 0] >= 0.0) & (pts[:, 0] < float(w)) & (pts[:, 1] >= 0.0) & (pts[:, 1] < float(h))
            pts = pts[inside]
            if int(pts.shape[0]) == 0:
                continue

            preds.append({"points_xy": pts, "text": last_text})
            break

    return preds, last_text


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

    ap.add_argument("--llm_pkl", default=".")
    ap.add_argument("--use_llm_func_obj", dest="use_llm_func_obj", action="store_true")
    ap.add_argument("--no_llm_func_obj", dest="use_llm_func_obj", action="store_false")
    ap.set_defaults(use_llm_func_obj=False)

    ap.add_argument("--func_obj", default="interactable part")
    ap.add_argument("--molmo_point_retries", type=int, default=1)
    ap.add_argument("--molmo_pred_num", type=int, default=1)
    ap.add_argument("--molmo_max_new_tokens", type=int, default=200)
    ap.add_argument("--molmo_temperature", type=float, default=1.0)
    ap.add_argument("--molmo_top_p", type=float, default=1.0)
    ap.add_argument("--molmo_use_fast", dest="molmo_use_fast", action="store_true")
    ap.add_argument("--molmo_no_use_fast", dest="molmo_use_fast", action="store_false")
    ap.set_defaults(molmo_use_fast=True)

    ap.add_argument("--sam_conf", type=float, default=0.55)
    ap.add_argument("--sam_max_area_frac", type=float, default=0.20)

    ap.add_argument("--overwrite", dest="overwrite", action="store_true")
    ap.add_argument("--no_overwrite", dest="overwrite", action="store_false")
    ap.set_defaults(overwrite=False)

    ap.add_argument("--molmo_model", default=".")

    a = ap.parse_args()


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
    llm_data = _load_llm_data(str(a.llm_pkl)) if bool(a.use_llm_func_obj) else None

    vlm = MolmoVLM(
        str(a.molmo_model),
        int(a.molmo_max_new_tokens),
        float(a.molmo_temperature),
        float(a.molmo_top_p),
        use_fast=bool(a.molmo_use_fast),
    )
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

    pbar = tqdm(total=total_desc, desc="molmo_sam2", unit="desc")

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
                name_suffix = _safe(desc_text, 80)
                desc_dir_name = f"{desc_id}_{name_suffix}" if name_suffix else str(desc_id)
                desc_dir = scene_dir / str(desc_dir_name)
                desc_dir.mkdir(parents=True, exist_ok=True)

                frames = _frames_from_summary_row(rr)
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
                frames = _list_picked_frames(desc_dir)
                if not frames:
                    continue
                desc_units.append((desc_id, desc_text, desc_dir, frames))

        for desc_id, desc_text, desc_dir, frames in desc_units:
            prompt_text = str(desc_text).strip() or str(desc_id)
            pbar.update(1)

            ranks_to_run = _parse_rk_list(getattr(a, "rk_list", ""))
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
                    sel_idx = base._select_uniform_indices(len(frames), int(a.num_frames))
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

                existing_obj = None
                existing_molmo_preds = []
                existing_candidates = []
                next_pred_i = 0
                target_pred_num = int(getattr(a, "molmo_pred_num", 1))
                remaining_pred_num = int(target_pred_num)

                if proj_json.exists() and (not bool(a.overwrite)):
                    try:
                        existing_obj = json.loads(proj_json.read_text())
                    except Exception:
                        existing_obj = None

                    if isinstance(existing_obj, dict):
                        mp = existing_obj.get("molmo_preds", None)
                        if isinstance(mp, list):
                            existing_molmo_preds = [x for x in mp if isinstance(x, dict)]

                        cc = existing_obj.get("candidates", None)
                        if isinstance(cc, list):
                            existing_candidates = [x for x in cc if isinstance(x, dict)]

                        pred_is = []
                        for pr in existing_molmo_preds:
                            try:
                                pred_is.append(int(pr.get("pred_i", -1)))
                            except Exception:
                                continue
                        next_pred_i = (max(pred_is) + 1) if pred_is else 0

                        remaining_pred_num = int(target_pred_num) - int(len(existing_molmo_preds))

                    if int(remaining_pred_num) <= 0:
                        continue

                try:
                    img0 = Image.open(str(picked_img)).convert("RGB")
                    ow, oh = img0.size
                except Exception as e:
                    base._atomic_json(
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
                    k_path = ks.get(t) or ks.get(base._get_nearest_key(list(ks.keys()), t) or "")
                except Exception:
                    k_path = None

                try:
                    poses = p.get_camera_trajectory(str(visit_id), str(video_id), pose_source=str(a.pose_source))
                    pose0 = p.get_nearest_pose(t, poses)
                except Exception:
                    pose0 = None

                if k_path is None or pose0 is None:
                    base._atomic_json(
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
                    base._atomic_json(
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
                    K0 = base._scale_intrinsics(K0, float(ow) / float(w0), float(oh) / float(h0))

                proc_w = max(1, int(round(float(ow) * float(a.scale))))
                proc_h = max(1, int(round(float(oh) * float(a.scale))))
                Kp = base._scale_intrinsics(K0, float(proc_w) / float(ow), float(proc_h) / float(oh))
                pose0 = np.asarray(pose0, np.float32).reshape(4, 4)

                scan_xyz = base._pick_scan_xyz_by_mode(
                    p, str(visit_id), str(video_id), np.asarray(scan_xyz_raw, np.float32), str(a.scan_mode), pose0, Kp, int(proc_w), int(proc_h)
                )

                seed = stable_seed("molmo_proj", str(visit_id), str(desc_id), frame_key)
                pix2pt = base._build_pix2pt_zbuffer(scan_xyz, pose0, Kp, int(proc_w), int(proc_h), int(a.max_points), int(seed))

                img_proc = img0.resize((int(proc_w), int(proc_h)), Image.BILINEAR) if float(a.scale) != 1.0 else img0
                img_rgb = np.asarray(img_proc)

                func_obj = _get_func_obj(str(visit_id), str(desc_id), llm_data, str(a.func_obj))
                molmo_prompt = f"Points to all the {func_obj} in order to {prompt_text}"

                new_vlm_preds, molmo_last_text = _infer_points_with_retry(
                    vlm,
                    img_proc,
                    molmo_prompt,
                    retries=int(a.molmo_point_retries),
                    pred_num=int(remaining_pred_num),
                    w=int(proc_w),
                    h=int(proc_h),
                )

                pix2pt_flat = np.asarray(pix2pt, np.int32).reshape(-1)
                scan_n = int(scan_xyz_raw.shape[0])

                candidates = list(existing_candidates)
                out_vlm_preds = list(existing_molmo_preds)

                for di, pr in enumerate(new_vlm_preds):
                    pred_i = int(next_pred_i) + int(di)
                    points_xy = np.asarray(pr.get("points_xy"), np.float32) if isinstance(pr, dict) else None
                    if points_xy is None or points_xy.size == 0:
                        continue

                    masks01, boxes, scores = _sam2_from_points(
                        sam, img_rgb, points_xy, conf=float(a.sam_conf), max_area_frac=float(a.sam_max_area_frac)
                    )

                    for mi in range(int(masks01.shape[0])):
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
                        candidates.append(
                            {
                                "pred_i": int(pred_i),
                                "mask_i": int(mi),
                                "score": float(scores[mi]) if mi < int(scores.shape[0]) else 0.0,
                                "bbox": boxes[mi].astype(np.float32).tolist() if mi < int(boxes.shape[0]) else [0.0, 0.0, 0.0, 0.0],
                                "point_indices": hit.tolist(),
                                "num_points": int(hit.size),
                            }
                        )

                    pts = np.asarray(points_xy, np.float32).reshape(-1, 2)
                    out_vlm_preds.append(
                        {
                            "pred_i": int(pred_i),
                            "molmo_text": str(pr.get("text") or ""),
                            "points_xy": pts.astype(float).tolist(),
                        }
                    )

                pred_map = {}
                for pr in out_vlm_preds:
                    if not isinstance(pr, dict):
                        continue
                    try:
                        pi = int(pr.get("pred_i", -1))
                    except Exception:
                        continue
                    if pi < 0:
                        continue
                    pred_map[pi] = {
                        "pred_i": int(pi),
                        "molmo_text": str(pr.get("molmo_text") or ""),
                        "points_xy": pr.get("points_xy") or [],
                        "candidates": [],
                    }

                for c in candidates:
                    if not isinstance(c, dict):
                        continue
                    try:
                        pi = int(c.get("pred_i", -1))
                    except Exception:
                        continue
                    if pi in pred_map:
                        pred_map[pi]["candidates"].append(c)

                preds_grouped = [pred_map[k] for k in sorted(pred_map.keys())]

                base._atomic_json(
                    proj_json,
                    {
                        "visit_id": str(visit_id),
                        "desc_id": str(desc_id),
                        "desc_text": str(desc_text),
                        "frame_key": str(frame_key),
                        "rank": int(rank_i),
                        "video_id": str(video_id),
                        "t": str(t),
                        "molmo_prompt": str(molmo_prompt),
                        "molmo_last_text": str(molmo_last_text or ""),
                        "molmo_pred_num": int(target_pred_num),
                        "molmo_point_retries": int(a.molmo_point_retries),
                        "molmo_preds": out_vlm_preds,
                        "preds": preds_grouped,
                        "candidates": candidates,
                    },
                )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    pbar.close()


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
