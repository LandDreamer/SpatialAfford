"""Frame inference copied from the original SceneFun3D scene-JSON SAM3 runner."""

import os
import numpy as np
from PIL import Image
import torch
from types import SimpleNamespace


def _load_pil_rgb(path):
    image = Image.open(path).convert("RGB")
    return image, image.size


old = SimpleNamespace(_load_pil_rgb=_load_pil_rgb)


def _masks_to_rles_any(masks):
    from pycocotools import mask as mask_utils

    if not isinstance(masks, torch.Tensor):
        masks = torch.as_tensor(masks)
    if masks.ndim == 4:
        masks = masks[:, 0]
    masks = masks.to(torch.bool) if masks.dtype == torch.bool else masks > 0.5
    result = []
    for mask in masks.cpu().numpy().astype(np.uint8):
        rle = mask_utils.encode(np.asfortranarray(mask))
        rle["counts"] = rle["counts"].decode("utf-8")
        result.append(rle)
    return result


def _empty(frame_name: str, ow: int, oh: int, pw: int, ph: int):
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


def _infer_one(image_path: str, predictor, prompts: list[str], scale: float):
    frame_name = os.path.basename(image_path)
    img, (ow, oh) = old._load_pil_rgb(image_path)
    pw = max(1, int(round(ow * scale)))
    ph = max(1, int(round(oh * scale)))
    imgp = img.resize((pw, ph), Image.BILINEAR) if (pw, ph) != (ow, oh) else img

    try:
        predictor.set_image(np.asarray(imgp))
    except Exception:
        predictor.set_image(image_path)
        pw, ph = ow, oh

    results = predictor(text=[str(x) for x in prompts])
    if not results:
        return _empty(frame_name, ow, oh, pw, ph)

    r0 = results[0]
    if (
        getattr(r0, "masks", None) is None
        or getattr(r0.masks, "data", None) is None
        or getattr(r0, "boxes", None) is None
    ):
        return _empty(frame_name, ow, oh, pw, ph)

    masks = r0.masks.data
    boxes_xyxy = r0.boxes.xyxy
    scores_t = getattr(r0.boxes, "conf", None)
    cls_t = getattr(r0.boxes, "cls", None)

    n = min(int(masks.shape[0]), int(boxes_xyxy.shape[0]))
    if n <= 0:
        return _empty(frame_name, ow, oh, pw, ph)

    masks = masks[:n]
    boxes_xyxy = boxes_xyxy[:n]
    scores_t = (
        torch.ones((n,), device=boxes_xyxy.device, dtype=boxes_xyxy.dtype)
        if scores_t is None
        else scores_t[:n]
    )
    cls_t = (
        torch.zeros((n,), device=boxes_xyxy.device, dtype=boxes_xyxy.dtype)
        if cls_t is None
        else cls_t[:n]
    )

    mask_h, mask_w = int(masks.shape[-2]), int(masks.shape[-1])
    mask_rles = _masks_to_rles_any(masks)

    prompt_max = max(0, len(prompts) - 1)
    prompt_ids = (
        cls_t.detach()
        .to(torch.float32)
        .round()
        .to(torch.int64)
        .clamp(0, prompt_max)
        .cpu()
        .numpy()
        .astype(np.int32)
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
