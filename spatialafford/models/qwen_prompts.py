"""Prompts and parsing used by the verified inference pipeline."""

import json
import re
import numpy as np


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
