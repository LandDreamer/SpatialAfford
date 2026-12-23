"""Prompts and parsing used by the verified inference pipeline."""

import json
import re
from pathlib import Path
import numpy as np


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
    relation_views = (
        frame_info.get("relation_views_for_llm") if isinstance(frame_info, dict) else None
    )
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


def _normalize_llm_match_value(v):
    if isinstance(v, bool):
        return v
    s = str(v or "").strip().lower()
    if s in {"true", "yes", "y", "match", "matched", "positive"}:
        return True
    if s in {"false", "no", "n", "not_match", "negative"}:
        return False
    return None
