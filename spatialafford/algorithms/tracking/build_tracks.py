import argparse
import json
import multiprocessing
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from loguru import logger
from tqdm import tqdm

sys.path.append(".")

from spatialafford.data.scenefun3d.dataset import SceneFunJsonDataset
from tracker import (
    VoxelIoUTracker,
)


def _safe_name(text, max_len=120):
    text = str(text or "")
    out = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    safe = "".join(out).strip("_")
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe[: int(max_len)] or "empty"


def _norm_name(name):
    return str(name or "").strip().lower()


def _as_str_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [str(x) for x in value if str(x).strip()]
    return [str(value)]


def _parse_csv_arg(text):
    if not str(text or "").strip():
        return []
    return [x.strip() for x in str(text).split(",") if x.strip()]


def _load_scene_desc_records(desc_obj_rel_dir, scene_id):
    desc_path = Path(desc_obj_rel_dir) / f"{scene_id}.json"
    if not desc_path.is_file():
        raise FileNotFoundError(f"missing desc obj relation file: {desc_path}")

    data = json.loads(desc_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"desc obj relation file is not a list: {desc_path}")
    return data, desc_path


def _collect_desc_target_objects(desc_rec):
    names = []
    for key in ("objects", "main_object", "locator_object", "on_object", "near_object"):
        names.extend(_as_str_list(desc_rec.get(key)))

    relations = desc_rec.get("relations", [])
    if isinstance(relations, list):
        for rel in relations:
            if not isinstance(rel, dict):
                continue
            names.extend(_as_str_list(rel.get("subject")))
            names.extend(_as_str_list(rel.get("objects")))

    out = []
    seen = set()
    for name in names:
        norm_name = _norm_name(name)
        if not norm_name or norm_name in seen:
            continue
        seen.add(norm_name)
        out.append(norm_name)
    return out


def _collect_scene_target_objects(desc_records):
    target_names = []
    seen = set()
    for desc_rec in desc_records:
        if not isinstance(desc_rec, dict):
            continue
        for name in _collect_desc_target_objects(desc_rec):
            if name in seen:
                continue
            seen.add(name)
            target_names.append(name)
    return target_names


def _filter_frame_objects(frame_obj_infos, target_name, min_mask_score):
    if not target_name:
        return []

    valid_objs = []
    for obj_info in frame_obj_infos:
        points = obj_info.get("points")
        if points is None or len(points) == 0:
            continue

        mask_score = float(obj_info.get("mask_score", 0.0) or 0.0)
        if mask_score < min_mask_score:
            continue

        prompt_name = _norm_name(obj_info.get("prompt_name", ""))
        if prompt_name != target_name:
            continue

        valid_objs.append(obj_info)
    return valid_objs


def _run_tracking_for_single_target(scene_data_dict, target_name, args):
    frame_stride = max(1, int(args.frame_stride))
    frames_obj_infos = scene_data_dict.get("frames_obj_infos", {})
    video_ids = scene_data_dict["meta_info"]["video_ids"]

    track_results_dict = defaultdict(list)
    final_track_points = {}
    for video_id in video_ids:
        tracker = VoxelIoUTracker(
            combined_thresh=float(args.combined_thresh),
            score_alpha=float(args.score_alpha),
            voxel_down_sample=float(args.voxel_down_sample),
            ema_alpha=float(args.ema_alpha),
        )

        video_frames_obj_infos = frames_obj_infos.get(video_id, [])
        for frame_idx, frame_obj_infos in enumerate(video_frames_obj_infos):
            if frame_idx % frame_stride != 0:
                continue
            if not frame_obj_infos:
                continue

            valid_frame_obj_infos = _filter_frame_objects(
                frame_obj_infos=frame_obj_infos,
                target_name=target_name,
                min_mask_score=float(args.min_mask_score),
            )
            if not valid_frame_obj_infos:
                continue

            updated_tracks = tracker.update(valid_frame_obj_infos)
            for track in updated_tracks:
                track_results_dict[f"{video_id}_{track['id']}"].append(track["matched_obj"])

        for track in tracker.tracks:
            track_id = f"{video_id}_{track['id']}"
            final_track_points[track_id] = np.asarray(
                track.get("points", np.zeros((0, 3), dtype=np.float32)),
                dtype=np.float32,
            )

    track_instances_dict = {}
    for track_id, matched_objs in track_results_dict.items():
        track_instances_dict[track_id] = {
            "track_id": track_id,
            "matched_objs": matched_objs,
            "points": final_track_points.get(track_id, np.zeros((0, 3), dtype=np.float32)),
        }
    return track_instances_dict


def _namespace_track_instances(track_instances_dict, target_name):
    new_dict = {}
    prefix = _safe_name(target_name, max_len=80)
    for track_id, track_instance in track_instances_dict.items():
        new_track_id = f"{prefix}::{track_id}"
        new_track_instance = dict(track_instance)
        new_track_instance["track_id"] = new_track_id
        new_track_instance["object_class"] = target_name

        if "track_ids" in new_track_instance and isinstance(new_track_instance["track_ids"], list):
            new_track_instance["track_ids"] = [f"{prefix}::{x}" for x in new_track_instance["track_ids"]]

        new_dict[new_track_id] = new_track_instance
    return new_dict


def _downsample_points_by_voxel(points, voxel_size):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)

    voxel_size = float(voxel_size)
    if voxel_size <= 0:
        return points

    coords = np.floor(points / voxel_size).astype(np.int32)
    _, keep_idx = np.unique(coords, axis=0, return_index=True)
    keep_idx = np.sort(keep_idx)
    return points[keep_idx]


def _voxel_iou_from_points(points1, points2, voxel_size):
    pts1 = np.asarray(points1, dtype=np.float32)
    pts2 = np.asarray(points2, dtype=np.float32)
    if pts1.ndim != 2 or pts2.ndim != 2 or pts1.shape[0] == 0 or pts2.shape[0] == 0:
        return 0.0

    voxel_size = max(float(voxel_size), 1e-6)
    vox1 = {tuple(p) for p in np.floor(pts1 / voxel_size).astype(np.int32)}
    vox2 = {tuple(p) for p in np.floor(pts2 / voxel_size).astype(np.int32)}
    inter = len(vox1 & vox2)
    union = len(vox1 | vox2)
    return inter / union if union > 0 else 0.0


def _post_merge_same_class_tracks(track_instances_dict, args):
    if not bool(getattr(args, "post_merge_enabled", True)):
        return track_instances_dict

    merge_thr = float(getattr(args, "post_merge_iou_thr", 0.2))
    if merge_thr <= 0:
        return track_instances_dict

    voxel_size = float(args.voxel_down_sample)
    track_infos = []
    for track_id, track_instance in track_instances_dict.items():
        matched_objs = list(track_instance.get("matched_objs", []) or [])
        points = np.asarray(track_instance.get("points", np.zeros((0, 3))), dtype=np.float32)
        if len(matched_objs) == 0 or points.ndim != 2 or points.shape[0] == 0:
            continue
        track_infos.append(
            {
                "track_id": track_id,
                "track_ids": list(track_instance.get("track_ids", [track_id])),
                "matched_objs": matched_objs,
                "points": points,
                "track_len": len(matched_objs),
            }
        )

    track_infos.sort(key=lambda x: x["track_len"], reverse=True)
    merged_infos = []
    while track_infos:
        cur = track_infos.pop(0)
        j = 0
        while j < len(track_infos):
            other = track_infos[j]
            if _voxel_iou_from_points(cur["points"], other["points"], voxel_size) >= merge_thr:
                cur["track_ids"].extend(other.get("track_ids", [other["track_id"]]))
                cur["track_ids"] = list(dict.fromkeys(cur["track_ids"]))
                cur["matched_objs"].extend(other.get("matched_objs", []))
                cur["track_len"] = len(cur["matched_objs"])
                cur["points"] = _downsample_points_by_voxel(
                    np.concatenate([cur["points"], other["points"]], axis=0),
                    voxel_size=voxel_size,
                )
                track_infos.pop(j)
                continue
            j += 1
        merged_infos.append(cur)

    merged_track_instances = {}
    for idx, track_info in enumerate(merged_infos):
        new_track_id = f"merge_{idx}"
        merged_track_instances[new_track_id] = {
            "track_id": new_track_id,
            "track_ids": list(track_info["track_ids"]),
            "matched_objs": track_info["matched_objs"],
            "points": track_info["points"],
        }
    return merged_track_instances


def _build_scene_result_payload(scene_dataset, desc_records, desc_path, target_names, track_instances_dict, class_track_stats, elapsed_s):
    return {
        "meta_info": scene_dataset.data_dict["meta_info"],
        "videos_info": scene_dataset.data_dict["videos_info"],
        "video_annotations": scene_dataset.data_dict.get("video_annotations", {}),
        "query_info": {
            "scene_id": str(scene_dataset.scene_id),
            "desc_rel_path": str(desc_path),
            "num_desc": int(len(desc_records)),
            "target_objects": list(target_names),
            "desc_records": desc_records,
            "class_track_stats": class_track_stats,
        },
        "track_instances_dict": track_instances_dict,
        "time_cost": float(elapsed_s),
    }


def _process_one_scene(scene_path, args_dict):
    args = SimpleNamespace(**args_dict)
    scene_dataset = SceneFunJsonDataset(scene_path, use_depth=False)
    scene_id = str(scene_dataset.scene_id)
    desc_records, desc_path = _load_scene_desc_records(args.desc_obj_rel_dir, scene_id)

    desc_id_filter = set(_parse_csv_arg(args.desc_ids))
    if desc_id_filter:
        desc_records = [
            rec
            for rec in desc_records
            if str(rec.get("desc_id", "") or "") in desc_id_filter
        ]

    save_dir = Path(args.save_root) / args.save_name
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{scene_id}.pkl"
    summary_path = save_dir / f"{scene_id}_summary.json"

    if save_path.exists() and not bool(args.overwrite):
        logger.info(f"{save_path} exists, skip")
        return {
            "scene_id": scene_id,
            "scene_path": str(scene_path),
            "summary_path": str(summary_path),
            "save_path": str(save_path),
            "skipped_existing": True,
        }

    target_names = _collect_scene_target_objects(desc_records)
    start_time = time.time()

    merged_track_instances_dict = {}
    class_track_stats = []
    for target_name in target_names:
        class_track_instances = _run_tracking_for_single_target(
            scene_data_dict=scene_dataset.data_dict,
            target_name=target_name,
            args=args,
        )
        if not class_track_instances:
            class_track_stats.append(
                {
                    "object_class": target_name,
                    "num_tracks_before_merge": 0,
                    "num_tracks_after_merge": 0,
                }
            )
            continue

        num_tracks_before_merge = len(class_track_instances)
        class_track_instances = _post_merge_same_class_tracks(
            class_track_instances,
            args=args,
        )
        class_track_instances = _namespace_track_instances(
            class_track_instances,
            target_name,
        )
        merged_track_instances_dict.update(class_track_instances)
        class_track_stats.append(
            {
                "object_class": target_name,
                "num_tracks_before_merge": int(num_tracks_before_merge),
                "num_tracks_after_merge": int(len(class_track_instances)),
            }
        )

    result_data_dict = _build_scene_result_payload(
        scene_dataset=scene_dataset,
        desc_records=desc_records,
        desc_path=desc_path,
        target_names=target_names,
        track_instances_dict=merged_track_instances_dict,
        class_track_stats=class_track_stats,
        elapsed_s=float(time.time() - start_time),
    )
    with open(save_path, "wb") as f:
        pickle.dump(result_data_dict, f)

    summary_rows = [
        {
            "desc_id": str(rec.get("desc_id", "")),
            "description": str(rec.get("description", "") or ""),
            "target_objects": _collect_desc_target_objects(rec),
        }
        for rec in desc_records
        if isinstance(rec, dict)
    ]
    summary_payload = {
        "scene_id": scene_id,
        "scene_path": str(scene_path),
        "desc_rel_path": str(desc_path),
        "save_path": str(save_path),
        "num_desc": int(len(summary_rows)),
        "target_objects_union": target_names,
        "num_scene_tracks": int(len(merged_track_instances_dict)),
        "class_track_stats": class_track_stats,
        "rows": summary_rows,
        "time_cost": float(result_data_dict["time_cost"]),
    }
    summary_path.write_text(
        json.dumps(
            summary_payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(f"scene {scene_id} done, save to {save_path}")
    return {
        "scene_id": scene_id,
        "scene_path": str(scene_path),
        "summary_path": str(summary_path),
        "save_path": str(save_path),
        "num_desc": int(len(summary_rows)),
        "num_scene_tracks": int(len(merged_track_instances_dict)),
    }


def _list_input_scene_paths(data_source, reverse=False):
    input_dir = Path(data_source)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"data_source is not a directory: {input_dir}")

    paths = []
    for path in input_dir.iterdir():
        if path.suffix not in (".pkl", ".json"):
            continue
        paths.append(path)
    paths = sorted(paths, key=lambda p: p.stem, reverse=bool(reverse))
    return paths


def parse_args():
    ap = argparse.ArgumentParser(
        description="Scene-level tracking pipeline based on generated object points."
    )
    ap.add_argument(
        "--data_source",
        type=str,
        # default=".",
        default=".",
        help="Directory of projected object points generated by project_masks.py",
    )
    ap.add_argument(
        "--desc_obj_rel_dir",
        type=str,
        # default=".",
        default=".",
        help="Output dir of extract_desc_obj_relations.py",
    )
    ap.add_argument(
        "--save_root",
        type=str,
        # default=".",
        default=".",
    )
    ap.add_argument(
        "--save_name",
        type=str,
        default="sam_obj_seg_f5_score3_combine02_v016_track_pair_merge_scene_query_union_test",
    )
    ap.add_argument("--scene_ids", type=str, default="", help="Comma separated scene ids")
    ap.add_argument("--desc_ids", type=str, default="", help="Comma separated desc ids")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--reverse", action="store_true", default=False)
    ap.add_argument("--overwrite", action="store_true", default=False)

    ap.add_argument("--frame_stride", type=int, default=5)
    ap.add_argument("--min_mask_score", type=float, default=0.3)
    ap.add_argument("--score_alpha", type=float, default=0.0)
    ap.add_argument("--combined_thresh", type=float, default=0.2)
    ap.add_argument("--voxel_down_sample", type=float, default=0.16)
    ap.add_argument("--ema_alpha", type=float, default=0.7)
    ap.add_argument("--post_merge_enabled", dest="post_merge_enabled", action="store_true")
    ap.add_argument("--no_post_merge_enabled", dest="post_merge_enabled", action="store_false")
    ap.set_defaults(post_merge_enabled=True)
    ap.add_argument("--post_merge_iou_thr", type=float, default=0.2)

    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.save_root, args.save_name), exist_ok=True)

    scene_paths = _list_input_scene_paths(args.data_source, reverse=args.reverse)
    scene_id_filter = set(_parse_csv_arg(args.scene_ids))
    if scene_id_filter:
        scene_paths = [p for p in scene_paths if p.stem in scene_id_filter]

    logger.info(f"total scenes to process: {len(scene_paths)}")
    if not scene_paths:
        return

    args_dict = vars(args).copy()
    if int(args.num_workers) <= 1 or len(scene_paths) == 1:
        for scene_path in tqdm(scene_paths, desc="process scenes"):
            _process_one_scene(str(scene_path), args_dict)
        return

    max_workers = min(int(args.num_workers), len(scene_paths))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_process_one_scene, str(scene_path), args_dict)
            for scene_path in scene_paths
        ]
        for future in tqdm(as_completed(futures), total=len(futures), desc="process scenes"):
            future.result()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
