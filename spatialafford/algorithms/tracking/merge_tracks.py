import argparse
import json
import multiprocessing
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from loguru import logger
from tqdm import tqdm


def _parse_csv_arg(text):
    if not str(text or "").strip():
        return []
    return [x.strip() for x in str(text).split(",") if x.strip()]


def _list_input_scene_paths(data_source, reverse=False):
    input_dir = Path(data_source)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"data_source is not a directory: {input_dir}")

    paths = []
    for path in input_dir.iterdir():
        if path.suffix != ".pkl":
            continue
        paths.append(path)
    return sorted(paths, key=lambda p: p.stem, reverse=bool(reverse))


def _extract_track_points(track_instance):
    points = track_instance.get("points", None)
    if points is None:
        pcd_info = track_instance.get("pcd_info", {}) or {}
        points = pcd_info.get("points", None)
    if points is None:
        return np.zeros((0, 3), dtype=np.float32)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[-1] != 3:
        return np.zeros((0, 3), dtype=np.float32)
    return points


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


def _points_to_voxel_set(points, voxel_size):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] == 0:
        return set()

    voxel_size = max(float(voxel_size), 1e-6)
    coords = np.floor(points / voxel_size).astype(np.int32)
    return {tuple(x) for x in coords}


def _merge_track_instance_fields(base_inst, merged_info, voxel_size):
    out = dict(base_inst)
    out["track_id"] = merged_info["track_id"]
    out["track_ids"] = list(dict.fromkeys(merged_info["track_ids"]))
    out["matched_objs"] = list(merged_info["matched_objs"])
    out["points"] = _downsample_points_by_voxel(merged_info["points"], voxel_size)

    if "pcd_info" in out:
        pcd_info = dict(out.get("pcd_info", {}) or {})
        pcd_info["points"] = out["points"]
        out["pcd_info"] = pcd_info

    merge_info = dict(out.get("containment_merge_info", {}) or {})
    merge_info.update(
        {
            "num_source_tracks": int(len(out["track_ids"])),
            "source_track_ids": list(out["track_ids"]),
            "num_points": int(out["points"].shape[0]),
        }
    )
    out["containment_merge_info"] = merge_info
    return out


def _build_track_infos(track_instances_dict, args):
    track_infos = []
    skipped_track_ids = []
    for track_id, track_instance in track_instances_dict.items():
        points = _extract_track_points(track_instance)
        if points.shape[0] < int(args.min_track_points):
            skipped_track_ids.append(track_id)
            continue

        voxel_points = _downsample_points_by_voxel(points, args.voxel_size)
        voxels = _points_to_voxel_set(voxel_points, args.voxel_size)
        if len(voxels) < int(args.min_track_voxels):
            skipped_track_ids.append(track_id)
            continue

        matched_objs = list(track_instance.get("matched_objs", []) or [])
        object_class = str(track_instance.get("object_class", "") or "")
        track_infos.append(
            {
                "track_id": track_id,
                "track_ids": list(track_instance.get("track_ids", [track_id])),
                "matched_objs": matched_objs,
                "object_class": object_class,
                "points": voxel_points,
                "voxels": voxels,
                "track_len": len(matched_objs),
                "num_voxels": len(voxels),
            }
        )
    return track_infos, skipped_track_ids


def _can_merge(base_info, other_info, args):
    if bool(args.same_class_only):
        if str(base_info.get("object_class", "")) != str(other_info.get("object_class", "")):
            return False, 0.0, 0

    other_voxels = other_info["voxels"]
    if not other_voxels:
        return False, 0.0, 0

    inter = len(base_info["voxels"] & other_voxels)
    if inter < int(args.min_overlap_voxels):
        return False, 0.0, inter

    containment_ratio = inter / max(len(other_voxels), 1)
    if containment_ratio < float(args.containment_thr):
        return False, containment_ratio, inter

    return True, containment_ratio, inter


def _pairwise_merge_tracks(track_infos, args):
    if not track_infos:
        return [], []

    track_infos = sorted(
        track_infos,
        key=lambda x: (x["num_voxels"], x["track_len"]),
        reverse=True,
    )

    merged_groups = []
    merge_events = []
    while track_infos:
        base = track_infos.pop(0)
        j = 0
        while j < len(track_infos):
            other = track_infos[j]
            should_merge, containment_ratio, inter = _can_merge(base, other, args)
            if should_merge:
                merge_events.append(
                    {
                        "target_track_id": base["track_id"],
                        "merged_track_id": other["track_id"],
                        "object_class": base.get("object_class", ""),
                        "containment_ratio": float(containment_ratio),
                        "overlap_voxels": int(inter),
                        "target_voxels_before": int(base["num_voxels"]),
                        "merged_voxels": int(other["num_voxels"]),
                    }
                )
                base["track_ids"].extend(other.get("track_ids", [other["track_id"]]))
                base["track_ids"] = list(dict.fromkeys(base["track_ids"]))
                base["matched_objs"].extend(other.get("matched_objs", []))
                base["track_len"] = len(base["matched_objs"])
                base["points"] = _downsample_points_by_voxel(
                    np.concatenate([base["points"], other["points"]], axis=0),
                    args.voxel_size,
                )
                base["voxels"] = _points_to_voxel_set(base["points"], args.voxel_size)
                base["num_voxels"] = len(base["voxels"])
                track_infos.pop(j)
                continue
            j += 1
        merged_groups.append(base)
    return merged_groups, merge_events


def _process_one_scene(scene_path, args_dict):
    args = argparse.Namespace(**args_dict)
    scene_path = Path(scene_path)
    scene_id = scene_path.stem

    save_dir = Path(args.save_root) / args.save_name
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{scene_id}.pkl"
    summary_path = save_dir / f"{scene_id}_summary.json"

    if save_path.exists() and not bool(args.overwrite):
        saved = json.loads(summary_path.read_text())
        if saved.get('same_class_only') != bool(args.same_class_only):
            raise ValueError(f'{save_path} uses another class merge setting; use a new output directory')
        logger.info(f"{save_path} exists, skip")
        return {
            "scene_id": scene_id,
            "save_path": str(save_path),
            "summary_path": str(summary_path),
            "skipped_existing": True,
        }

    with open(scene_path, "rb") as f:
        scene_data = pickle.load(f)

    track_instances_dict = scene_data.get("track_instances_dict", {}) or {}
    start_time = time.time()

    track_infos, skipped_track_ids = _build_track_infos(track_instances_dict, args)
    merged_groups, merge_events = _pairwise_merge_tracks(track_infos, args)

    new_track_instances_dict = {}
    for merged_info in merged_groups:
        base_track_id = merged_info["track_id"]
        base_inst = track_instances_dict[base_track_id]
        new_track_instances_dict[base_track_id] = _merge_track_instance_fields(
            base_inst,
            merged_info,
            args.voxel_size,
        )

    for track_id in skipped_track_ids:
        if track_id in track_instances_dict:
            new_track_instances_dict[track_id] = track_instances_dict[track_id]

    removed_track_ids = sorted(
        set(track_instances_dict.keys()) - set(new_track_instances_dict.keys())
    )

    scene_data["track_instances_dict"] = new_track_instances_dict
    scene_data["containment_merge_summary"] = {
        "scene_id": scene_id,
        "num_tracks_before": int(len(track_instances_dict)),
        "num_tracks_after": int(len(new_track_instances_dict)),
        "num_candidate_tracks": int(len(track_infos)),
        "num_skipped_tracks": int(len(skipped_track_ids)),
        "num_removed_tracks": int(len(removed_track_ids)),
        "removed_track_ids": removed_track_ids,
        "merge_events": merge_events,
        "voxel_size": float(args.voxel_size),
        "containment_thr": float(args.containment_thr),
        "min_overlap_voxels": int(args.min_overlap_voxels),
        "same_class_only": bool(args.same_class_only),
        "time_cost": float(time.time() - start_time),
    }

    with open(save_path, "wb") as f:
        pickle.dump(scene_data, f)

    summary_payload = {
        "scene_id": scene_id,
        "input_path": str(scene_path),
        "save_path": str(save_path),
        "num_tracks_before": int(len(track_instances_dict)),
        "num_tracks_after": int(len(new_track_instances_dict)),
        "num_candidate_tracks": int(len(track_infos)),
        "num_skipped_tracks": int(len(skipped_track_ids)),
        "num_removed_tracks": int(len(removed_track_ids)),
        "removed_track_ids": removed_track_ids,
        "merge_events": merge_events,
        "voxel_size": float(args.voxel_size),
        "containment_thr": float(args.containment_thr),
        "min_overlap_voxels": int(args.min_overlap_voxels),
        "same_class_only": bool(args.same_class_only),
        "time_cost": float(scene_data["containment_merge_summary"]["time_cost"]),
    }
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        f"scene {scene_id} done: {len(track_instances_dict)} -> {len(new_track_instances_dict)}"
    )
    return summary_payload


def parse_args():
    ap = argparse.ArgumentParser(
        description="Post-merge tracks when one point cloud is mostly contained in another."
    )
    ap.add_argument(
        "--data_source",
        type=str,
        # default=".",
        default=".",
        help="Directory of scene track PKLs generated by build_tracks.py",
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
        default="sam_obj_seg_f5_score3_combine02_v016_track_pair_merge_scene_query_union_contain05_test",
        help="Output directory name.",
    )
    ap.add_argument("--scene_ids", type=str, default="", help="Comma separated scene ids")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--reverse", action="store_true", default=False)
    ap.add_argument("--overwrite", action="store_true", default=False)

    ap.add_argument("--voxel_size", type=float, default=0.16)
    ap.add_argument("--containment_thr", type=float, default=0.5)
    ap.add_argument("--min_overlap_voxels", type=int, default=10)
    ap.add_argument("--min_track_points", type=int, default=10)
    ap.add_argument("--min_track_voxels", type=int, default=10)
    ap.add_argument("--same_class_only", dest="same_class_only", action="store_true")
    ap.add_argument("--ignore_class", dest="same_class_only", action="store_false")
    ap.set_defaults(same_class_only=True)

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
