import argparse, json, re, sys
from pathlib import Path
from typing import Optional

import numpy as np, tqdm
import open3d as o3d

_CODE = Path(".")
sys.path.append(str(Path(__file__).resolve().parent))

from spatialafford.data.scenefun3d.data_parser import DataParser
from spatialafford.io import PROJECTION_DIR

import aggregation_base as export_base


def _np_normalize(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a
    amin = float(np.nanmin(a))
    amax = float(np.nanmax(a))
    if not np.isfinite(amin) or not np.isfinite(amax) or (amax - amin) <= 1e-12:
        return np.zeros_like(a, dtype=np.float32)
    out = (a - amin) / (amax - amin)
    out = np.where(np.isfinite(out), out, 0.0)
    return out.astype(np.float32, copy=False)


def _load_meta_tag_to_union_points(
    pj: Path,
    scan_n: int,
    full_to_crop: Optional[np.ndarray] = None,
    max_pred_i: Optional[int] = None,
):
    meta = {
        "video_id": "",
        "t": "",
        "visit_id": "",
        "desc_id": "",
        "rank": None,
        "valid": False,
    }
    if not pj.is_file():
        return meta, {}, 0

    try:
        obj = json.loads(pj.read_text())
    except Exception:
        return meta, {}, 0

    if not isinstance(obj, dict):
        return meta, {}, 0

    meta["video_id"] = str(obj.get("video_id") or "")
    meta["t"] = str(obj.get("t") or "")
    meta["visit_id"] = str(obj.get("visit_id") or obj.get("scene_id") or "")
    meta["desc_id"] = str(obj.get("desc_id") or "")
    meta["rank"] = export_base._parse_rank_from_frame_key(pj.parent.name)

    if isinstance(obj.get("error"), str) and str(obj.get("error")).strip():
        return meta, {}, 0

    cands = obj.get("candidates", [])
    if not isinstance(cands, list):
        cands = []

    # compat: some files store only preds[*].candidates (optionally without per-candidate pred_i)
    if len(cands) == 0:
        preds = obj.get("preds", None)
        if isinstance(preds, list):
            for pr in preds:
                if not isinstance(pr, dict):
                    continue
                cc = pr.get("candidates")
                if not isinstance(cc, list):
                    continue
                for x in cc:
                    if not isinstance(x, dict):
                        continue
                    if "pred_i" not in x:
                        xx = dict(x)
                        xx["pred_i"] = pr.get("pred_i", 0)
                        cands.append(xx)
                    else:
                        cands.append(x)

    meta["valid"] = bool(meta["visit_id"]) and bool(meta["desc_id"]) and bool(meta["video_id"]) and bool(meta["t"])
    if not bool(meta["valid"]):
        return meta, {}, 0

    active_pred_indices: list[int] = []
    active_pred_seen: set[int] = set()
    for c in cands:
        if not isinstance(c, dict):
            continue
        try:
            pi = int(c.get("pred_i", 0))
        except Exception:
            pi = 0
        if int(pi) < 0:
            continue
        if max_pred_i is not None and int(pi) >= int(max_pred_i):
            continue
        if int(pi) not in active_pred_seen:
            active_pred_seen.add(int(pi))
            active_pred_indices.append(int(pi))

    if not active_pred_indices and any(isinstance(c, dict) for c in cands):
        active_pred_indices = [0]

    tag_to_pts: dict[str, set[int]] = {f"pred{i}": set() for i in active_pred_indices}
    active_pred_tags = set(tag_to_pts)

    for c in cands:
        if not isinstance(c, dict):
            continue
        try:
            pi = int(c.get("pred_i", 0))
        except Exception:
            pi = 0
        if int(pi) < 0:
            continue
        if max_pred_i is not None and int(pi) >= int(max_pred_i):
            continue

        tag = f"pred{int(pi)}"
        if tag not in active_pred_tags:
            continue

        pts_any = c.get("point_indices") or []
        if not isinstance(pts_any, (list, tuple)):
            continue

        s = tag_to_pts[tag]
        for x in pts_any:
            try:
                ii = int(x)
            except Exception:
                continue
            if 0 <= ii < int(scan_n):
                if full_to_crop is not None:
                    jj = int(full_to_crop[ii])
                    if jj >= 0:
                        s.add(jj)
                else:
                    s.add(ii)

    return meta, tag_to_pts, int(len(active_pred_indices))


def _keep_largest_dbscan_cluster(
    xyz: np.ndarray,
    pred_mask: np.ndarray,
    eps: float,
    min_points: int,
) -> np.ndarray:
    mask = np.asarray(pred_mask, dtype=np.uint8).reshape(-1)
    pts = np.asarray(xyz, dtype=np.float32)
    if mask.size == 0 or pts.ndim != 2 or pts.shape[0] != mask.size or pts.shape[1] != 3:
        return mask

    active_idx = np.flatnonzero(mask > 0)
    if active_idx.size == 0:
        return mask

    cluster_pts = pts[active_idx]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(cluster_pts.astype(np.float64, copy=False))

    try:
        labels = np.asarray(
            pcd.cluster_dbscan(
                eps=float(eps),
                min_points=max(1, int(min_points)),
                print_progress=False,
            ),
            dtype=np.int32,
        )
    except Exception:
        return mask

    valid = labels >= 0
    if not np.any(valid):
        return mask

    uniq, counts = np.unique(labels[valid], return_counts=True)
    keep_label = int(uniq[np.argmax(counts)])
    kept_idx = active_idx[labels == keep_label]

    out = np.zeros_like(mask, dtype=np.uint8)
    out[kept_idx] = 1
    return out


def main():
    default_best_dir = "."
    default_data_root = "."
    default_save_dir = "."

    ap = argparse.ArgumentParser()
    ap.add_argument("--best_dir", default=default_best_dir)
    ap.add_argument("--data_root", default=default_data_root)
    ap.add_argument("--save_dir", default=default_save_dir)
    ap.add_argument("--proj_dirname", default=PROJECTION_DIR)
    ap.add_argument("--visit_ids", default="")
    ap.add_argument("--max_scenes", type=int, default=0)
    ap.add_argument("--desc_id", default="")
    ap.add_argument("--max_descs", type=int, default=0)
    ap.add_argument("--layout", default="auto", choices=["auto", "topframes_origin", "novel_view_topk"])
    ap.add_argument("--use_frames", type=int, default=1, help="Number of frames/units to use (applies to both layouts)")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--use_crop", dest="use_crop", action="store_true")
    ap.add_argument("--no_use_crop", dest="use_crop", action="store_false")
    ap.set_defaults(use_crop=False)
    ap.add_argument("--num_preds", type=int, default=1)
    ap.add_argument("--post_dbscan", dest="post_dbscan", action="store_true")
    ap.add_argument("--no_post_dbscan", dest="post_dbscan", action="store_false")
    ap.set_defaults(post_dbscan=False)
    ap.add_argument("--dbscan_eps", type=float, default=0.02)
    ap.add_argument("--dbscan_min_points", type=int, default=10)
    ap.add_argument("--overwrite", dest="overwrite", action="store_true")
    ap.add_argument("--no_overwrite", dest="overwrite", action="store_false")
    ap.set_defaults(overwrite=True)
    a = ap.parse_args()

    best_dir, save_dir = Path(a.best_dir), Path(a.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = save_dir / "predicted_masks"; pred_dir.mkdir(parents=True, exist_ok=True)

    visits = [s.strip() for s in str(a.visit_ids).split(",") if s.strip()] if str(a.visit_ids).strip() else sorted([p.name for p in best_dir.iterdir() if p.is_dir()])
    if int(a.max_scenes) > 0:
        visits = visits[: int(a.max_scenes)]

    p = DataParser(a.data_root)
    tasks = []
    for vid in visits:
        scene_dir = best_dir / str(vid)
        if not scene_dir.exists():
            continue
        for dd in sorted([d for d in scene_dir.iterdir() if d.is_dir()]):
            parts = str(dd.name).split("_", 1)
            if not parts or not parts[0].strip():
                continue
            did = str(parts[0]).strip()
            if str(a.desc_id).strip() and did != str(a.desc_id).strip():
                continue
            tasks.append((str(vid), did, dd))
    if int(a.max_descs) > 0:
        tasks = tasks[: int(a.max_descs)]

    scan_cache = {}

    for scene_id, desc_id, desc_dir in tqdm.tqdm(tasks, total=len(tasks), desc="export_lift_txt", unit="desc"):
        out_list_txt = save_dir / f"{scene_id}_{desc_id}.txt"
        if out_list_txt.exists() and (not bool(a.overwrite)):
            continue

        if scene_id not in scan_cache:
            pcd = p.get_laser_scan(scene_id)
            scan_cache[scene_id] = np.asarray(pcd.points, dtype=np.float32)
        scan_xyz_raw = np.asarray(scan_cache[scene_id], np.float32)
        scan_n = int(scan_xyz_raw.shape[0])

        layout = str(a.layout)
        if layout == "auto":
            proj_root = desc_dir / str(a.proj_dirname)
            if (proj_root / "projected_candidates.json").exists() or any(re.match(r"^top(\d+)$", pp.name) for pp in (proj_root.iterdir() if proj_root.exists() else []) if pp.is_dir()):
                layout = "novel_view_topk"
            else:
                layout = "topframes_origin"

        units = export_base._discover_proj_units(desc_dir, str(a.proj_dirname), layout)
        use_frames = int(getattr(a, "use_frames", 1))
        if use_frames > 0:
            units = units[: use_frames]

        full_n = int(scan_n)
        full_to_crop = None
        cropped_idx = None
        scan_xyz_used = scan_xyz_raw

        if bool(getattr(a, "use_crop", False)):
            try:
                cm = np.asarray(p.get_crop_mask(scene_id), dtype=bool).reshape(-1)
            except Exception:
                cm = None
            if cm is not None and int(cm.size) == int(full_n) and np.any(cm) and int(np.count_nonzero(cm)) < int(full_n):
                cropped_idx = np.where(cm)[0].astype(np.int64, copy=False)
                full_to_crop = np.full((full_n,), -1, np.int64)
                full_to_crop[cropped_idx] = np.arange(int(cropped_idx.size), dtype=np.int64)
                scan_xyz_used = np.asarray(scan_xyz_raw, np.float32)[cropped_idx]

        used_n = int(scan_xyz_used.shape[0])
        acc = np.zeros((used_n,), np.float32)
        n_views = 0

        num_preds = max(1, int(a.num_preds))

        for u in units:
            pj = Path(u) / "projected_candidates.json"
            meta, tag_to_pts, view_count = _load_meta_tag_to_union_points(
                pj,
                full_n,
                full_to_crop=full_to_crop,
                max_pred_i=int(num_preds),
            )
            if not bool(meta.get("valid", False)):
                continue

            n_views += int(view_count)

            for pts_union in (tag_to_pts or {}).values():
                if not pts_union:
                    continue
                idx = np.fromiter(pts_union, dtype=np.int64)
                idx = idx[(idx >= 0) & (idx < used_n)]
                if idx.size:
                    acc[np.unique(idx)] += 1.0

        denom = max(1, int(n_views))
        p_f = _np_normalize(acc / float(denom))
        pred_used = (p_f > float(a.threshold)).astype(np.uint8)

        if bool(getattr(a, "post_dbscan", False)):
            pred_used = _keep_largest_dbscan_cluster(
                scan_xyz_used,
                pred_used,
                eps=float(a.dbscan_eps),
                min_points=int(a.dbscan_min_points),
            )

        conf = float(p_f[pred_used > 0].max() if np.any(pred_used > 0) else 0.0)

        if full_to_crop is not None and cropped_idx is not None and int(cropped_idx.size) == int(used_n):
            pred_mask = np.zeros((full_n,), np.uint8)
            pred_mask[cropped_idx] = pred_used
        else:
            pred_mask = pred_used

        # still write a single mask (_0) to txt
        export_base._write_pred_files(
            save_dir,
            pred_dir,
            scene_id,
            desc_id,
            [pred_mask],
            [conf],
            bool(a.overwrite),
        )


if __name__ == "__main__":
    main()
