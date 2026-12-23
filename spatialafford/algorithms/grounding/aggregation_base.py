import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import tqdm

_CODE = Path(".")

from spatialafford.data.scenefun3d.data_parser import DataParser


def rle_encode(mask: np.ndarray):
    mask = np.concatenate([[0], mask.astype(np.uint8, copy=False), [0]])
    runs = np.where(mask[1:] != mask[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(int(x)) for x in runs.tolist())


def _write_pred_files(
    save_dir: Path,
    pred_dir: Path,
    scene_id: str,
    desc_id: str,
    pred_masks: list[np.ndarray],
    confs: list[float],
    overwrite: bool,
):
    out_list_txt = Path(save_dir) / f"{scene_id}_{desc_id}.txt"
    if out_list_txt.exists() and (not bool(overwrite)):
        return

    n = max(int(len(pred_masks)), int(len(confs)))
    if n <= 0:
        n = 1

    lines = []
    for i in range(int(n)):
        pm = pred_masks[i] if i < int(len(pred_masks)) else None
        cf = confs[i] if i < int(len(confs)) else 0.0

        if pm is None:
            pm = np.zeros((1,), dtype=np.uint8)

        enc = rle_encode(np.asarray(pm, dtype=np.uint8).reshape(-1))
        mask_txt = Path(pred_dir) / f"{scene_id}_{desc_id}_{i}.txt"
        with open(mask_txt, "w") as f:
            f.write(enc)

        rel = f"predicted_masks/{scene_id}_{desc_id}_{i}.txt"
        lines.append(f"{rel} {float(cf)}\n")

    with open(out_list_txt, "w") as f_scene:
        f_scene.writelines(lines)


def _parse_rank_from_frame_key(frame_key: str):
    m = re.match(r"^rank_(\d+)_vid_.*_t_.*$", str(frame_key))
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _pick_best_candidate(cands):
    best = None
    best_score = -1.0
    best_n = -1
    for c in cands or []:
        if not isinstance(c, dict):
            continue
        try:
            sc = float(c.get("score", 0.0))
        except Exception:
            sc = 0.0
        nn = None
        try:
            nn = int(c.get("num_points", -1))
        except Exception:
            nn = None
        if nn is None or nn < 0:
            try:
                nn = int(len(c.get("point_indices", []) or []))
            except Exception:
                nn = 0
        if (sc > best_score) or (sc == best_score and nn > best_n):
            best_score = sc
            best_n = nn
            best = c
    return best


def _load_point_set_from_candidate(best: dict, scan_n: int) -> set:
    pts = set()
    if not isinstance(best, dict):
        return pts
    for x in best.get("point_indices") or []:
        try:
            ii = int(x)
        except Exception:
            continue
        if 0 <= ii < int(scan_n):
            pts.add(ii)
    return pts


def _load_best_point_sets(project_json_path: Path, scan_n: int, include_near_far: bool) -> list[set]:
    records = _load_candidate_records(project_json_path, scan_n, include_near_far)
    return [r["points"] for r in records]


def _candidate_to_record(c: dict, scan_n: int) -> dict:
    pts = _load_point_set_from_candidate(c, scan_n)
    try:
        score = float(c.get("score", 0.0))
    except Exception:
        score = 0.0

    num_points = None
    try:
        num_points = int(c.get("num_points", -1))
    except Exception:
        num_points = None
    if num_points is None or num_points < 0:
        num_points = int(len(pts))

    try:
        pred_i = int(c.get("pred_i", -1))
    except Exception:
        pred_i = -1
    try:
        mask_i = int(c.get("mask_i", -1))
    except Exception:
        mask_i = -1

    return {
        "points": pts,
        "score": float(score),
        "num_points": int(num_points),
        "pred_i": int(pred_i),
        "mask_i": int(mask_i),
    }


def _load_candidate_records(project_json_path: Path, scan_n: int, include_near_far: bool) -> list[dict]:
    if not project_json_path.exists():
        return []
    try:
        obj = json.loads(project_json_path.read_text())
    except Exception:
        return []

    cands = obj.get("candidates", [])
    if not isinstance(cands, list) or len(cands) == 0:
        cands = []
        preds = obj.get("preds", None)
        if isinstance(preds, list):
            for pr in preds:
                if not isinstance(pr, dict):
                    continue
                cc = pr.get("candidates")
                if isinstance(cc, list):
                    cands.extend([x for x in cc if isinstance(x, dict)])

    has_view_tag = any(isinstance(c, dict) and ("view_tag" in c) for c in cands)

    allowed = None
    if has_view_tag:
        allowed = {"base"}
        if bool(include_near_far):
            allowed |= {"near", "far"}

    out: list[dict] = []
    for c in cands:
        if not isinstance(c, dict):
            continue
        if allowed is not None:
            vt = str(c.get("view_tag", ""))
            if vt not in allowed:
                continue
        out.append(_candidate_to_record(c, scan_n))

    return out


def _rank_records(records: list[dict], num_points_tiebreak: str) -> list[dict]:
    tb = str(num_points_tiebreak)
    if tb not in {"max", "min"}:
        tb = "max"

    out: list[dict] = []
    for r in records or []:
        if not isinstance(r, dict):
            continue
        pts = r.get("points")
        if not isinstance(pts, set):
            continue
        try:
            sc = float(r.get("score", 0.0))
        except Exception:
            sc = 0.0
        try:
            nn = int(r.get("num_points", -1))
        except Exception:
            nn = -1
        if nn < 0:
            nn = int(len(pts))
        rr = dict(r)
        rr["score"] = float(sc)
        rr["num_points"] = int(nn)
        out.append(rr)

    if tb == "max":
        return sorted(out, key=lambda r: (float(r.get("score", 0.0)), int(r.get("num_points", -1))), reverse=True)

    return sorted(out, key=lambda r: (float(r.get("score", 0.0)), -int(r.get("num_points", -1))), reverse=True)


def _pick_best_record(records: list[dict], num_points_tiebreak: str) -> dict | None:
    ranked = _rank_records(records, str(num_points_tiebreak))
    return ranked[0] if ranked else None


def _intersect_count_sets(a: set, b: set) -> int:
    if (not isinstance(a, set)) or (not isinstance(b, set)):
        return 0
    if len(a) == 0 or len(b) == 0:
        return 0

    if len(a) <= len(b):
        small, large = a, b
    else:
        small, large = b, a

    inter = 0
    for x in small:
        if x in large:
            inter += 1
    return int(inter)


def _iou_sets(a: set, b: set) -> float:
    if (not isinstance(a, set)) or (not isinstance(b, set)):
        return 0.0
    if len(a) == 0 and len(b) == 0:
        return 1.0
    if len(a) == 0 or len(b) == 0:
        return 0.0

    inter = _intersect_count_sets(a, b)
    union = len(a) + len(b) - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _contain_ratio_sets(a: set, b: set) -> float:
    if (not isinstance(a, set)) or (not isinstance(b, set)):
        return 0.0
    if len(a) == 0 and len(b) == 0:
        return 1.0
    if len(a) == 0 or len(b) == 0:
        return 0.0

    mn = len(a) if len(a) < len(b) else len(b)
    if mn <= 0:
        return 0.0

    inter = _intersect_count_sets(a, b)
    return float(inter) / float(mn)


class _DSU:
    def __init__(self, n: int):
        self.parent = list(range(int(n)))
        self.rank = [0] * int(n)

    def find(self, x: int) -> int:
        x = int(x)
        p = self.parent[x]
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a: int, b: int):
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
            return
        if self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
            return
        self.parent[rb] = ra
        self.rank[ra] += 1


def _group_records_by_iou(records: list[dict], iou_thr: float, contain_thr: float) -> list[list[dict]]:
    recs = [
        r
        for r in (records or [])
        if isinstance(r, dict) and isinstance(r.get("points"), set) and len(r.get("points")) > 0
    ]
    n = int(len(recs))
    if n == 0:
        return []

    if float(iou_thr) < 0 and float(contain_thr) < 0:
        return [recs]

    thr = float(iou_thr)
    if thr <= 0:
        thr = 0.0
    if thr > 1:
        thr = 1.0

    cthr = float(contain_thr)
    if cthr <= 0:
        cthr = 0.0
    if cthr > 1:
        cthr = 1.0

    sizes = [int(len(r.get("points"))) for r in recs]
    dsu = _DSU(n)

    for i in range(n):
        si = sizes[i]
        ai = recs[i]["points"]
        for j in range(i + 1, n):
            sj = sizes[j]
            mn = si if si < sj else sj
            mx = sj if si < sj else si
            if mx <= 0:
                continue
            bj = recs[j]["points"]

            inter = _intersect_count_sets(ai, bj)
            if inter <= 0:
                continue

            iou_ok = False
            if thr > 0:
                if (float(mn) / float(mx)) >= thr:
                    union = si + sj - inter
                    if union > 0 and (float(inter) / float(union)) >= thr:
                        iou_ok = True

            contain_ok = False
            if cthr > 0:
                if (float(inter) / float(mn)) >= cthr:
                    contain_ok = True

            if iou_ok or contain_ok:
                dsu.union(i, j)

    groups = {}
    for i, r in enumerate(recs):
        root = dsu.find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(r)

    return list(groups.values())


def _sort_groups(groups: list[list[dict]], num_points_tiebreak: str) -> list[list[dict]]:
    if not groups:
        return []

    tb = str(num_points_tiebreak)
    if tb not in {"max", "min"}:
        tb = "max"

    def _max_score(g: list[dict]) -> float:
        ms = -1.0
        for r in g:
            try:
                ms = max(ms, float(r.get("score", 0.0)))
            except Exception:
                ms = max(ms, 0.0)
        return float(ms)

    def _max_points(g: list[dict]) -> int:
        mp = -1
        for r in g:
            try:
                mp = max(mp, int(r.get("num_points", -1)))
            except Exception:
                mp = max(mp, -1)
        return int(mp)

    def _min_points(g: list[dict]) -> int:
        mp = 10**18
        for r in g:
            try:
                v = int(r.get("num_points", -1))
            except Exception:
                v = -1
            if v < 0:
                continue
            mp = min(mp, v)
        if mp == 10**18:
            return -1
        return int(mp)

    if tb == "max":
        return sorted(
            groups,
            key=lambda g: (int(len(g)), _max_score(g), _max_points(g)),
            reverse=True,
        )

    return sorted(
        groups,
        key=lambda g: (int(len(g)), _max_score(g), -_min_points(g)),
        reverse=True,
    )


def _pick_best_group(groups: list[list[dict]], num_points_tiebreak: str) -> list[dict] | None:
    gs = _sort_groups(groups, str(num_points_tiebreak))
    return gs[0] if gs else None


def _pick_group_and_best(groups: list[list[dict]], num_points_tiebreak: str) -> dict | None:
    g = _pick_best_group(groups, str(num_points_tiebreak))
    if not g:
        return None
    return _pick_best_record(g, str(num_points_tiebreak))

    
def _discover_proj_units(desc_dir: Path, proj_dirname: str, layout: str) -> list[Path]:
    proj_root = desc_dir / str(proj_dirname)
    if not proj_root.exists():
        return []

    if str(layout) == "topframes_origin":
        frame_dirs = []
        for fd in proj_root.iterdir():
            if not fd.is_dir():
                continue
            rk = _parse_rank_from_frame_key(fd.name)
            if rk is None:
                continue
            frame_dirs.append((int(rk), fd))
        frame_dirs.sort(key=lambda x: int(x[0]))
        return [p for _, p in frame_dirs]

    if (proj_root / "projected_candidates.json").exists():
        return [proj_root]

    top_dirs = []
    for sd in proj_root.iterdir():
        if not sd.is_dir():
            continue
        m = re.match(r"^top(\d+)$", sd.name)
        if not m:
            continue
        top_dirs.append((int(m.group(1)), sd))
    top_dirs.sort(key=lambda x: int(x[0]))
    return [p for _, p in top_dirs]


def _np_normalize(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a
    amin = float(np.nanmin(a))
    amax = float(np.nanmax(a))
    if (not np.isfinite(amin)) or (not np.isfinite(amax)) or (amax - amin) <= 1e-12:
        return np.zeros_like(a, dtype=np.float32)
    out = (a - amin) / (amax - amin)
    out = np.where(np.isfinite(out), out, 0.0)
    return out.astype(np.float32, copy=False)


def _aggregate_point_sets(point_sets: list[set], scan_n: int, agg: str, ratio_thr: float) -> np.ndarray:
    pred_mask = np.zeros((int(scan_n),), dtype=np.uint8)
    used = [s for s in point_sets if isinstance(s, set)]
    if len(used) == 0:
        return pred_mask

    if str(agg) == "union":
        union = set()
        for s in used:
            union |= s
        if union:
            pred_mask[np.fromiter(union, dtype=np.int64)] = 1
        return pred_mask

    counts = {}
    for s in used:
        for ii in s:
            counts[ii] = int(counts.get(ii, 0)) + 1

    used_n = max(1, len(used))

    if str(agg) == "voting":
        thr = (used_n // 2) + 1
        idxs = [ii for ii, cc in counts.items() if int(cc) >= int(thr)]
        if idxs:
            pred_mask[np.asarray(idxs, dtype=np.int64)] = 1
        return pred_mask

    if str(agg) == "ratio":
        thr = float(ratio_thr)
        if thr <= 0:
            thr = 0.0
        if thr > 1:
            thr = 1.0
        idxs = [ii for ii, cc in counts.items() if (float(cc) / float(used_n)) >= thr]
        if idxs:
            pred_mask[np.asarray(idxs, dtype=np.int64)] = 1
        return pred_mask

    raise ValueError(f"Unknown agg: {agg}")


def _aggregate_point_sets_lift_ratio(point_sets: list[set], scan_n: int, ratio_thr: float) -> tuple[np.ndarray, float]:
    pred_mask = np.zeros((int(scan_n),), dtype=np.uint8)
    used = [s for s in point_sets if isinstance(s, set) and len(s) > 0]
    if len(used) == 0:
        return pred_mask, 0.0

    acc = np.zeros((int(scan_n),), dtype=np.float32)
    for s in used:
        idx = np.fromiter(s, dtype=np.int64)
        idx = idx[(idx >= 0) & (idx < int(scan_n))]
        if idx.size:
            acc[np.unique(idx)] += 1.0

    ratio = _np_normalize(acc / float(max(1, len(used))))
    pred_mask[ratio > float(ratio_thr)] = 1
    conf = float(ratio.max()) if ratio.size else 0.0
    return pred_mask, conf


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
    # default_best_dir = "."
    # default_data_root = "."
    # default_save_dir = "."
    # default_proj_dirname = "qwen3_8b_think_sam2_topframe_nofuncobj_topk_fixprompt"

    default_best_dir = "."
    default_data_root = "." 
    default_save_dir = "."
    default_proj_dirname = "qwen3_8b_think_sam2_topframe_nofuncobj_topk_fixprompt"

    ap = argparse.ArgumentParser()
    ap.add_argument("--best_dir", default=default_best_dir)
    ap.add_argument("--data_root", default=default_data_root)
    ap.add_argument("--save_dir", default=default_save_dir)
    ap.add_argument("--proj_dirname", default=default_proj_dirname, help="Subfolder under each desc_dir that contains per-frame outputs")

    ap.add_argument("--visit_ids", default="", help="Empty = all visits under best_dir")
    ap.add_argument("--max_scenes", type=int, default=0, help="Only process first N scenes. 0 = no limit")
    ap.add_argument("--desc_id", default="", help="Empty = all descriptions")
    ap.add_argument("--max_descs", type=int, default=0, help="0 = no limit")

    ap.add_argument("--layout", default="auto", choices=["auto", "topframes_origin", "novel_view_topk"])
    ap.add_argument("--use_frames", type=int, default=50, help="For layout=topframes_origin: use first N ranked frames")
    ap.add_argument("--topk", type=int, default=1, help="For layout=novel_view_topk: use first K topXX units")

    ap.add_argument("--include_near_far", dest="include_near_far", action="store_true")
    ap.add_argument("--no_include_near_far", dest="include_near_far", action="store_false")
    ap.set_defaults(include_near_far=False)

    ap.add_argument("--agg", default="group_ratio", choices=["union", "voting", "ratio", "best", "group_best", "group_ratio"])
    ap.add_argument("--ratio_thr", type=float, default=0.7)
    ap.add_argument("--iou_thr", type=float, default=0.5, help="For agg=group_best/group_ratio: IoU threshold to cluster candidates")
    ap.add_argument("--contain_thr", type=float, default=0.7, help="For agg=group_best/group_ratio: merge if intersection/min(area) >= contain_thr")
    ap.add_argument(
        "--merge_all_pred_one_group",
        action="store_true",
        help="For agg=group_best/group_ratio: force all candidates into one group (equivalent to --iou_thr -1 --contain_thr -1)",
    )
    ap.add_argument("--num_points_tiebreak", default="max", choices=["max", "min"], help="When scores tie: pick candidate with more points (max) or fewer points (min)")
    ap.add_argument("--num_preds", type=int, default=20, help="How many predictions to export per (scene, desc)")
    ap.add_argument("--post_dbscan", dest="post_dbscan", action="store_true")
    ap.add_argument("--no_post_dbscan", dest="post_dbscan", action="store_false")
    ap.set_defaults(post_dbscan=True)
    ap.add_argument("--dbscan_eps", type=float, default=0.02)
    ap.add_argument("--dbscan_min_points", type=int, default=10)

    ap.add_argument(
        "--task_range",
        default="",
        help="Optional slice over (scene, desc) tasks after filtering/sorting, e.g. '0:100', '100:200', ':500', ':-1'",
    )

    ap.add_argument("--overwrite", dest="overwrite", action="store_true")
    ap.add_argument("--no_overwrite", dest="overwrite", action="store_false")
    ap.set_defaults(overwrite=True)

    a = ap.parse_args()

    best_dir = Path(a.best_dir)
    save_dir = Path(a.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = save_dir / "predicted_masks"
    pred_dir.mkdir(parents=True, exist_ok=True)

    if str(a.visit_ids).strip():
        visits = [s.strip() for s in str(a.visit_ids).split(",") if s.strip()]
    else:
        visits = sorted([p.name for p in best_dir.iterdir() if p.is_dir()])

    if int(getattr(a, "max_scenes", 0)) > 0:
        visits = visits[: int(a.max_scenes)]

    p = DataParser(a.data_root)

    tasks = []
    for visit_id in visits:
        scene_id = str(visit_id)
        scene_dir = best_dir / scene_id
        if not scene_dir.exists():
            continue

        for desc_dir in sorted([d for d in scene_dir.iterdir() if d.is_dir()]):
            parts = str(desc_dir.name).split("_", 1)
            if len(parts) < 1 or (not parts[0].strip()):
                continue
            desc_id = str(parts[0]).strip()
            if str(a.desc_id).strip() and desc_id != str(a.desc_id).strip():
                continue
            tasks.append((scene_id, desc_id, desc_dir))

    if int(a.max_descs) > 0:
        tasks = tasks[: int(a.max_descs)]

    if str(getattr(a, "task_range", "")).strip():
        m = re.match(r"^\s*(-?\d*)\s*:\s*(-?\d*)\s*$", str(a.task_range))
        if not m:
            raise ValueError(f"Bad --task_range '{a.task_range}', expected like 'start:end' (python slice)")
        s0, s1 = m.group(1), m.group(2)
        start = int(s0) if str(s0).strip() != "" else None
        end = int(s1) if str(s1).strip() != "" else None
        tasks = tasks[slice(start, end)]

    scan_xyz_cache = {}

    for scene_id, desc_id, desc_dir in tqdm.tqdm(tasks, total=len(tasks), desc="export_txt", unit="desc"):
        if scene_id not in scan_xyz_cache:
            try:
                pcd = p.get_laser_scan(str(scene_id))
                scan_xyz_cache[scene_id] = np.asarray(pcd.points, dtype=np.float32)
            except Exception:
                scan_xyz_cache[scene_id] = np.zeros((1, 3), dtype=np.float32)

        scan_xyz = np.asarray(scan_xyz_cache[scene_id], dtype=np.float32)
        scan_n = int(scan_xyz.shape[0])

        out_list_txt = save_dir / f"{scene_id}_{desc_id}.txt"
        if out_list_txt.exists() and (not bool(a.overwrite)):
            continue

        layout = str(a.layout)
        if layout == "auto":
            proj_root = desc_dir / str(a.proj_dirname)
            if (proj_root / "projected_candidates.json").exists() or any(
                re.match(r"^top(\d+)$", p.name) for p in (proj_root.iterdir() if proj_root.exists() else []) if p.is_dir()
            ):
                layout = "novel_view_topk"
            else:
                layout = "topframes_origin"

        units = _discover_proj_units(desc_dir, str(a.proj_dirname), layout)
        if layout == "topframes_origin":
            use_n = max(1, int(a.use_frames))
            units = units[:use_n]
        else:
            k = max(1, int(a.topk))
            units = units[:k]

        all_records: list[dict] = []
        for u in units:
            pj = u / "projected_candidates.json"
            all_records.extend(
                _load_candidate_records(pj, int(scan_n), bool(a.include_near_far))
            )

        used_sets = [r.get("points", set()) for r in all_records if isinstance(r, dict)]
        used_sets = [s for s in used_sets if isinstance(s, set)]

        used_n = max(1, len(used_sets))
        nonempty = sum(1 for s in used_sets if len(s) > 0)

        num_preds = max(1, int(a.num_preds))

        pred_masks: list[np.ndarray] = []
        confs: list[float] = []

        if str(a.agg) in {"group_best", "group_ratio"}:
            iou_thr = float(a.iou_thr)
            contain_thr = float(a.contain_thr)
            if bool(getattr(a, "merge_all_pred_one_group", False)):
                iou_thr = -1.0
                contain_thr = -1.0
            groups = _group_records_by_iou(all_records, float(iou_thr), float(contain_thr))
            groups_sorted = _sort_groups(groups, str(a.num_points_tiebreak))

            for g in groups_sorted[: int(num_preds)]:
                if str(a.agg) == "group_best":
                    pred_mask = np.zeros((int(scan_n),), dtype=np.uint8)
                    conf = 0.0
                    best = _pick_best_record(g, str(a.num_points_tiebreak))
                    if isinstance(best, dict):
                        pts = best.get("points", set())
                        if isinstance(pts, set) and len(pts) > 0:
                            pred_mask[np.fromiter(pts, dtype=np.int64)] = 1
                        try:
                            conf = float(best.get("score", 0.0))
                        except Exception:
                            conf = 0.0
                else:
                    group_sets = [r.get("points", set()) for r in g if isinstance(r, dict)]
                    group_sets = [s for s in group_sets if isinstance(s, set)]
                    pred_mask, conf = _aggregate_point_sets_lift_ratio(
                        group_sets,
                        int(scan_n),
                        float(a.ratio_thr),
                    )

                pred_masks.append(pred_mask)
                confs.append(float(conf))

        elif str(a.agg) == "best":
            pred_mask = np.zeros((int(scan_n),), dtype=np.uint8)
            conf = 0.0
            best = _pick_best_record(all_records, str(a.num_points_tiebreak))
            if isinstance(best, dict):
                pts = best.get("points", set())
                if isinstance(pts, set) and len(pts) > 0:
                    pred_mask[np.fromiter(pts, dtype=np.int64)] = 1
                try:
                    conf = float(best.get("score", 0.0))
                except Exception:
                    conf = 0.0
            pred_masks = [pred_mask]
            confs = [float(conf)]

        else:
            pred_mask = _aggregate_point_sets(
                used_sets,
                int(scan_n),
                str(a.agg),
                float(a.ratio_thr),
            )
            conf = float(nonempty) / float(used_n)
            pred_masks = [pred_mask]
            confs = [float(conf)]

        if len(pred_masks) == 0:
            pred_masks = [np.zeros((int(scan_n),), dtype=np.uint8)]
            confs = [0.0]
        elif len(pred_masks) < int(num_preds):
            pred_masks.extend([np.zeros((int(scan_n),), dtype=np.uint8) for _ in range(int(num_preds) - len(pred_masks))])
            confs.extend([0.0 for _ in range(int(num_preds) - len(confs))])

        if bool(getattr(a, "post_dbscan", False)):
            pred_masks = [
                _keep_largest_dbscan_cluster(
                    scan_xyz,
                    pm,
                    eps=float(a.dbscan_eps),
                    min_points=int(a.dbscan_min_points),
                )
                for pm in pred_masks
            ]

        _write_pred_files(save_dir, pred_dir, scene_id, desc_id, pred_masks, confs, bool(a.overwrite))

        


if __name__ == "__main__":
    main()
