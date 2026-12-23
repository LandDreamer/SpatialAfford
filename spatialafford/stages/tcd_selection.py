"""No-score entity relaxation with the validated visibility and overlap rules."""

from spatialafford.randomness import stable_seed

import copy, inspect
import numpy as np
from .common import BASE, CFG, RAW, SOURCE, TRACK, atomic, module, relation

SELECT_SOURCE = (
    SOURCE
    / "selection/tcd.py"
)
RUNBASE = BASE


def frame_key(row):
    return str(row["video_id"]), str(row["frame_id"])


def vector_visibility(td):
    original = td._compute_projected_visible_detail
    source = inspect.getsource(original)
    begin = source.index("    visible_orig = []")
    end = source.index("    if visible_idx.size == 0:", begin)
    block = """    if lin_s.size:
        starts = np.concatenate((np.array([0], np.int64), np.flatnonzero(lin_s[1:] != lin_s[:-1]) + 1))
        sizes = np.diff(np.concatenate((starts, np.array([lin_s.size], np.int64))))
        nearest = z_s[starts].astype(np.float64)
        thresholds = (nearest + nearest * z_band_scale + z_band_bias).astype(z_s.dtype)
        keep = z_s <= np.repeat(thresholds, sizes)
        visible_idx = np.unique(idx_s[keep].astype(np.int64, copy=False))
    else:
        visible_idx = np.zeros((0,), dtype=np.int64)
"""
    exec(compile(source[:begin] + block + source[end:], str(SELECT_SOURCE), "exec"), td.__dict__)
    return original, td._compute_projected_visible_detail


def eligible_tracks(tracks, rel):
    names = set(relation()._ordered_lower_list(rel.get("main_object", [])))
    result = []
    for idx, track in enumerate(tracks):
        counter = track.get("name_counter") or {}
        length = int(track.get("track_len", 0))
        if not length or float(track.get("max_main_obj_conf", 0)) < 0.5:
            continue
        matched = [
            (float(counter.get(name, 0)) / length, name)
            for name in names
            if float(counter.get(name, 0)) / length >= 0.2
        ]
        if not matched:
            continue
        ratio, name = max(matched)
        seed = {
            "rank": len(result) + 1,
            "track_idx": idx,
            "merged_id": str(track.get("merged_id", "")),
            "matched_object": name,
            "matched_ratio": ratio,
            "locator_relation_satisfied": False,
            "llm_track_verify": {},
            "relation_check_relaxed": True,
        }
        result.append({"track_idx": idx, "track": track, "seed": seed})
    return result


def fast_visible_overlap(a, b):
    if a is None or b is None:
        return 0.0
    aa = np.asarray(a, dtype=np.int64).reshape(-1)
    bb = np.asarray(b, dtype=np.int64).reshape(-1)
    if not aa.size or not bb.size:
        return 0.0
    x = np.unique(aa)
    y = np.unique(bb)
    if x.size > y.size:
        x, y = y, x
    at = np.searchsorted(y, x)
    valid = at < y.size
    intersection = int(np.count_nonzero(y[at[valid]] == x[valid]))
    return intersection / float(max(1, int(aa.size + bb.size - intersection)))


def extend_views(td, fixed, candidates):
    # Fixed strict frames always remain. The source's global-visible point
    # overlap measure is retained, so only the eligibility gate is changed.
    bykey = {frame_key(r): r for r in candidates}
    chosen = [copy.deepcopy(f) for f in fixed]
    witnesses = [bykey[frame_key(f)] for f in fixed if frame_key(f) in bykey]
    seen = {frame_key(f) for f in fixed}
    counts = {"spatial_relaxed_full": 0, "spatial_relaxed_partial": 0}
    pair_cache = {}
    normalized = {}

    def overlap_of(a, b):
        if a is None or b is None:
            return 0.0
        key = tuple(sorted((id(a), id(b))))
        if key in pair_cache:
            return pair_cache[key]
        for array in [a, b]:
            if id(array) not in normalized:
                original = np.asarray(array, dtype=np.int64).reshape(-1)
                normalized[id(array)] = (array, np.unique(original), original.size)
        _, aa, n = normalized[id(a)]
        _, bb, m = normalized[id(b)]
        if aa.size > bb.size:
            aa, bb = bb, aa
        if not aa.size or not bb.size:
            ratio = 0.0
        else:
            pos = np.searchsorted(bb, aa)
            ok = pos < bb.size
            inter = int(np.count_nonzero(bb[pos[ok]] == aa[ok]))
            ratio = inter / float(max(1, n + m - inter))
        pair_cache[key] = ratio
        return ratio

    for full in [True, False]:
        pool = [
            r
            for r in candidates
            if bool(r.get("main_obj_fully_visible")) == full
            and int(r.get("visible_point_count", 0)) > 0
        ]
        pool.sort(
            key=lambda r: (
                -int(r["visible_point_count"]),
                -float(r.get("projected_visible_ratio", 0)),
                str(r["video_id"]),
                str(r["frame_id"]),
            )
        )
        threshold = 0.6
        while len(chosen) < 20:
            for rec in pool:
                if len(chosen) >= 20:
                    break
                if frame_key(rec) in seen:
                    continue
                overlap = max(
                    (
                        overlap_of(
                            rec.get("global_visible_point_indices"),
                            old.get("global_visible_point_indices"),
                        )
                        for old in witnesses
                    ),
                    default=0.0,
                )
                if witnesses and overlap > threshold:
                    continue
                phase = "spatial_relaxed_full" if full else "spatial_relaxed_partial"
                item = dict(rec)
                item.update(
                    selection_phase=phase,
                    relation_check_relaxed=True,
                    relaxed_overlap_threshold=threshold,
                )
                chosen.append(item)
                witnesses.append(rec)
                seen.add(frame_key(rec))
                counts[phase] += 1
            if len(chosen) >= 20 or threshold >= 1.0:
                break
            threshold = round(min(1.0, threshold + 0.1), 2)
    return chosen, counts


def select_scene(scene, requests, plan):
    td = module(SELECT_SOURCE, "relax_tcd")
    g = relation()
    if CFG.get("select_all_rgb_frames", False):
        from spatialafford.view_candidates import install_full_view_tracks

        install_full_view_tracks(g)
    ds = g.SceneFunTrackDataset(str(TRACK / (scene + ".pkl")), use_depth=False)
    tracks = g._build_all_tracks(ds.data_dict if isinstance(ds.data_dict, dict) else {})
    frames = ds.videos_info if isinstance(ds.videos_info, dict) else ds.frames_info
    parser = td.DataParser(str(RAW))
    scan = td._load_scene_scan_xyz(scene, parser, 0.05, 300000)
    selected = {}
    stats = []
    _, fast = vector_visibility(td)
    global_views = {}

    def cached_visibility(points, fi, *args, **kw):
        maximum = kw.get("max_points", args[0] if args else 80000)
        if points is scan and isinstance(fi, dict) and (maximum <= 0 or maximum >= len(scan)):
            key = (id(fi), kw.get("z_band_scale", 0.05), kw.get("z_band_bias", 0.05))
            if key not in global_views:
                global_views[key] = (fi, fast(points, fi, *args, **kw))
            return global_views[key][1]
        return fast(points, fi, *args, **kw)

    td._compute_projected_visible_detail = cached_visibility
    from .visibility_cache import install

    install(td, vectorize=False)
    for did in requests:
        info = plan[(scene, did)]
        rel = info["row"]["_desc_rel"]
        resolved = eligible_tracks(tracks, rel)
        points, ids = td._merge_desc_track_points(resolved, 0.08, 80000)
        relaxed = copy.deepcopy(rel)
        relaxed.update(relations=[], locator_object=[])
        seed = stable_seed("relax16", scene, did)
        candidates = (
            td._build_desc_frame_candidates(
                scene, resolved, frames, relaxed, points, scan, seed, seed, 0.05, 0.05
            )
            if len(points)
            else []
        )
        entity_index = {str(track.get("merged_id")): idx for idx, track in enumerate(tracks)}
        for candidate in candidates:
            candidate["track_idx"] = entity_index[str(candidate["merged_id"])]
        choices, counts = extend_views(td, info["fixed"], candidates)
        clean = []
        for r in choices:
            r = dict(r)
            r.pop("visible_point_indices", None)
            r.pop("global_visible_point_indices", None)
            clean.append(r)
        selected[did] = clean
        stats.append(
            {
                "query": scene + "_" + did,
                "strict_views": len(info["fixed"]),
                "relaxed_entity_candidates": len(resolved),
                "relaxed_frame_candidates": len(candidates),
                "selected": len(clean),
                "remaining_deficit": 20 - len(clean),
                **counts,
            }
        )
    atomic(
        RUNBASE / "selection" / (scene + ".json"),
        {
            "scene": scene,
            "selected": selected,
            "stats": stats,
            "obj_aff_score_used": False,
            "random_fill_used": False,
            "extra_CVC_spatial_judgment_required": False,
        },
    )
    print(
        "RELAXED_ENTITY_VIEWS_SELECTED",
        scene,
        len(requests),
        "remaining",
        sum(r["remaining_deficit"] for r in stats),
        flush=True,
    )


