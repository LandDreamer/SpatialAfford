"""Run the unchanged CVC geometric candidate finder once for all models."""

import argparse, concurrent.futures as cf, json, time
from .common import CFG, GEO, REL, ROOT, SCENES, TRACK, atomic, initialize, relation


def _query_row(did, context):
    m, scene, scene_js, relations, tracks, frames, index = context
    text = m._try_get_desc_text(scene_js, did) or relations[did].get("description", "")
    picked = m.find_topk_track_frames(
        tracks=tracks,
        frames=frames,
        desc_rel=relations[did],
        topk=100,
        max_tracks=0,
        min_matched_ratio=0.2,
        min_main_obj_conf=0.5,
        use_locator_relations=True,
        keep_unsatisfied_locator_tracks=False,
        frame_index=index,
        llm_relation_view_topk=3,
    )
    if any("llm_track_verify" in x for x in picked["rows"]):
        raise RuntimeError("Model outputs appeared in geometric inputs")
    return {"scene": scene, "desc_id": did, "text": text, "picked": picked}


def one(scene):
    out = GEO / (scene + ".json")
    if out.exists():
        return json.loads(out.read_text())["candidate_count"]
    m = relation()
    # CVC can retain real observations while later HAL uses the full RGB pool.
    expand_views = CFG.get("cvc_select_all_rgb_frames", CFG.get("select_all_rgb_frames", False))
    if expand_views:
        from spatialafford.view_candidates import install_full_view_tracks

        install_full_view_tracks(m)
    scene_js = m._load_scene(scene, m.DEFAULT_SCENE_JSON_ROOT)
    relations = m._load_scene_desc_obj_rel(REL, scene)
    ds = m.SceneFunTrackDataset(str(TRACK / (scene + ".pkl")), use_depth=False)
    tracks = m._build_all_tracks(ds.data_dict if isinstance(ds.data_dict, dict) else {})
    frames = ds.videos_info if isinstance(ds.videos_info, dict) else ds.frames_info
    index = m._build_frame_instance_index(tracks)
    context = (m, scene, scene_js, relations, tracks, frames, index)
    rows = [_query_row(did, context) for did in sorted(relations, key=m._num_sort_key)]
    count = sum(len(row["picked"]["rows"]) for row in rows)
    atomic(
        out,
        {
            "scene": scene,
            "rows": rows,
            "candidate_count": count,
            "parameters": {
                "topk": 100,
                "max_tracks": 0,
                "min_matched_ratio": 0.2,
                "min_main_obj_conf": 0.5,
                "llm_relation_view_topk": 3,
            },
            "frame_selection_scope": "all_rgb_frames" if expand_views else "track_observations",
            "source": "Geometric candidates from scene object tracks",
            "MLLM_results_included": False,
        },
    )
    print("CVC_GEOMETRY_READY", scene, len(rows), count, flush=True)
    return count


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--scenes", default="")
    a.add_argument("--workers", type=int, default=16)
    args = a.parse_args()
    initialize()
    start = time.time()
    scenes = args.scenes.split(",") if args.scenes else SCENES
    with cf.ProcessPoolExecutor(args.workers) as pool:
        counts = list(pool.map(one, scenes))
    report = {"scenes": len(scenes), "candidates": sum(counts), "seconds": time.time() - start}
    atomic(ROOT / "logs/cvc_geometry_summary.json", report)
    print("CVC_GEOMETRY_COMPLETE", report, flush=True)


if __name__ == "__main__":
    main()
