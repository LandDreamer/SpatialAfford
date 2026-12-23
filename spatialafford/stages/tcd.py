"""Strict TCD without legacy score or random fallback, then entity relaxation."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse, copy, concurrent.futures as cf, json, re, sys
from .common import (
    CFG,
    MODELS,
    RAW,
    REL,
    ROOT,
    SCENEJSON,
    SCENES,
    TRACK,
    atomic,
    module,
    runtime,
)
from .tcd_selection import select_scene, SELECT_SOURCE
from . import tcd_selection


def strict(scene):
    td = module(SELECT_SOURCE, "strict_tcd")
    if CFG.get("select_all_rgb_frames", False):
        from spatialafford.view_candidates import install_full_view_tracks

        install_full_view_tracks(td.base)
    from .visibility_cache import install

    install(td)
    from .image_reference import reference

    td._copy_if_needed = reference
    td._fill_desc_rows_from_fallback = lambda **kw: (kw["saved_rows"], 0)
    td._maybe_fill_desc_rows_random_from_original = lambda **kw: (kw["saved_rows"], 0)
    sys.argv = [
        "tcd",
        "--src_pick_dir",
        str(runtime(MODEL) / "cvc/relation_verified"),
        "--track_data_source_dir",
        str(TRACK),
        "--desc_obj_rel_dir",
        str(REL),
        "--scene_json_root",
        str(SCENEJSON),
        "--data_root",
        str(RAW),
        "--out_dir",
        str(runtime(MODEL) / "strict_tcd"),
        "--num_select",
        "20",
        "--max_visible_overlap",
        "0.6",
        "--scene_ids",
        scene,
    ]
    td.main()


def prepare():
    rt = runtime(MODEL)
    tcd_selection.RUNBASE = rt
    plan = {}
    for scene in SCENES:
        rows = json.loads((rt / "strict_tcd" / scene / "summary.json").read_text())["rows"]
        byid = {r["desc_id"]: r for r in rows}
        for rel in json.loads((REL / (scene + ".json")).read_text()):
            did = rel["desc_id"]
            row = byid[did]
            row["_desc_rel"] = rel
            fixed = [copy.deepcopy(f) for f in row.get("rows", [])]
            dirname = (
                did + "_" + re.sub(r"[^0-9A-Za-z_.-]+", "_", rel["description"]).strip("_")[:80]
            )
            plan[(scene, did)] = {
                "row": row,
                "initial": fixed,
                "fixed": fixed,
                "deficit": 20 - len(fixed),
                "dirname": dirname,
            }
    requests = {
        s: [did for (scene, did), info in plan.items() if scene == s and info["deficit"] > 0]
        for s in SCENES
    }
    with cf.ThreadPoolExecutor(CFG["cpu_workers"]) as executor:
        futures = [
            executor.submit(select_scene, s, dids, plan) for s, dids in requests.items() if dids
        ]
        for future in futures:
            future.result()
    td = module(SELECT_SOURCE, "tcd_saved_rows")
    queries = []
    stats = []
    for scene in SCENES:
        selection_path = rt / "selection" / (scene + ".json")
        # Geometry fill is computed independently for each model's strict inputs.
        data = (
            json.loads(selection_path.read_text())
            if selection_path.exists()
            else {"selected": {}, "stats": []}
        )
        stats += data["stats"]
        rows = []
        for (sc, did), info in sorted(plan.items()):
            if sc != scene:
                continue
            selected = data["selected"].get(did, info["fixed"])
            dest = rt / "picks" / MODEL / scene / info["dirname"]
            dest.mkdir(parents=True, exist_ok=True)
            frames = []
            for rank, rec in enumerate(selected, 1):
                rec = dict(rec)
                video = str(rec["video_id"])
                timestamp = str(rec["frame_id"])
                image = dest / f"rank_{rank:02d}_vid_{video}_t_{timestamp}.jpg"
                source = RAW / scene / video / "hires_wide" / f"{video}_{timestamp}.jpg"
                if not image.exists():
                    from .image_reference import reference

                    reference(source, image)
                if rank > len(info["fixed"]):
                    frame = td._make_fill_saved_row(rec, rank, str(image), rec["selection_phase"])
                    frame.update(
                        track_idx=int(rec.get("track_idx", -1)),
                        merged_id=rec.get("merged_id", ""),
                        relation_check_relaxed=True,
                    )
                else:
                    frame = rec
                frame.update(
                    rank=rank,
                    saved_image=str(image),
                    source_image_path=str(source),
                    is_appended_frame=False,
                )
                frames.append(frame)
            row = {
                "visit_id": scene,
                "desc_id": did,
                "text": info["row"].get("text") or info["row"]["_desc_rel"]["description"],
                "rows": frames,
                "picked": frames,
                "saved": [f["saved_image"] for f in frames],
                "_desc_rel": info["row"]["_desc_rel"],
                "hro_input_interface": "initial_frame_records_v2",
            }
            atomic(dest / "summary.json", row)
            rows.append(row)
            queries.append(
                {"scene": scene, "desc_id": did, "text": row["text"], "initial_frames": len(frames)}
            )
        atomic(rt / "picks" / MODEL / scene / "summary.json", {"visit_id": scene, "rows": rows})
    cache = rt / "model_cache" / MODEL
    cache.mkdir(parents=True, exist_ok=True)
    for name, target in [
        ("fixed_inputs", rt / "picks" / MODEL),
        ("models", MODELS),
        ("generated", rt / "generated"),
        ("outputs", rt / "outputs"),
        ("pix2pt", ROOT / "pix2pt"),
    ]:
        target.mkdir(parents=True, exist_ok=True)
        if not (cache / name).exists():
            (cache / name).symlink_to(target, target_is_directory=True)
    (cache / "independent_inputs").mkdir(exist_ok=True)
    if not (cache / "independent_inputs/data").exists():
        (cache / "independent_inputs/data").symlink_to(RAW, target_is_directory=True)
    out = rt / "outputs" / MODEL
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "grounding").exists():
        (out / "grounding").symlink_to(rt / "picks" / MODEL, target_is_directory=True)
    atomic(
        rt / "manifest.json",
        {
            "queries": queries,
            "query_count": len(queries),
            "initial_frames": sum(q["initial_frames"] for q in queries),
        },
    )
    atomic(
        rt / "variant_manifest.json",
        {
            "experiment_family": "public_no_score",
            "model": MODEL,
            "allow_fewer_initial_views": True,
            "frame_selection_scope": (
                "all_rgb_frames"
                if CFG.get("select_all_rgb_frames", False)
                else "track_observations"
            ),
            "obj_aff_score_used": False,
            "random_fill_used": False,
            "selection_stats": stats,
            "historical_predictions_reused": False,
            "cross_model_CVC_or_predictions_reused": False,
        },
    )
    print("TCD_READY", MODEL, len(queries), sum(q["initial_frames"] for q in queries), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scene")
    args = ap.parse_args()
    MODEL = args.model
    if args.scene:
        strict(args.scene)
    else:
        prepare()
