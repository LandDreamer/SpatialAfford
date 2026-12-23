import os, sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
# Open3D initializes OpenMP before query workers fork. A one-thread team
# avoids inheriting an unfinished native thread barrier into each child.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from .common import CFG, SOURCE, module

# The preserved HRO script imports its sibling grounding modules and the
# selection scripts by their original top-level names.  The clean launch
# environment intentionally unsets PYTHONPATH, so expose only those two source
# directories while loading the adapter.
for _source_dir in (SOURCE / "grounding", SOURCE / "selection"):
    _source = str(_source_dir)
    if _source not in sys.path:
        sys.path.insert(0, _source)

m = module(SOURCE / "grounding/hro.py", "hro")
if CFG.get("select_all_rgb_frames", False):
    from spatialafford.view_candidates import install_full_view_tracks

    install_full_view_tracks(m.base)
from .visibility_cache import install

install(m.td)
from .hro_visibility import install as install_hro_visibility

install_hro_visibility(m)


def seed_records(row):
    frames = [
        dict(x)
        for x in row.get("rows", [])
        if isinstance(x, dict) and not x.get("is_appended_frame") and int(x.get("rank", 0)) <= 20
    ]
    seeds = m.td._build_track_seed_rows({"picked": frames})
    indices = {
        str(frame.get("merged_id")): int(frame["track_idx"])
        for frame in frames
        if frame.get("merged_id") and frame.get("track_idx") is not None
    }
    for seed in seeds:
        if str(seed.get("merged_id")) in indices:
            seed["track_idx"] = indices[str(seed["merged_id"])]
    return seeds


m._seed_rows_from_row = seed_records
from .image_reference import reference

m._copy_if_needed = reference
original_write = m._write_json


def stamped_write(path, obj):
    if (
        isinstance(obj, dict)
        and obj.get("error")
        and "desc_id" not in obj
        and obj.get("rows") == []
    ):
        raise RuntimeError("HRO scene input failure: " + str(obj["error"]))
    if isinstance(obj, dict) and "append_aggregate_mode" in obj:
        obj = {**obj, "hro_input_interface": "initial_frame_records_v2"}
        if obj["append_aggregate_mode"] == "group":
            obj["hro_group_seed_tracks"] = int(obj.get("num_seed_tracks", 0))
    return original_write(path, obj)


m._write_json = stamped_write
if __name__ == "__main__":
    if "--skip_if_processed" not in sys.argv:
        sys.argv.append("--skip_if_processed")
    m.main()
