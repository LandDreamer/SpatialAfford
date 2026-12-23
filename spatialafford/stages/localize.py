"""Use the historical SAM2, lifting, aggregation and RPR with new VLM outputs."""

from spatialafford.io import PROJECTION_DIR, prediction_stages
from spatialafford.randomness import seed_everything

import argparse
import os
import hashlib
import functools
import json
import re
import sys
import weakref
from pathlib import Path

import numpy as np
from PIL import Image

from .common import CFG, ROOT, SOURCE, SAM, module, runtime

CACHE = (
    runtime(os.environ["SPATIALAFFORD_MODEL"]) / "model_cache" / os.environ["SPATIALAFFORD_MODEL"]
)
FIXED_INPUTS = Path(os.environ.get("SPATIALAFFORD_FIXED_INPUTS_OVERRIDE", str(CACHE / "fixed_inputs")))
sys.path[:0] = [str(SOURCE / "grounding"), str(SOURCE / "refinement")]


def cache_projection_helpers(m, model):
    # Repeated views share exact calibration and canonical point indices.
    parser = m.DataParser
    for name in ["get_camera_intrinsics", "get_camera_trajectory"]:
        setattr(parser, name, functools.lru_cache(maxsize=128)(getattr(parser, name)))
    helper = m.hal if model == "qwen" else m.base
    name = "build_pix2pt_zbuffer" if model == "qwen" else "_build_pix2pt_zbuffer"
    original = getattr(helper, name)
    fingerprints = {}

    def cached(points, pose, k, width, height, max_points, seed):
        # Sampling would make the seed part of the contract; this run uses all points.
        if max_points:
            return original(points, pose, k, width, height, max_points, seed)
        identity = id(points)
        if identity not in fingerprints or fingerprints[identity][0]() is not points:
            fingerprints[identity] = (
                weakref.ref(points),
                hashlib.sha256(np.asarray(points).tobytes()).digest(),
            )
        key = hashlib.sha256(
            fingerprints[identity][1]
            + np.asarray(pose, dtype=np.float32).tobytes()
            + np.asarray(k, dtype=np.float32).tobytes()
            + f"{width},{height}".encode()
        ).hexdigest()
        pix2pt_root = Path(os.environ.get("SPATIALAFFORD_PIX2PT_CACHE_DIR", str(CACHE / "pix2pt")))
        path = pix2pt_root / key[:2] / (key + ".npy")
        if path.is_file():
            return np.load(path, mmap_mode="r")
        result = original(points, pose, k, width, height, max_points, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, result)
        tmp.replace(path)
        return result

    setattr(helper, name, cached)


def molmo2_normalize(text):
    # Molmo2 uses 0..1000 coordinates in coords="..."; the historical Molmo
    # SAM point adapter expects x/y attributes in 0..100. Preserve raw text too.
    points = []
    for coord in re.findall(r'coords="([^"]+)"', text):
        for group in re.split(r"[;\t:]", coord):
            nums = re.findall(r"\d+(?:\.\d+)?", group)
            if len(nums) >= 3:
                # Single image output: optional image index, then (point_id,x,y).
                offset = len(nums) % 3
                for i in range(offset, len(nums) - 2, 3):
                    x, y = float(nums[i + 1]), float(nums[i + 2])
                    if 0 <= x <= 1000 and 0 <= y <= 1000:
                        points.append((x / 10, y / 10))
    if not points:
        # Some checkpoints also emit the original x/y attribute syntax.
        if re.search(r'x\d*="', text):
            return text
    return (
        "<points "
        + " ".join(f'x{i+1}="{x}" y{i+1}="{y}"' for i, (x, y) in enumerate(points))
        + "/>"
    )


def hro_sam_scene_assignment(shards):
    """Keep scenes exclusive, balancing the actual selected HRO frame counts."""
    weighted = []
    for scene in sorted(scene for group in shards for scene in group):
        data = json.loads((FIXED_INPUTS / scene / "summary.json").read_text())
        frames = sum(
            sum(bool(fr.get("is_appended_frame")) for fr in row["rows"]) for row in data["rows"]
        )
        weighted.append((frames + 16, scene))
    groups = [[] for _ in shards]
    loads = [0 for _ in shards]
    for weight, scene in sorted(weighted, key=lambda x: (-x[0], x[1])):
        gpu = min(range(len(shards)), key=lambda i: (loads[i], i))
        groups[gpu].append(scene)
        loads[gpu] += weight
    if sorted(x for group in groups for x in group) != sorted(x for group in shards for x in group):
        raise RuntimeError("HRO SAM scene ownership changed")
    return groups, loads


def main():
    seed_everything(include_torch=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "molmo", "molmo2"], required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--stage", choices=["sam", "aggregate", "rpr"], required=True)
    ap.add_argument("--aggregation", choices=("tcd", "hro"), default="hro")
    ap.add_argument("--desc_id", default="")
    ap.add_argument("--rk_list", default="")
    a = ap.parse_args()
    frame_limit = 20 + CFG.get("hro_max_new_images", 30)
    all_shards = json.loads((ROOT / "shards.json").read_text())["shards"]
    scenes = all_shards[a.shard]
    all_scenes = [scene for group in all_shards for scene in group]
    query_parallel = a.stage in ("sam", "rpr") and len(all_scenes) == 1 and len(all_shards) > 1
    if query_parallel:
        scenes = all_scenes
    if not scenes:
        return
    if (
        a.model == "qwen"
        and a.stage == "sam"
        and not query_parallel
        and (ROOT / "logs" / a.model / "hro_dbscan_complete.json").is_file()
    ):
        assignments, loads = hro_sam_scene_assignment(all_shards)
        scenes = assignments[a.shard]
        print(
            "HRO_SAM_BALANCED_SCENES", a.shard, json.dumps(scenes), "all_loads", loads, flush=True
        )
    out = CACHE / "outputs" / a.model
    out.mkdir(parents=True, exist_ok=True)
    tcd, hro, rpr = prediction_stages(out)
    pick_dir = FIXED_INPUTS
    if query_parallel and a.stage == "sam":
        import shutil

        scene = scenes[0]
        data = json.loads((pick_dir / scene / "summary.json").read_text())
        rows = sorted(data["rows"], key=lambda row: row["desc_id"])[a.shard :: len(all_shards)]
        if not rows:
            return
        subset = CACHE / "query_sam_inputs" / str(a.shard)
        (subset / scene).mkdir(parents=True, exist_ok=True)
        for row in rows:
            for directory in (pick_dir / scene).glob(row["desc_id"] + "_*"):
                link = subset / scene / directory.name
                if not link.exists():
                    link.symlink_to(directory.resolve(), target_is_directory=True)
        target = subset / scene / "summary.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"visit_id": scene, "rows": rows}))
        temporary.replace(target)
        print("SAM_QUERY_SHARD", a.shard, scene, len(rows), flush=True)
        pick_dir = subset
    if a.stage == "sam":
        lookup = {}
        by_view = {}
        generated = (CACHE / "generated" / a.model).resolve()
        for scene in scenes:
            for p in generated.glob(scene + "_*.json"):
                rec = json.loads(p.read_text())
                if "image_rgb_sha256" not in rec:
                    rec["image_rgb_sha256"] = hashlib.sha256(
                        np.asarray(Image.open(rec["saved_image"]).convert("RGB")).tobytes()
                    ).hexdigest()
                lookup[(rec["text"], rec["image_rgb_sha256"])] = rec
                by_view[(rec["scene"], rec["desc_id"], int(rec["rank"]))] = rec

        def find(text, image):
            key = (text, hashlib.sha256(np.asarray(image).tobytes()).hexdigest())
            if key not in lookup:
                raise RuntimeError("Missing fresh model result for " + text)
            return lookup[key]

        if a.model == "qwen":
            m = module(SOURCE / "grounding/qwen_sam.py")

            def fresh(vlm, image, target, pred_num, tries, disable_thinking):
                r = find(target.removeprefix("interactable part to "), image)
                boxes = list(r["boxes"])
                # Thinking may quote JSON before the actual answer. Parsing the
                # completed answer avoids spanning unrelated JSON fragments.
                if "</think>" in r["response"]:
                    answer = r["response"].rsplit("</think>", 1)[1]
                    parsed = m._extract_valid_boxes_from_obj(
                        m._parse_json_loose(answer), image.shape[1], image.shape[0], target, 0
                    )
                    if parsed is not None:
                        if not r["parse_valid"] or parsed != boxes:
                            recovery = out / "parser_recovery" / (r["key"] + ".json")
                            recovery.parent.mkdir(parents=True, exist_ok=True)
                            recovery.write_text(
                                json.dumps(
                                    {
                                        "key": r["key"],
                                        "original_parse_valid": r["parse_valid"],
                                        "original_boxes": boxes,
                                        "final_answer_boxes": parsed,
                                    }
                                )
                            )
                        boxes = parsed
                boxes = sorted(boxes, key=lambda x: x.get("confidence", 0), reverse=True)
                return boxes, [r["response"]], r["prompt"]

            m._qwen_find_boxes = fresh
        else:
            m = module(SOURCE / "grounding/molmo_sam.py")

            class Replay:
                def __init__(self, *args, **kwargs):
                    pass

                def get_result(self, text="", images=None):
                    r = find(
                        text.removeprefix("Points to all the interactable part in order to "),
                        images,
                    )
                    return molmo2_normalize(r["response"]) if a.model == "molmo2" else r["response"]

            m.MolmoVLM = Replay
            old_atomic = m.base._atomic_json

            def with_provenance(path, obj):
                if Path(path).name == "projected_candidates.json" and isinstance(obj, dict):
                    key = (
                        str(obj.get("visit_id")),
                        str(obj.get("desc_id")),
                        int(obj.get("rank", -1)),
                    )
                    rec = by_view.get(key)
                    if rec:
                        obj = {
                            **obj,
                            "image_path": rec["saved_image"],
                            "input_rgb_sha256": rec["image_rgb_sha256"],
                        }
                return old_atomic(path, obj)

            m.base._atomic_json = with_provenance
        cache_projection_helpers(m, a.model)
        sys.argv = [
            "sam",
            "--pick_dir",
            str(pick_dir),
            "--data_root",
            str(CACHE / "independent_inputs/data"),
            "--out_dir",
            str(out / "grounding"),
            "--proj_dirname",
            PROJECTION_DIR,
            "--visit_ids",
            ",".join(scenes),
            "--topk",
            str(frame_limit),
            "--num_frames",
            str(frame_limit),
            "--sam_ckpt",
            str(SAM),
            "--no_llm_func_obj",
        ]
        if a.desc_id:
            sys.argv += ["--desc_id", a.desc_id]
        if a.rk_list:
            sys.argv += ["--rk_list", a.rk_list]
        if a.model == "qwen":
            sys.argv += ["--qwen_tries", "2"]
    elif a.stage == "aggregate":
        m = module(SOURCE / "grounding/aggregate.py")
        sys.argv = [
            "aggregate",
            "--best_dir",
            str(out / "grounding"),
            "--save_dir",
            str(out / (tcd if a.aggregation == "tcd" else hro)),
            "--data_root",
            str(CACHE / "independent_inputs/data"),
            "--proj_dirname",
            PROJECTION_DIR,
            "--visit_ids",
            ",".join(scenes),
            "--use_frames",
            str(frame_limit),
            "--threshold",
            "0.6",
            "--post_dbscan",
            "--dbscan_eps",
            "0.02",
            "--dbscan_min_points",
            "10",
        ]
    else:
        m = module(SOURCE / "refinement/rpr.py")
        seed_dir = out / hro
        if query_parallel:
            queries = sorted(seed_dir.glob(scenes[0] + "_*.txt"))[a.shard :: len(all_shards)]
            if not queries:
                return
            subset = CACHE / "query_rpr_inputs" / str(a.shard)
            subset.mkdir(parents=True, exist_ok=True)
            mask_link = subset / "predicted_masks"
            if not mask_link.exists():
                mask_link.symlink_to(
                    (seed_dir / "predicted_masks").resolve(), target_is_directory=True
                )
            for query in queries:
                link = subset / query.name
                if not link.exists():
                    link.symlink_to(query.resolve())
            print("RPR_QUERY_SHARD", a.shard, scenes[0], len(queries), flush=True)
            seed_dir = subset
        reuse_sources = ROOT / "rpr_reuse_sources.json"
        if reuse_sources.is_file():
            from .rpr_reuse import reuse_identical_seeds
            from spatialafford.io import atomic_json

            report = reuse_identical_seeds(
                CFG, seed_dir, out / rpr, scenes, json.loads(reuse_sources.read_text())["sources"],
                model=a.model,
            )
            atomic_json(ROOT / "logs" / a.model / f"rpr_reuse_shard{a.shard}.json", report)
            print("RPR_IDENTICAL_SEED_REUSED", a.shard, len(report["reused"]), flush=True)
        sys.argv = [
            "rpr",
            "--seed_result_dir",
            str(seed_dir),
            "--save_dir",
            str(out / rpr),
            "--data_root",
            str(CACHE / "independent_inputs/data"),
            "--visit_ids",
            ",".join(scenes),
            "--num_azimuths",
            "3",
            "--elevations_deg",
            "0,20,-20",
            "--view_radius_scale",
            "6.0",
            "--prompt_mode",
            "bbox",
            "--threshold",
            "0.7",
            "--agg_method",
            "voting",
            "--bbox_shrink_frac",
            "0.1",
            "--union_render_agg_with_seed",
            "--no_overwrite",
            "--sam_ckpt",
            str(SAM),
        ]
    m.main()


if __name__ == "__main__":
    main()
