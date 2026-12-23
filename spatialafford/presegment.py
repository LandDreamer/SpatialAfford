"""Fresh framewise open-vocabulary object masks using SAM3 text prompts."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from spatialafford.index import segmentation_prompts
from spatialafford.io import atomic_json
from spatialafford.randomness import DEFAULT_SEED, seed_everything


def atomic_npz(path, **values):
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # ZIP writers seek, which some shared filesystems do not support.
    fd, name = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    staging = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        import shutil

        np.savez_compressed(name, **values)
        shutil.copyfile(name, staging)
        os.replace(staging, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
        if staging.exists():
            staging.unlink()


def run(cfg, shard):
    seed_everything(cfg.get("seed", DEFAULT_SEED), include_torch=True)
    if cfg["presegment"].get("backend", "sam3") == "sam31":
        from spatialafford.segmentation.sam31 import run as run_sam31

        return run_sam31(cfg, shard)
    import numpy as np
    import torch
    from PIL import Image
    from pycocotools import mask as mask_utils

    checkpoint = Path(cfg["checkpoints"]["sam3"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM3 checkpoint required: {checkpoint}")
    predictor = None
    settings = cfg["presegment"]
    trust_same_run_cache = os.environ.get("SPATIALAFFORD_TRUST_CACHED_PRESEGMENT") == "1"
    frame_shard_index = int(os.environ.get("SPATIALAFFORD_FRAME_SHARD_INDEX", "0"))
    frame_shard_count = int(os.environ.get("SPATIALAFFORD_FRAME_SHARD_COUNT", "1"))
    if not 0 <= frame_shard_index < frame_shard_count:
        raise ValueError("Invalid presegmentation frame shard")
    skip_summary = os.environ.get("SPATIALAFFORD_SKIP_PRESEGMENT_SUMMARY") == "1"
    report = []
    scenes = cfg["scenes"][shard :: len(cfg["gpus"])]
    for scene in scenes:
        prompts = segmentation_prompts(cfg, scene)
        if cfg.get("max_prompts", 0):
            prompts = prompts[: cfg["max_prompts"]]
        if not prompts:
            raise ValueError(f"No object prompts for {scene}")
        metadata = json.loads(
            (Path(cfg["run_dir"]) / "scene_index" / (scene + ".json")).read_text()
        )
        completed = 0
        cache_hits = 0
        mask_count = 0
        signature = hashlib.sha256(
            json.dumps(
                {
                    "checkpoint": str(checkpoint.resolve()),
                    "checkpoint_bytes": checkpoint.stat().st_size,
                    "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
                    "settings": settings,
                    "seed": cfg.get("seed", DEFAULT_SEED),
                    "prompts": prompts,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        selected_frame_index = 0
        for video, frames in sorted(metadata["videos_info"].items()):
            for timestamp, info in sorted(frames.items(), key=lambda pair: float(pair[0]))[
                :: cfg["frame_stride"]
            ]:
                current_frame_index = selected_frame_index
                selected_frame_index += 1
                if current_frame_index % frame_shard_count != frame_shard_index:
                    continue
                if cfg.get("max_frames_per_scene", 0) and completed >= cfg["max_frames_per_scene"]:
                    break
                output = (
                    Path(cfg["run_dir"])
                    / "object_masks"
                    / scene
                    / "frames"
                    / f"{video}_{timestamp}.npz"
                )
                if trust_same_run_cache and output.exists():
                    with np.load(output, allow_pickle=True) as data:
                        if str(data["input_signature"]) != signature:
                            raise RuntimeError(
                                f"Cached mask inputs changed: {output}; use a new run_dir"
                            )
                        mask_count += len(data["scores"])
                    cache_hits += 1
                    completed += 1
                    continue
                image = np.asarray(Image.open(info["image_path"]).convert("RGB"))
                h, w = image.shape[:2]
                rgb_sha = hashlib.sha256(image.tobytes()).hexdigest()
                if output.exists():
                    with np.load(output, allow_pickle=True) as data:
                        if (
                            str(data["input_signature"]) != signature
                            or str(data["image_rgb_sha256"]) != rgb_sha
                        ):
                            raise RuntimeError(
                                f"Cached mask inputs changed: {output}; use a new run_dir"
                            )
                        mask_count += len(data["scores"])
                    cache_hits += 1
                    completed += 1
                    continue
                if predictor is None:
                    if settings.get("api", "ultralytics") == "official":
                        from spatialafford.segmentation.sam3_official import Sam3ImageAdapter

                        predictor = Sam3ImageAdapter(cfg)
                    else:
                        from ultralytics.models.sam import SAM3SemanticPredictor

                        predictor = SAM3SemanticPredictor(
                            overrides={
                                "model": str(checkpoint),
                                "conf": settings["confidence"],
                                "task": "segment",
                                "mode": "predict",
                                "half": bool(
                                    settings.get("half", True) and torch.cuda.is_available()
                                ),
                                "save": False,
                            }
                        )
                if settings.get("api", "ultralytics") != "official":
                    from spatialafford.segmentation.sam3_ultralytics import _infer_one

                    result = _infer_one(
                        info["image_path"], predictor, prompts, float(settings.get("scale", 1.0))
                    )
                    labels = np.asarray(
                        [prompts[int(i)] for i in result["prompt_ids"]], dtype=object
                    )
                    atomic_npz(
                        output,
                        **result,
                        scene_id=scene,
                        video_id=video,
                        frame_id=timestamp,
                        image_path=info["image_path"],
                        desc_objects=np.asarray(prompts, dtype=object),
                        desc_affordances=np.asarray([], dtype=object),
                        prompt_names=labels,
                        prompt_groups=np.asarray(["object"] * len(labels), dtype=object),
                        image_rgb_sha256=rgb_sha,
                        input_signature=signature,
                    )
                    completed += 1
                    mask_count += len(result["scores"])
                    print(
                        "OBJECT_PRESEGMENT",
                        scene,
                        video,
                        timestamp,
                        "masks",
                        len(result["scores"]),
                        "completed",
                        completed,
                        flush=True,
                    )
                    continue
                predictor.set_image(image)
                rles = []
                scores = []
                names = []
                boxes = []
                prompt_ids = []
                # Separate concepts preserve exact label ownership across SAM3 versions.
                for prompt_id, prompt in enumerate(prompts):
                    results = predictor(text=[prompt])
                    for result in results or []:
                        if result.masks is None:
                            continue
                        masks = result.masks.data
                        if tuple(masks.shape[-2:]) != (h, w):
                            masks = torch.nn.functional.interpolate(
                                masks[:, None].float(), size=(h, w), mode="nearest"
                            )[:, 0]
                        confidences = result.boxes.conf.detach().float().cpu().numpy()
                        for mask, confidence in zip((masks > 0.5).cpu().numpy(), confidences):
                            if not mask.any():
                                continue
                            rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
                            rle["counts"] = rle["counts"].decode("utf-8")
                            ys, xs = np.nonzero(mask)
                            rles.append(rle)
                            scores.append(float(confidence))
                            names.append(prompt)
                            prompt_ids.append(prompt_id)
                            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
                atomic_npz(
                    output,
                    mask_rles=np.asarray(rles, dtype=object),
                    scores=np.asarray(scores, np.float32),
                    prompt_names=np.asarray(names, dtype=object),
                    prompt_ids=np.asarray(prompt_ids, np.int32),
                    prompt_groups=np.asarray(["object"] * len(names), dtype=object),
                    boxes=np.asarray(boxes, np.float32).reshape(-1, 4),
                    scene_id=scene,
                    video_id=video,
                    frame_id=timestamp,
                    image_path=info["image_path"],
                    orig_width=w,
                    orig_height=h,
                    image_rgb_sha256=rgb_sha,
                    input_signature=signature,
                )
                completed += 1
                mask_count += len(scores)
                print(
                    "OBJECT_PRESEGMENT",
                    scene,
                    video,
                    timestamp,
                    "masks",
                    len(scores),
                    "completed",
                    completed,
                    flush=True,
                )
        if not completed:
            raise ValueError(f"No frames processed for {scene}")
        row = {
            "scene": scene,
            "frames": completed,
            "masks": mask_count,
            "cache_hits_in_this_run": cache_hits,
            "object_prompts": prompts,
            "affordance_prompts": [],
            "backend": "SAM3 framewise semantic",
            "input_signature": signature,
            "frame_stride": cfg["frame_stride"],
        }
        if not skip_summary:
            atomic_json(Path(cfg["run_dir"]) / "object_masks" / scene / "summary.json", row)
        report.append(row)
    return report


if __name__ == "__main__":
    import argparse
    from spatialafford.config import load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", type=int, required=True)
    args = ap.parse_args()
    run(load_config(args.config), args.shard)
