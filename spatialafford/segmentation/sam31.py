"""Optional official SAM3.1 video backend, with object prompts only."""

import hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np
from spatialafford.index import segmentation_prompts
from spatialafford.presegment import atomic_npz as _atomic_npz
from spatialafford.io import atomic_json
from spatialafford.randomness import DEFAULT_SEED, seed_everything


def configure_confidence_thresholds(predictor, settings):
    """Expose all three SAM3.1 gates; an output threshold is not a detector gate."""
    values = {
        "output_confidence": float(settings["confidence"]),
        "detection_confidence": float(settings.get("detection_confidence", 0.4)),
        "new_detection_confidence": float(settings.get("new_detection_confidence", 0.65)),
    }
    if any(not 0.0 <= value <= 1.0 for value in values.values()):
        raise ValueError("SAM3.1 confidence thresholds must lie in [0,1]")
    predictor.default_output_prob_thresh = values["output_confidence"]
    predictor.model.score_threshold_detection = values["detection_confidence"]
    predictor.model.new_det_thresh = values["new_detection_confidence"]
    return values


def run(cfg, shard):
    seed_everything(cfg.get("seed", DEFAULT_SEED), include_torch=True)
    from PIL import Image

    if cfg.get("sam3_code"):
        sys.path.insert(0, str(Path(cfg["sam3_code"]).resolve()))
    from sam3.model_builder import build_sam3_predictor

    _cache_video_decoding()
    checkpoint = Path(cfg["checkpoints"]["sam3"])
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    predictor = None
    root = Path(cfg["run_dir"])
    reports = []
    for scene in _claim_scenes(cfg):
        prompts = segmentation_prompts(cfg, scene)
        if cfg.get("max_prompts", 0):
            prompts = prompts[: cfg["max_prompts"]]
        if not prompts:
            raise ValueError("No object prompts")
        data = json.loads((root / "scene_index" / (scene + ".json")).read_text())
        total = 0
        masks = 0
        hits = 0
        signature = hashlib.sha256(
            json.dumps(
                {
                    "prompts": prompts,
                    "backend": "sam31",
                    "seed": cfg.get("seed", DEFAULT_SEED),
                    "checkpoint": str(checkpoint.resolve()),
                    "checkpoint_bytes": checkpoint.stat().st_size,
                    "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
                    "max_num_objects": 128,
                    "multiplex_count": 16,
                    "preserve_prompt_frame": True,
                    "output_probability_threshold": cfg["presegment"]["confidence"],
                    "detection_confidence": cfg["presegment"].get("detection_confidence", 0.4),
                    "new_detection_confidence": cfg["presegment"].get(
                        "new_detection_confidence", 0.65
                    ),
                    "use_rope_real": False,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        for video, frames in sorted(data["videos_info"].items()):
            mapping = [
                (str(timestamp), info["image_path"])
                for timestamp, info in sorted(frames.items(), key=lambda pair: float(pair[0]))[
                    :: cfg["frame_stride"]
                ]
            ]
            limit = cfg.get("max_frames_per_scene", 0)
            if limit:
                mapping = mapping[: max(0, limit - total)]
            if not mapping:
                continue
            hashes = {
                t: hashlib.sha256(np.asarray(Image.open(p).convert("RGB")).tobytes()).hexdigest()
                for t, p in mapping
            }
            paths = [
                root / "object_masks" / scene / "frames" / f"{video}_{t}.npz" for t, _ in mapping
            ]
            complete = True
            for p, (t, _) in zip(paths, mapping):
                if not p.exists():
                    complete = False
                    continue
                with np.load(p, allow_pickle=True) as cached:
                    if (
                        "input_signature" not in cached.files
                        or "image_rgb_sha256" not in cached.files
                    ):
                        complete = False
                        continue
                    if (
                        str(cached["input_signature"]) != signature
                        or str(cached["image_rgb_sha256"]) != hashes[t]
                    ):
                        raise RuntimeError("Changed cached SAM3.1 inputs; select a new run_dir")
            if complete:
                total += len(mapping)
                hits += len(mapping)
                continue
            if predictor is None:
                local_checkpoint = _local_checkpoint(checkpoint)
                predictor = build_sam3_predictor(
                    checkpoint_path=str(local_checkpoint),
                    version="sam3.1",
                    compile=False,
                    max_num_objects=128,
                    multiplex_count=16,
                    use_fa3=False,
                    use_rope_real=False,
                    default_output_prob_thresh=cfg["presegment"]["confidence"],
                    async_loading_frames=False,
                )
                configure_confidence_thresholds(predictor, cfg["presegment"])
                _verify_checkpoint(predictor, local_checkpoint, root)
                _ensure_tracker_conditioning(predictor)
                offload_tracker_state(predictor)
                predictor.model.batched_grounding_batch_size = 4
                predictor.model.postprocess_batch_size = 4
            video_dir, index = _prepare_video_dir(
                root / "sampled_video_cache", scene, video, mapping
            )
            results = [
                {
                    "masks": [],
                    "scores": [],
                    "prompt_ids": [],
                    "prompt_names": [],
                    "prompt_groups": [],
                }
                for _ in mapping
            ]
            for i, prompt in enumerate(prompts):
                import time

                started = time.time()
                outputs = _run_prompt(predictor, video_dir, prompt)
                print(
                    "SAM31_PROMPT_COMPLETE",
                    scene,
                    video,
                    i + 1,
                    len(prompts),
                    prompt,
                    "frames",
                    len(mapping),
                    "seconds",
                    round(time.time() - started, 2),
                    flush=True,
                )
                _append_prompt_outputs(results, i, prompt, "object", outputs)
            _save_video_results(
                root / "object_masks" / scene,
                scene,
                video,
                index,
                results,
                prompts,
                [],
                hashes,
                signature,
            )
            masks += sum(len(result["scores"]) for result in results)
            total += len(mapping)
            print(
                "OBJECT_PRESEGMENT_SAM31",
                scene,
                video,
                "frames",
                len(mapping),
                "masks",
                masks,
                flush=True,
            )
        row = {
            "scene": scene,
            "frames": total,
            "masks": masks,
            "cache_hits_in_this_run": hits,
            "object_prompts": prompts,
            "affordance_prompts": [],
            "backend": "official SAM3.1 video",
            "input_signature": signature,
            "frame_stride": cfg["frame_stride"],
        }
        atomic_json(root / "object_masks" / scene / "summary.json", row)
        reports.append(row)
    return reports


def _prepare_video_dir(cache_root: Path, scene_id: str, video_id: str, frames):
    video_dir = cache_root / scene_id / video_id
    video_dir.mkdir(parents=True, exist_ok=True)
    mapping = []
    for index, (frame_id, image_path) in enumerate(frames):
        suffix = Path(image_path).suffix.lower() or ".jpg"
        link = video_dir / f"{index:06d}{suffix}"
        if not link.exists():
            try:
                link.symlink_to(Path(image_path))
            except OSError:
                shutil.copy2(image_path, link)
        mapping.append({"index": index, "frame_id": frame_id, "image_path": image_path})
    return video_dir, mapping


def _encode_masks(masks: np.ndarray) -> np.ndarray:
    from pycocotools import mask as mask_utils

    out = []
    for mask in np.asarray(masks, dtype=np.uint8):
        rle = mask_utils.encode(np.asfortranarray(mask))
        if isinstance(rle.get("counts"), bytes):
            rle["counts"] = rle["counts"].decode("utf-8")
        out.append(rle)
    return np.asarray(out, dtype=object)


def _boxes_from_masks(masks: np.ndarray) -> np.ndarray:
    boxes = []
    for mask in np.asarray(masks, dtype=bool):
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            boxes.append([0.0, 0.0, 0.0, 0.0])
        else:
            boxes.append(
                [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            )
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def _run_prompt_once(predictor, video_dir: Path, prompt: str):
    response = predictor.handle_request(
        {"type": "start_session", "resource_path": str(video_dir), "offload_video_to_cpu": True}
    )
    session_id = response["session_id"]
    outputs = {}
    try:
        response = predictor.handle_request(
            {"type": "add_prompt", "session_id": session_id, "frame_index": 0, "text": str(prompt)}
        )
        outputs[0] = response["outputs"]
        for response in predictor.handle_stream_request(
            {
                "type": "propagate_in_video",
                "session_id": session_id,
                "evict_cached_frame_outputs": True,
            }
        ):
            frame_index = int(response["frame_index"])
            if frame_index != 0:
                outputs[frame_index] = response["outputs"]
    finally:
        predictor.handle_request({"type": "close_session", "session_id": session_id})
    return outputs


def _append_prompt_outputs(
    frame_results: list[dict], prompt_id: int, prompt: str, group: str, outputs
):
    for frame_index, output in outputs.items():
        if frame_index < 0 or frame_index >= len(frame_results):
            continue
        masks = np.asarray(output.get("out_binary_masks", []), dtype=bool)
        scores = np.asarray(output.get("out_probs", []), dtype=np.float32).reshape(-1)
        count = min(len(masks), len(scores))
        for index in range(count):
            if masks[index].any():
                frame_results[frame_index]["masks"].append(masks[index])
                frame_results[frame_index]["scores"].append(float(scores[index]))
                frame_results[frame_index]["prompt_ids"].append(int(prompt_id))
                frame_results[frame_index]["prompt_names"].append(str(prompt))
                frame_results[frame_index]["prompt_groups"].append(str(group))


def _save_video_results(
    scene_out: Path,
    scene_id: str,
    video_id: str,
    mapping,
    results,
    objects,
    affordances,
    hashes=None,
    signature=None,
):
    from PIL import Image

    frame_out = scene_out / "frames"

    def save_frame(pair):
        item, result = pair
        image_path = item["image_path"]
        with Image.open(image_path) as image:
            width, height = image.size
        masks = (
            np.stack(result["masks"], axis=0).astype(np.uint8)
            if result["masks"]
            else np.zeros((0, height, width), dtype=np.uint8)
        )
        out_path = frame_out / f"{video_id}_{item['frame_id']}.npz"
        provenance = (
            {"image_rgb_sha256": hashes[item["frame_id"]], "input_signature": signature}
            if hashes is not None
            else {}
        )
        _atomic_npz(
            out_path,
            **provenance,
            scene_id=str(scene_id),
            video_id=str(video_id),
            frame_id=str(item["frame_id"]),
            image_path=str(image_path),
            frame_name=Path(image_path).name,
            orig_width=width,
            orig_height=height,
            proc_width=width,
            proc_height=height,
            mask_width=width,
            mask_height=height,
            desc_objects=np.asarray(objects, dtype=object),
            desc_affordances=np.asarray(affordances, dtype=object),
            prompt_ids=np.asarray(result["prompt_ids"], dtype=np.int32),
            prompt_names=np.asarray(result["prompt_names"], dtype=object),
            prompt_groups=np.asarray(result["prompt_groups"], dtype=object),
            boxes=_boxes_from_masks(masks),
            scores=np.asarray(result["scores"], dtype=np.float32),
            mask_rles=_encode_masks(masks),
        )

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(save_frame, zip(mapping, results)))


def _claim_scenes(cfg):
    import fcntl
    import hashlib

    # All GPU workers consume the same scene queue, maintaining exclusive ownership.
    root = Path(cfg["run_dir"])
    lock_root = (
        Path("/tmp/spatialafford_scene_locks") / hashlib.sha256(str(root).encode()).hexdigest()[:16]
    )
    lock_root.mkdir(parents=True, exist_ok=True)

    def cost(scene):
        meta = json.loads((root / "scene_index" / (scene + ".json")).read_text())
        frames = sum(
            (len(v) + cfg["frame_stride"] - 1) // cfg["frame_stride"]
            for v in meta["videos_info"].values()
        )
        return frames * len(segmentation_prompts(cfg, scene))

    for scene in sorted(cfg["scenes"], key=cost, reverse=True):
        if (root / "parallel_presegment" / scene / "active.json").is_file():
            continue
        if (root / "object_masks" / scene / "summary.json").is_file():
            continue
        with (lock_root / (scene + ".lock")).open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                if not (root / "object_masks" / scene / "summary.json").is_file():
                    yield scene
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def _cache_video_decoding():
    import sam3.model.sam3_multiplex_tracking as tracking

    original = tracking.load_resource_as_video_frames
    if getattr(original, "_spatialafford_cached", False):
        return
    cache = {}

    def load(*args, **kwargs):
        key = (
            str(kwargs.get("resource_path")),
            repr(args),
            repr(sorted((k, v) for k, v in kwargs.items() if k != "resource_path")),
        )
        if cache.get("key") != key:
            cache.clear()
            cache["value"] = original(*args, **kwargs)
            cache["key"] = key
        return cache["value"]

    load._spatialafford_cached = True
    tracking.load_resource_as_video_frames = load


def _verify_checkpoint(predictor, checkpoint, root):
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    current = predictor.model.state_dict()
    missing = sorted(set(current) - set(state))
    extra = sorted(set(state) - set(current))
    shapes = [k for k in current if k in state and current[k].shape != state[k].shape]
    if missing or extra or shapes:
        raise RuntimeError(
            "SAM3.1 full checkpoint mismatch: "
            + str({"missing": missing[:10], "extra": extra[:10], "shapes": shapes[:10]})
        )
    checked = []
    for prefix in ("tracker.model.", "detector."):
        names = [k for k in current if k.startswith(prefix) and current[k].numel() > 0]
        for k in (names[0], names[-1]):
            if not torch.equal(current[k].detach().cpu(), state[k].to(current[k].dtype)):
                raise RuntimeError("SAM3.1 checkpoint values mismatch: " + k)
            checked.append(k)
    atomic_json(
        root
        / "logs/shared"
        / ("sam31_checkpoint_gpu" + os.environ.get("CUDA_VISIBLE_DEVICES", "unknown") + ".json"),
        {
            "checkpoint": str(checkpoint),
            "keys": len(state),
            "missing": missing,
            "unexpected": extra,
            "shape_mismatches": shapes,
            "value_checks": checked,
            "verified": True,
        },
    )


def _run_prompt(predictor, video_dir: Path, prompt: str):
    import gc, torch

    for attempt in range(3):
        try:
            return _run_prompt_once(predictor, video_dir, prompt)
        except torch.OutOfMemoryError:
            model = predictor.model
            grounding = int(getattr(model, "batched_grounding_batch_size", 1))
            postprocess = int(getattr(model, "postprocess_batch_size", 1))
            if attempt == 2 or (grounding == 1 and postprocess == 1):
                raise
            model.batched_grounding_batch_size = max(1, grounding // 2)
            model.postprocess_batch_size = max(1, postprocess // 2)
            print(
                "SAM31_RETRY_SMALLER_BATCH",
                prompt,
                model.batched_grounding_batch_size,
                model.postprocess_batch_size,
                flush=True,
            )
        gc.collect()
        torch.cuda.empty_cache()


def _ensure_tracker_conditioning(predictor):
    tracker = predictor.model.tracker
    original = tracker.propagate_in_video
    model = getattr(tracker, "model", tracker)
    if hasattr(model, "_reset_tracking_results"):
        reset = model._reset_tracking_results

        def preserve_inputs(state):
            if _restore_condition_frame(tracker, state):
                return
            reset(state)

        model._reset_tracking_results = preserve_inputs

    def propagate(state, *args, **kwargs):
        if state.get("obj_ids") and not state.get("output_dict", {}).get("cond_frame_outputs"):
            before = {
                str(k): {name: len(values) for name, values in v.items()}
                for k, v in state.get("temp_output_dict_per_obj", {}).items()
            }
            tracker.propagate_in_video_preflight(
                state, run_mem_encoder=kwargs.get("run_mem_encoder", True)
            )
            print(
                "SAM31_TRACKER_PREFLIGHT",
                len(state["obj_ids"]),
                "temporary",
                before,
                "conditioned",
                len(state.get("output_dict", {}).get("cond_frame_outputs", {})),
                flush=True,
            )
        try:
            yield from original(state, *args, **kwargs)
        except RuntimeError as error:
            if str(error) != "No points are provided; please add points first":
                raise
            count = tracker._get_obj_num(state)
            print(
                "SAM31_EMPTY_TRACKER_STATE",
                "obj_ids",
                state.get("obj_ids"),
                "active",
                count,
                "conditioning",
                len(state.get("output_dict", {}).get("cond_frame_outputs", {})),
                "temporary",
                {
                    str(k): {name: len(values) for name, values in v.items()}
                    for k, v in state.get("temp_output_dict_per_obj", {}).items()
                },
                flush=True,
            )
            if state.get("obj_ids") or count:
                raise
            import torch

            frame = kwargs.get("start_frame_idx", args[0] if args else 0)
            size = tracker.low_res_mask_size
            yield frame, [], torch.empty((0, 1, size, size), device="cuda"), None, torch.empty(
                (0, 1), device="cuda"
            )

    tracker.propagate_in_video = propagate


def _local_checkpoint(source):
    import fcntl, tempfile

    info = source.stat()
    key = hashlib.sha256(
        f"{source.resolve()}:{info.st_size}:{info.st_mtime_ns}".encode()
    ).hexdigest()[:20]
    directory = Path("/tmp/spatialafford_weights")
    directory.mkdir(exist_ok=True)
    target = directory / (key + ".pt")
    with (directory / (key + ".lock")).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if not target.is_file() or target.stat().st_size != info.st_size:
            temporary = target.with_suffix(".tmp")
            shutil.copyfile(source, temporary)
            os.replace(temporary, target)
    return target


def _restore_condition_frame(tracker, state):
    frames = set()
    for name in ("point_inputs_per_obj", "mask_inputs_per_obj"):
        for values in state.get(name, {}).values():
            frames.update(values)
    if not frames:
        return False
    tracker.propagate_in_video_preflight(state, run_mem_encoder=True)
    outputs = state["output_dict"]
    if outputs["cond_frame_outputs"]:
        return True
    available = frames.intersection(outputs["non_cond_frame_outputs"])
    if not available:
        return False
    frame = min(available)
    outputs["cond_frame_outputs"][frame] = outputs["non_cond_frame_outputs"].pop(frame)
    indices = state["consolidated_frame_inds"]
    indices["cond_frame_outputs"].add(frame)
    indices["non_cond_frame_outputs"].discard(frame)
    for values in state.get("output_dict_per_obj", {}).values():
        if frame in values["non_cond_frame_outputs"]:
            values["cond_frame_outputs"][frame] = values["non_cond_frame_outputs"].pop(frame)
    state["first_ann_frame_idx"] = frame
    print("SAM31_KEEP_REMAINING_PROMPT", frame, "input_frames", len(frames), flush=True)
    return True


def offload_tracker_state(predictor):
    import torch
    import sam3.model.video_tracking_multiplex as implementation

    merge = implementation._merge
    if not getattr(merge, "_device_safe", False):

        def safe_merge(d1, d2, k1, k2, d2_idx, strict=True):
            if k1 in d1 and k2 in d2 and torch.is_tensor(d1[k1]) and torch.is_tensor(d2[k2]):
                d2 = dict(d2)
                d2[k2] = d2[k2].to(device=d1[k1].device)
            return merge(d1, d2, k1, k2, d2_idx, strict)

        safe_merge._device_safe = True
        implementation._merge = safe_merge
    append = implementation._append
    if not getattr(append, "_device_safe", False):

        def safe_append(d1, d2, k1, k2, dim=0, strict=True):
            if k1 in d1 and k2 in d2 and torch.is_tensor(d1[k1]) and torch.is_tensor(d2[k2]):
                d2 = dict(d2)
                d2[k2] = d2[k2].to(device=d1[k1].device)
            return append(d1, d2, k1, k2, dim, strict)

        safe_append._device_safe = True
        implementation._append = safe_append
    model = predictor.model.tracker.model
    original = model.init_state

    def initialize(*args, **kwargs):
        kwargs["offload_state_to_cpu"] = True
        return original(*args, **kwargs)

    model.init_state = initialize
