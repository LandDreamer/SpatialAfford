from spatialafford.randomness import stable_seed, seed_everything
import os
import sys
import pickle
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import time

import cv2
# Scene/video processes already run in parallel; nested OpenCV pools add
# hundreds of native threads per worker for small mask resize operations.
cv2.setNumThreads(1)
import numpy as np
import open3d as o3d
from fire import Fire
from loguru import logger
from omegaconf import OmegaConf
from pycocotools import mask as mask_utils
from tqdm import tqdm

sys.path.append(".")
from spatialafford.data.scenefun3d.dataset import SceneFunJsonDataset
from spatialafford.geometry.points import denoise, generate_point

def _chunk_list(items, n):
    if n <= 1:
        return [items]
    cs = int(np.ceil(len(items) / n))
    return [items[i * cs : (i + 1) * cs] for i in range(n) if items[i * cs : (i + 1) * cs]]


def _rle_for_pycoco(rle):
    if rle is None:
        return None
    if isinstance(rle, np.ndarray):
        rle = rle.item()
    if not isinstance(rle, dict):
        return None
    out = {"size": rle.get("size"), "counts": rle.get("counts")}
    c = out.get("counts")
    if isinstance(c, str):
        out["counts"] = c.encode("utf-8")
    return out


def _bbox_xyxy_from_rle(rle0):
    try:
        x, y, w, h = [float(v) for v in mask_utils.toBbox(rle0)]
        return [x, y, x + max(0.0, w), y + max(0.0, h)]
    except Exception:
        return [0.0, 0.0, 0.0, 0.0]


def _find_npz(root, scene_id, frame_id, image_path):
    stem = Path(image_path).stem if image_path else ""
    for p in (
        Path(root) / str(scene_id) / "frames" / f"{stem}.npz",
        Path(root) / str(scene_id) / "frames" / f"{frame_id}.npz",
    ):
        if p.exists():
            return str(p)
    return None


def _to_lower_set(v):
    if v is None:
        return set()
    if isinstance(v, str):
        items = [x.strip() for x in v.split(",")]
    else:
        try:
            items = list(v)
        except Exception:
            items = [v]
    out = set()
    for x in items:
        if x is None:
            continue
        s = str(x).strip().lower()
        if s:
            out.add(s)
    return out


def _objs_from_npz(npz_path, fi, cfg):
    data = np.load(npz_path, allow_pickle=True)
    rles = data.get("mask_rles", np.array([], dtype=object))
    scores = np.asarray(data.get("scores", np.zeros((len(rles),), dtype=np.float32))).reshape(-1)
    prompt_names = data.get("prompt_names", None)
    if prompt_names is not None:
        prompt_names = np.asarray(prompt_names, dtype=object).reshape(-1)

    image = np.ascontiguousarray(fi["img"])
    depth = np.asarray(fi["depth"])
    pose = np.asarray(fi.get("pose", None)) if fi.get("pose", None) is not None else None
    K = np.asarray(fi.get("depth_intrinsics", None))
    if K is None or K.shape != (3, 3):
        return []

    h, w = depth.shape[:2]
    min_score = float(getattr(cfg, "min_mask_score", 0.0))
    min_vpr = float(getattr(cfg, "min_valid_points_ratio", 0.1))
    vox = float(getattr(cfg, "voxel_size", 0.01))
    den_eps = float(getattr(cfg, "denoise_eps", 0.03))
    den_ratio = float(getattr(cfg, "denoise_min_ratio", 0.2))

    max_raw_points = int(getattr(cfg, "max_raw_points", 50000))
    max_raw_points = 0 if max_raw_points < 0 else max_raw_points
    do_stat = bool(getattr(cfg, "do_statistical_outlier", True))
    nb_neighbors = int(getattr(cfg, "stat_nb_neighbors", 30))
    std_ratio = float(getattr(cfg, "stat_std_ratio", 1.5))
    do_denoise = bool(getattr(cfg, "do_denoise", True))

    exclude_classes = _to_lower_set(getattr(cfg, "exclude_classes", None))

    out = []

    for i in range(int(len(rles))):
        if exclude_classes and prompt_names is not None and i < len(prompt_names):
            pn = str(prompt_names[i]).strip().lower()
            if pn in exclude_classes:
                continue

        s = float(scores[i]) if i < scores.size else 0.0
        if s < min_score:
            continue
        
        rle0 = _rle_for_pycoco(rles[i])
        if rle0 is None:
            continue

        try:
            total = int(mask_utils.area(rle0))
        except Exception:
            total = 0
        if total <= 0:
            continue

        mask = mask_utils.decode(rle0).astype(np.uint8)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        points, _ = generate_point(image, depth, mask, K, pose)
        points = np.ascontiguousarray(points, dtype=np.float32)
        if points.shape[0] == 0:
            continue

        if max_raw_points and points.shape[0] > max_raw_points:
            rng = np.random.default_rng(stable_seed(fi["frame_id"], i))
            sel = rng.choice(points.shape[0], size=max_raw_points, replace=False)
            points = points[sel]

        vpr = float(points.shape[0]) / float(total)
        if vpr < min_vpr:
            continue

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd = pcd.voxel_down_sample(voxel_size=vox)
        if do_stat and len(pcd.points) >= max(50, nb_neighbors * 2):
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
        if do_denoise and len(pcd.points) >= 50:
            pcd, _ = denoise(pcd, eps=den_eps, min_points=4, min_ratio=den_ratio, do_rm_noise=False)

        new_points = np.asarray(pcd.points)
        if new_points.shape[0] == 0:
            continue

        obj = {
            "video_id": fi["video_id"],
            "frame_id": fi["frame_id"],
            "mask": mask_utils.encode(np.asfortranarray(mask.astype(np.uint8))),
            "mask_score": s,
            "bbox": _bbox_xyxy_from_rle(rle0),
            "valid_points_ratio": vpr,
            "points": new_points,
        }
        if prompt_names is not None and i < len(prompt_names):
            obj["prompt_name"] = str(prompt_names[i])
        out.append(obj)

    return out


_FRAME_CONTEXT = None


def _init_frame_context(dataset, video_id, sam_npz_root, cfg, available, all_fids):
    global _FRAME_CONTEXT
    _FRAME_CONTEXT = (dataset, video_id, sam_npz_root, cfg, available, all_fids)


def _project_frame_task(frame_idx):
    return _project_video_frame(*_FRAME_CONTEXT[:2], frame_idx, *_FRAME_CONTEXT[2:])


def _project_video_frame(dataset, video_id, frame_idx, sam_npz_root, cfg, available, all_fids):
    frame_id = all_fids[frame_idx]
    frame_dict = dataset.videos_info[video_id][frame_id]
    stem = Path(frame_dict.get("image_path", "")).stem
    if stem not in available and str(frame_id) not in available:
        return None
    npz_path = _find_npz(sam_npz_root, dataset.scene_id, frame_id, frame_dict.get("image_path", ""))
    if npz_path is None:
        return None
    fi = dataset.get_item_in_video(video_id, frame_idx)
    fi["video_id"] = video_id
    fi["frame_id"] = frame_id
    pose = fi.get("pose", None)
    if pose is not None and np.abs(np.asarray(pose)).max() == np.inf:
        return None
    return _objs_from_npz(npz_path, fi, cfg)


def _infer_one_video(dataset, video_id, stride, sam_npz_root, cfg):
    """Project one video's sampled frames while preserving frame order."""
    video_frames_obj_infos = []
    all_fids = dataset.get_video_frames_ids(video_id)
    available = {p.stem for p in (Path(sam_npz_root) / str(dataset.scene_id) / 'frames').glob('*.npz')}
    workers = max(1, int(getattr(cfg, "frame_workers", 1)))
    if workers > 1:
        frame_indices = range(0, len(all_fids), stride)
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=_init_frame_context,
            initargs=(dataset, video_id, sam_npz_root, cfg, available, all_fids),
        ) as pool:
            for result in tqdm(
                pool.map(_project_frame_task, frame_indices),
                total=len(frame_indices),
                desc=f"{dataset.scene_id}:{video_id}",
                leave=False,
            ):
                if result is not None:
                    video_frames_obj_infos.append(result)
        return video_frames_obj_infos
    for frame_idx in tqdm(
        range(0, len(all_fids), stride),
        desc=f"{dataset.scene_id}:{video_id}",
        leave=False,
    ):
        frame_id = all_fids[frame_idx]
        frame_dict = dataset.videos_info[video_id][frame_id]
        stem = Path(frame_dict.get('image_path', '')).stem
        if stem not in available and str(frame_id) not in available:
            continue
        npz_path = _find_npz(
            sam_npz_root,
            dataset.scene_id,
            frame_id,
            frame_dict.get("image_path", ""),
        )
        if npz_path is None:
            continue

        fi = dataset.get_item_in_video(video_id, frame_idx)
        fi["video_id"] = video_id
        fi["frame_id"] = frame_id

        pose = fi.get("pose", None)
        if pose is not None and np.abs(np.asarray(pose)).max() == np.inf:
            continue
        video_frames_obj_infos.append(_objs_from_npz(npz_path, fi, cfg))
    return video_frames_obj_infos


def infer_jsons(cfg, json_paths, save_dir, sam_npz_root, worker_id=0):
    stride = int(getattr(cfg, "frame_stride", 1))
    stride = 1 if stride < 1 else stride
    logger.info(f"worker {worker_id} start infer {len(json_paths)} (frame_stride={stride})")

    for json_path in json_paths:
        dataset = SceneFunJsonDataset(json_path, True)
        save_path = os.path.join(save_dir, f"{dataset.scene_id}.pkl")
        if os.path.exists(save_path):
            logger.warning(f"{save_path} exists, skip!")
            continue

        frames_obj_infos = defaultdict(list)
        t0 = time()
        video_workers = max(1, int(getattr(cfg, "video_workers", 1)))
        video_ids = list(dataset.video_ids)
        if video_workers == 1 or len(video_ids) <= 1:
            for video_id in video_ids:
                frames_obj_infos[video_id] = _infer_one_video(
                    dataset, video_id, stride, sam_npz_root, cfg
                )
        else:
            # Dataset metadata is read-only here and each thread touches a
            # distinct physical video. Assign results in dataset.video_ids
            # order so the serialized contract stays identical.
            with ThreadPoolExecutor(max_workers=min(video_workers, len(video_ids))) as ex:
                futures = {
                    video_id: ex.submit(
                        _infer_one_video,
                        dataset,
                        video_id,
                        stride,
                        sam_npz_root,
                        cfg,
                    )
                    for video_id in video_ids
                }
                for video_id in video_ids:
                    frames_obj_infos[video_id] = futures[video_id].result()

        dataset.data_dict["frames_obj_infos"] = frames_obj_infos
        dataset.data_dict["time_cost"] = time() - t0
        with open(save_path, "wb") as f:
            pickle.dump(dataset.data_dict, f)
        logger.info(f"worker {worker_id} save to {save_path} done! time: {dataset.data_dict['time_cost']}")


def _infer_video_part(cfg, json_path, video_id, part_root, sam_npz_root):
    """Process one physical video in its own process and checkpoint locally."""
    dataset = SceneFunJsonDataset(json_path, True)
    scene_id = str(dataset.scene_id)
    part_dir = Path(part_root) / scene_id
    part_dir.mkdir(parents=True, exist_ok=True)
    part_path = part_dir / f"{video_id}.pkl"
    if part_path.is_file():
        return str(part_path)

    stride = max(1, int(getattr(cfg, "frame_stride", 1)))
    t0 = time()
    frames = _infer_one_video(dataset, video_id, stride, sam_npz_root, cfg)
    payload = {
        "scene_id": scene_id,
        "video_id": str(video_id),
        "frames_obj_infos": frames,
        "time_cost": float(time() - t0),
    }
    tmp_path = part_dir / f".{video_id}.{os.getpid()}.tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(payload, f)
    os.replace(tmp_path, part_path)
    logger.info(f"video part done: {scene_id}:{video_id} -> {part_path}")
    return str(part_path)


def _assemble_scene_from_parts(json_path, save_dir, part_root):
    dataset = SceneFunJsonDataset(json_path, True)
    save_path = Path(save_dir) / f"{dataset.scene_id}.pkl"
    if save_path.is_file():
        return str(save_path)

    frames_obj_infos = defaultdict(list)
    total_time = 0.0
    for video_id in dataset.video_ids:
        part_path = Path(part_root) / str(dataset.scene_id) / f"{video_id}.pkl"
        if not part_path.is_file():
            raise FileNotFoundError(f"missing video part: {part_path}")
        with open(part_path, "rb") as f:
            payload = pickle.load(f)
        frames_obj_infos[video_id] = payload["frames_obj_infos"]
        total_time += float(payload.get("time_cost", 0.0))

    dataset.data_dict["frames_obj_infos"] = frames_obj_infos
    dataset.data_dict["time_cost"] = total_time
    tmp_path = save_path.parent / f".{save_path.name}.{os.getpid()}.tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(dataset.data_dict, f)
    os.replace(tmp_path, save_path)
    logger.info(f"assembled scene {dataset.scene_id} -> {save_path}")
    return str(save_path)


def _parse_bool_arg(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"1", "true", "t", "yes", "y"}:
            return True
        if value in {"0", "false", "f", "no", "n", ""}:
            return False
    return bool(value)


def _parse_optional_int_arg(value, name):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    try:
        return int(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be an integer or empty, got {value!r}") from e


def main(config_path, reverse=False, begin=None, end=None):
    seed_everything()
    cfg = OmegaConf.load(config_path).gen_dino_feat_and_points
    execution_path = Path(config_path).with_name("projection_execution.json")
    if execution_path.is_file():
        execution = json.loads(execution_path.read_text())
        if set(execution) != {"frame_workers"}:
            raise ValueError("Projection execution override only supports frame_workers")
        workers = int(execution["frame_workers"])
        if not 1 <= workers <= 32 or int(getattr(cfg, "max_raw_points", 50000)) != 0:
            raise ValueError("Frame processes require 1-32 workers and uncapped points")
        cfg.frame_workers = workers
        logger.info(f"projection frame execution workers={workers}; algorithm settings unchanged")
    save_dir = os.path.join(cfg.save_root, cfg.save_name)
    sam_npz_root = str(cfg.data_source)
    os.makedirs(save_dir, exist_ok=True)

    default_scene_info_root = "."
    scene_info_root = str(getattr(cfg, "scene_info_root", default_scene_info_root))

    try:
        scene_ids = [
            d
            for d in os.listdir(sam_npz_root)
            if os.path.isdir(os.path.join(sam_npz_root, d))
        ]
    except Exception as e:
        raise RuntimeError(f"Failed to list SAM npz root: {sam_npz_root} ({e})")

    scene_info_paths = []
    for sid in sorted(scene_ids):
        cand_pkl = os.path.join(scene_info_root, f"{sid}.pkl")
        cand_json = os.path.join(scene_info_root, f"{sid}.json")
        if os.path.exists(cand_pkl):
            scene_info_paths.append(cand_pkl)
        elif os.path.exists(cand_json):
            scene_info_paths.append(cand_json)
        else:
            logger.warning(f"missing scene info for {sid} under {scene_info_root}, skip")

    scene_info_paths = [
        p
        for p in scene_info_paths
        if not os.path.exists(os.path.join(save_dir, f"{Path(p).stem}.pkl"))
    ]
    reverse = _parse_bool_arg(reverse)
    begin = _parse_optional_int_arg(begin, "begin")
    end = _parse_optional_int_arg(end, "end")
    if reverse:
        scene_info_paths = scene_info_paths[::-1]
    scene_info_paths = scene_info_paths[begin:end]

    num_workers = int(getattr(cfg, "num_workers", 8))
    num_workers = 1 if num_workers < 1 else num_workers

    logger.info(
        f"infer total {len(scene_info_paths)} "
        f"(reverse={reverse}, begin={begin}, end={end}, num_workers={num_workers})"
    )
    if not scene_info_paths:
        logger.info(f"Results save to {save_dir}, done!")
        return

    parallel_by_video = bool(getattr(cfg, "parallel_by_video", False))
    if parallel_by_video:
        part_root = str(
            getattr(
                cfg,
                "part_dir",
                os.path.join(cfg.save_root, 'projection_parts', str(cfg.save_name)),
            )
        )
        tasks = []
        scene_paths = {}
        remaining_videos = {}
        for scene_info_path in scene_info_paths:
            dataset = SceneFunJsonDataset(scene_info_path, True)
            scene_id = str(dataset.scene_id)
            scene_paths[scene_id] = scene_info_path
            remaining_videos[scene_id] = len(dataset.video_ids)
            for video_id in dataset.video_ids:
                tasks.append((scene_info_path, scene_id, str(video_id)))
        logger.info(
            f"parallel-by-video: {len(tasks)} videos from "
            f"{len(scene_info_paths)} scenes, part_root={part_root}"
        )
        with ProcessPoolExecutor(max_workers=min(num_workers, len(tasks))) as ex:
            futures = {
                ex.submit(
                    _infer_video_part,
                    cfg,
                    scene_info_path,
                    video_id,
                    part_root,
                    sam_npz_root,
                ): scene_id
                for scene_info_path, scene_id, video_id in tasks
            }
            for future in as_completed(futures):
                future.result()
                scene_id = futures[future]
                remaining_videos[scene_id] -= 1
                if remaining_videos[scene_id] == 0:
                    _assemble_scene_from_parts(scene_paths[scene_id], save_dir, part_root)
        logger.info(f"Results save to {save_dir}, done!")
        return

    if num_workers == 1:
        infer_jsons(cfg, scene_info_paths, save_dir, sam_npz_root, worker_id=0)
        logger.info(f"Results save to {save_dir}, done!")
        return

    chunks = _chunk_list(scene_info_paths, min(num_workers, len(scene_info_paths)))
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        futs = [
            ex.submit(infer_jsons, cfg, chunk, save_dir, sam_npz_root, wid)
            for wid, chunk in enumerate(chunks)
        ]
        for fut in as_completed(futs):
            fut.result()

    logger.info(f"Results save to {save_dir}, done!")


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.set_start_method("spawn", force=True)
    Fire(main)
