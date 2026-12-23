"""Project tracked entities into all calibrated RGBs without extra SAM3 segmentation."""

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from threadpoolctl import threadpool_limits


def iter_rgb_frames(frames):
    for video, value in frames.items():
        if not isinstance(value, dict):
            continue
        if "image_path" in value:
            yield str(value.get("video_id", "")), str(value.get("frame_id", video)), value
        else:
            for timestamp, info in value.items():
                if isinstance(info, dict) and info.get("image_path"):
                    yield str(video), str(timestamp), info


_VIEW_FRAME_CONTEXT = None


def _extend_one_view(view):
    prepared, base = _VIEW_FRAME_CONTEXT
    video, timestamp, info = view
    pose = np.asarray(info.get("pose"), dtype=np.float64)
    intrinsic = info.get("intrinsics")
    if intrinsic is None:
        intrinsic = info.get("intrinsic")
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    if pose.shape != (4, 4) or intrinsic.shape != (3, 3):
        return []
    if not np.isfinite(pose).all() or not np.isfinite(intrinsic).all():
        return []
    size = None
    additions = []
    for index, (points, names, seen, observed) in enumerate(prepared):
        if (video, timestamp) in seen:
            continue
        uv, z = base._project_world_points(points, pose, intrinsic)
        finite = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 1e-6)
        if not finite.any():
            continue
        if size is None:
            size = base._img_size(str(info["image_path"]))
        width, height = size
        inside = (
            finite & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        )
        if not inside.any():
            continue
        visible = base._compute_projected_visible_ratio(points, info)
        if not visible > 0:
            continue
        # Only in-image projections define the 2D box.  Using every finite
        # projection lets off-screen points expand the clipped box to the
        # complete image and corrupts center/edge based view ranking.
        xy = uv[inside]
        lower = np.maximum(xy.min(axis=0), [0.0, 0.0])
        upper = np.minimum(xy.max(axis=0), [float(width), float(height)])
        if np.any(upper <= lower):
            continue
        box = [float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1])]
        for name in names:
            additions.append(
                (
                    index,
                    {
                        "video_id": video,
                        "frame_id": timestamp,
                        "bbox": box,
                        "prompt_name": name,
                        "mask_score": 0.0,
                        "view_source": "projected_track",
                        "segmentation_available": False,
                        "projected_visible_ratio": float(visible),
                    },
                )
            )
    return additions


def extend_track_views(tracks, frames, base, workers=1):
    # Visiting one frame for all tracks keeps its decoded depth in the bounded
    # cache. Each track still receives new observations in the original order.
    views = list(iter_rgb_frames(frames))
    expanded = []
    prepared = []
    for track in tracks:
        if track.get("view_scope") == "all_rgb_frames":
            expanded.append(track)
            continue
        observed = [dict(row) for row in track.get("instances_in_track", [])]
        seen = {(str(row.get("video_id", "")), str(row.get("frame_id", ""))) for row in observed}
        points = np.asarray(track.get("track_points", []), dtype=np.float32)
        names = [
            str(name) for name, count in (track.get("name_counter") or {}).items() if count > 0
        ]
        if points.ndim == 2 and points.shape[1] >= 3 and len(points) and names:
            prepared.append((points[:, :3], names, seen, observed))
        # Counts and confidence remain statistics of real SAM3 observations.
        expanded.append({**track, "instances_in_track": observed, "view_scope": "all_rgb_frames"})
    if int(workers) > 1 and views and prepared:
        # Fork inherits immutable geometry; ordered map retains every view/name order.
        global _VIEW_FRAME_CONTEXT
        _VIEW_FRAME_CONTEXT = (prepared, base)
        print("FULL_RGB_FRAME_EXPANSION_START", len(prepared), len(views), int(workers), flush=True)
        try:
            with threadpool_limits(limits=1):
                with ProcessPoolExecutor(
                    max_workers=int(workers), mp_context=get_context("fork")
                ) as pool:
                    for frame_number, additions in enumerate(
                        pool.map(_extend_one_view, views, chunksize=8), 1
                    ):
                        for index, observation in additions:
                            prepared[index][3].append(observation)
                        if frame_number % 512 == 0 or frame_number == len(views):
                            print(
                                "FULL_RGB_FRAME_EXPANSION_PROGRESS",
                                frame_number,
                                len(views),
                                flush=True,
                            )
        finally:
            _VIEW_FRAME_CONTEXT = None
        return expanded
    for video, timestamp, info in views:
        pose = np.asarray(info.get("pose"), dtype=np.float64)
        intrinsic = info.get("intrinsics")
        if intrinsic is None:
            intrinsic = info.get("intrinsic")
        intrinsic = np.asarray(intrinsic, dtype=np.float64)
        if pose.shape != (4, 4) or intrinsic.shape != (3, 3):
            continue
        if not np.isfinite(pose).all() or not np.isfinite(intrinsic).all():
            continue
        size = None
        for points, names, seen, observed in prepared:
            if (video, timestamp) in seen:
                continue
            uv, z = base._project_world_points(points, pose, intrinsic)
            finite = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 1e-6)
            if not finite.any():
                continue
            if size is None:
                size = base._img_size(str(info["image_path"]))
            width, height = size
            inside = (
                finite
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < width)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < height)
            )
            if not inside.any():
                continue
            visible = base._compute_projected_visible_ratio(points, info)
            if not visible > 0:
                continue
            xy = uv[inside]
            lower = np.maximum(xy.min(axis=0), [0.0, 0.0])
            upper = np.minimum(xy.max(axis=0), [float(width), float(height)])
            if np.any(upper <= lower):
                continue
            box = [float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1])]
            for name in names:
                observed.append(
                    {
                        "video_id": video,
                        "frame_id": timestamp,
                        "bbox": box,
                        "prompt_name": name,
                        "mask_score": 0.0,
                        "view_source": "projected_track",
                        "segmentation_available": False,
                        "projected_visible_ratio": float(visible),
                    }
                )
    return expanded


def install_full_view_tracks(base, workers=1):
    visible = base._compute_projected_visible_ratio
    if not getattr(visible, "_spatialafford_bounded_depth", False):
        values = {}
        stats = {"computed": 0, "hits": 0}

        def cache_key(points, info, maximum):
            array = np.asarray(points, dtype=np.float32)
            return (
                array.__array_interface__["data"][0],
                array.shape,
                array.strides,
                id(info),
                int(maximum),
            ), array

        def remember(points, info, value, maximum=80000):
            key, array = cache_key(points, info, maximum)
            values[key] = (array, info, float(value))

        def compute_visible(points, info, max_points=80000):
            key, array = cache_key(points, info, max_points)
            if key in values:
                stats["hits"] += 1
                return values[key][2]
            result = visible(points, info, max_points)
            stats["computed"] += 1
            remember(points, info, result, max_points)
            cache = getattr(base, "_DEPTH_CACHE", {})
            while len(cache) > 8:
                cache.pop(next(iter(cache)))
            return result

        compute_visible._spatialafford_bounded_depth = True
        compute_visible.remember = remember
        compute_visible.cache_stats = stats
        base._compute_projected_visible_ratio = compute_visible
    original = base._build_all_tracks
    if getattr(original, "_spatialafford_full_views", False):
        return

    def build(data):
        tracks = original(data)
        frames = data.get("videos_info") or data.get("frames_info") or {}
        import hashlib, pickle, os, fcntl
        from pathlib import Path

        # No VLM outputs enter this key or the projected observation records.
        version = Path(__file__).read_bytes() + Path(base.__file__).read_bytes()
        key = hashlib.sha256(version + pickle.dumps((tracks, frames), protocol=5)).hexdigest()
        root = (
            Path(os.environ.get("SPATIALAFFORD_CACHE_DIR", "/tmp/spatialafford_cache"))
            / "full_rgb_tracks"
        )
        root.mkdir(parents=True, exist_ok=True)
        path = root / (key + ".pkl")
        with (root / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                with path.open("rb") as stream:
                    result = pickle.load(stream)
            else:
                result = extend_track_views(tracks, frames, base, workers=workers)
                temporary = path.with_suffix("." + str(os.getpid()) + ".tmp")
                with temporary.open("wb") as stream:
                    pickle.dump(result, stream, protocol=5)
                temporary.replace(path)
            # The candidate finder revisits the same entity/frame pairs for
            # multiple questions. These exact ratios already came from it.
            for track in result:
                points = np.asarray(track.get("track_points", []), dtype=np.float32)
                if points.ndim != 2 or points.shape[1] != 3:
                    continue
                for row in track.get("instances_in_track", []):
                    if row.get("view_source") != "projected_track":
                        continue
                    info = base._get_frame_info(frames, row["frame_id"], row["video_id"])
                    base._compute_projected_visible_ratio.remember(
                        points, info, row["projected_visible_ratio"]
                    )
            return result

    build._spatialafford_full_views = True
    base._build_all_tracks = build
