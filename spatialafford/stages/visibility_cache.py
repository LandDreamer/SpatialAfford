"""Cache exact geometry-only visibility and overlap computations."""

import atexit, hashlib, io, os, weakref
from collections import OrderedDict
from pathlib import Path
import numpy as np
from spatialafford.randomness import base_seed


def install(td, vectorize=True):
    if vectorize:
        from .tcd_selection import vector_visibility

        vector_visibility(td)
    from functools import lru_cache

    td.base._img_size = lru_cache(maxsize=8192)(td.base._img_size)
    original = td._compute_projected_visible_detail
    root = Path(os.environ["SPATIALAFFORD_CACHE_DIR"]) / "visibility"
    root.mkdir(parents=True, exist_ok=True)
    memory = OrderedDict()
    fingerprints = {}
    stats = {"memory_hits": 0, "disk_hits": 0, "computed": 0}

    def visible(points, fi, *args, **kw):
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or not len(pts) or not isinstance(fi, dict):
            return original(points, fi, *args, **kw)
        identity = id(pts)
        old = fingerprints.get(identity)
        if old is None or old[0]() is not pts:
            digest = hashlib.sha256(pts.tobytes()).digest()
            fingerprints[identity] = (weakref.ref(pts), digest)
        else:
            digest = old[1]
        maximum = int(kw.get("max_points", args[0] if args else 80000))
        seed_value = kw.get("seed", args[1] if len(args) > 1 else None)
        seed = base_seed() if seed_value is None else int(seed_value)
        if maximum <= 0 or maximum >= len(pts):
            maximum = 0
            seed = 0
        scale = float(kw.get("z_band_scale", args[2] if len(args) > 2 else 0.05))
        bias = float(kw.get("z_band_bias", args[3] if len(args) > 3 else 0.05))
        pose = np.asarray(fi.get("pose"), dtype=np.float64)
        k = np.asarray(fi.get("intrinsics") or fi.get("intrinsic"), dtype=np.float64)
        path = str(fi.get("image_path", ""))
        if pose.shape != (4, 4) or k.shape != (3, 3) or not path:
            return original(points, fi, *args, **kw)
        size = td.base._img_size(path)
        key = hashlib.sha256(
            digest
            + pose.tobytes()
            + k.tobytes()
            + repr((pts.shape, path, size, maximum, seed, scale, bias)).encode()
        ).hexdigest()
        if key in memory:
            stats["memory_hits"] += 1
            memory.move_to_end(key)
            return memory[key]
        file = root / key[:2] / (key + ".npz")
        if file.is_file():
            with np.load(file) as data:
                value = (float(data["ratio"]), data["indices"])
            stats["disk_hits"] += 1
        else:
            value = original(points, fi, *args, **kw)
            stats["computed"] += 1
            file.parent.mkdir(exist_ok=True)
            temporary = file.with_name(file.stem + f".{os.getpid()}.npz")
            # ZIP writers seek; shared filesystems may only support sequential
            # writes. Build identical NPZ bytes in memory before committing.
            buffer = io.BytesIO()
            np.savez(buffer, ratio=value[0], indices=value[1])
            temporary.write_bytes(buffer.getvalue())
            os.replace(temporary, file)
        memory[key] = value
        if len(memory) > 1024:
            memory.popitem(last=False)
        return value

    td._compute_projected_visible_detail = visible
    pairs = OrderedDict()
    normalized = {}

    def overlap(a, b):
        if a is None or b is None:
            return 0.0
        if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
            from .tcd_selection import fast_visible_overlap

            return fast_visible_overlap(a, b)
        key = (id(a), id(b))
        old = pairs.get(key)
        if old is not None and old[0]() is a and old[1]() is b:
            return old[2]
        values = []
        for array in (a, b):
            prior = normalized.get(id(array))
            if prior is None or prior[0]() is not array:
                raw = np.asarray(array, dtype=np.int64).reshape(-1)
                prior = (weakref.ref(array), np.unique(raw), raw.size)
                normalized[id(array)] = prior
            values.append(prior)
        (_, x, n), (_, y, m) = values
        if not n or not m:
            value = 0.0
        else:
            if len(x) > len(y):
                x, y = y, x
            pos = np.searchsorted(y, x)
            ok = pos < len(y)
            intersection = int(np.count_nonzero(y[pos[ok]] == x[ok]))
            value = intersection / float(max(1, n + m - intersection))
        pairs[key] = (weakref.ref(a), weakref.ref(b), value)
        if len(pairs) > 50000:
            pairs.popitem(last=False)
        if len(normalized) > 8192:
            normalized.clear()
        return value

    td._visible_overlap_ratio = overlap
    atexit.register(lambda: print("VISIBILITY_CACHE", stats, flush=True))
