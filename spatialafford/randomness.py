"""Shared seed and deterministic per-scene/view sampling keys."""

import hashlib
import json
import os
import random
import sys

DEFAULT_SEED = 2026
_fork_hook_installed = False


def base_seed():
    return int(os.environ.get("SPATIALAFFORD_SEED", DEFAULT_SEED))


def stable_seed(*parts):
    """Derive a uint32 seed without Python's process-dependent hash()."""
    payload = json.dumps(
        [base_seed(), *parts], ensure_ascii=False, separators=(",", ":"), default=str
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def seed_everything(seed=None, *, include_torch=False):
    """Initialize CPU RNGs; initialize Torch only in model workers."""
    global _fork_hook_installed
    seed = base_seed() if seed is None else int(seed)
    os.environ["SPATIALAFFORD_SEED"] = str(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    import numpy as np

    np.random.seed(seed)
    if "cv2" in sys.modules:
        sys.modules["cv2"].setRNGSeed(seed % (2**31))
    if "open3d" in sys.modules:
        sys.modules["open3d"].utility.random.seed(seed % (2**31))
    if include_torch:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if not _fork_hook_installed and hasattr(os, "register_at_fork"):
        # Avoid inheriting identical/advanced NumPy states or Python's automatic
        # reseeding in CPU children. Never initialize CUDA in a fork hook.
        os.register_at_fork(after_in_child=seed_everything)
        _fork_hook_installed = True
    return seed
