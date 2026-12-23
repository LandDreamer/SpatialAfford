"""Content hashes for the decoded RGB images passed to VLMs."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

_CACHE = {}


def _signature(path):
    stat = path.stat()
    return (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def rgb_sha256(path):
    path = Path(path)
    signature = _signature(path)
    if signature not in _CACHE:
        with Image.open(path) as picture:
            digest = hashlib.sha256(np.asarray(picture.convert("RGB")).tobytes()).hexdigest()
        if _signature(path) == signature:
            if len(_CACHE) >= 4096:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[signature] = digest
        else:
            return rgb_sha256(path)
    return _CACHE[signature]
