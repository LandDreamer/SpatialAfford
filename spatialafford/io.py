import json
import os
from pathlib import Path
import tempfile


PROJECTION_DIR = "fresh"
PREDICTION_STAGES = ("tcd", "hro", "rpr")
LEGACY_STAGES = ("tcd_seed", "seed", "final")


def prediction_stages(output_dir):
    """Keep the original layout when resuming or evaluating an older run."""
    if any((output_dir / name).is_dir() for name in LEGACY_STAGES):
        return LEGACY_STAGES
    return PREDICTION_STAGES


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
