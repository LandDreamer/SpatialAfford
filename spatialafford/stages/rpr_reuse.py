"""Reuse completed RPR predictions only when its full seed input is identical."""

import os
from pathlib import Path
import tempfile

from spatialafford.config import load_config
from spatialafford.io import prediction_stages


def mask_paths(text):
    paths = []
    for line in text.splitlines():
        if not line.strip():
            continue
        path = Path(line.split()[0])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Prediction mask path leaves its output directory")
        paths.append(path)
    return paths


def atomic_bytes(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(value)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def reuse_identical_seeds(cfg, seed_dir, final_dir, scenes, sources, model="qwen"):
    accepted = []
    for source in map(Path, sources):
        if not (source / f"stages/{model}_evaluate.json").is_file():
            continue
        previous = load_config(source / "effective.yaml")
        if any(previous[key] != cfg[key] for key in ("seed", "data_root", "checkpoints")):
            raise RuntimeError("RPR reuse model, seed or dataset differs")
        output = source / f"runtime/{model}/outputs/{model}"
        _, hro, rpr = prediction_stages(output)
        accepted.append((output / hro, output / rpr))
    seed_dir, final_dir = Path(seed_dir), Path(final_dir)
    report = {"checked": 0, "reused": [], "seed_content_verified": True}
    for scene in scenes:
        for query in sorted(seed_dir.glob(str(scene) + "_*.txt")):
            if (final_dir / query.name).exists():
                continue
            report["checked"] += 1
            current = query.read_bytes()
            for previous_hro, previous_rpr in accepted:
                old_seed = previous_hro / query.name
                old_final = previous_rpr / query.name
                if not old_seed.is_file() or not old_final.is_file():
                    continue
                if old_seed.read_bytes() != current:
                    continue
                paths = mask_paths(current.decode())
                if not all((seed_dir / path).is_file() and (previous_hro / path).is_file()
                           and (seed_dir / path).read_bytes() == (previous_hro / path).read_bytes()
                           for path in paths):
                    continue
                final = old_final.read_bytes()
                masks = mask_paths(final.decode())
                if not all((previous_rpr / path).is_file() for path in masks):
                    continue
                for path in masks:
                    atomic_bytes(final_dir / path, (previous_rpr / path).read_bytes())
                atomic_bytes(final_dir / query.name, final)
                report["reused"].append(query.name)
                break
    return report
