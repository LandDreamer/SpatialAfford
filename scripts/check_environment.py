"""Fail fast when the active environment differs from the validated baseline."""

import importlib.metadata as metadata
import json
import platform
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def expected_versions():
    result = {}
    for raw in (ROOT / "requirements.txt").read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or " @ " in line:
            continue
        if line.count("==") != 1:
            raise ValueError(f"Every package must be pinned exactly: {line}")
        name, version = line.split("==", 1)
        result[name] = version
    return result


def main():
    mismatches = []
    versions = {}
    expected_python = (3, 11, 14)
    actual_python = sys.version_info[:3]
    if actual_python != expected_python:
        mismatches.append(
            f"Python {'.'.join(map(str, actual_python))} != 3.11.14"
        )
    expected = expected_versions()
    for package, required in expected.items():
        try:
            actual = metadata.version(package)
        except metadata.PackageNotFoundError:
            actual = None
        versions[package] = actual
        if actual != required:
            mismatches.append(f"{package} {actual!r} != {required!r}")

    cuda = {}
    try:
        import torch

        cuda = {
            "torch_build": torch.__version__,
            "cuda_wheel": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cudnn_runtime": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        if torch.version.cuda != "12.8":
            mismatches.append(f"Torch CUDA {torch.version.cuda!r} != '12.8'")
        if cuda["cudnn_runtime"] != 91002:
            mismatches.append(f"cuDNN {cuda['cudnn_runtime']!r} != 91002")
        if not cuda["cuda_available"]:
            mismatches.append("CUDA is unavailable")
    except Exception as error:
        cuda = {"error": f"{type(error).__name__}: {error}"}
        mismatches.append("Torch/CUDA runtime check failed; source scripts/activate-environment.sh")

    report = {
        "ok": not mismatches,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "requirements": str(ROOT / "requirements.txt"),
        "packages": versions,
        "cuda": cuda,
        "mismatches": mismatches,
    }
    print(json.dumps(report, indent=2))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
