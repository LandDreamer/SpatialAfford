"""Official AP and top-1 point IoU. GT is read only in this stage."""

import argparse, contextlib, io, json, re, sys
from pathlib import Path
import numpy as np
from spatialafford.io import prediction_stages
from .common import CFG, REPO, ROOT, atomic, runtime


def top1_iou(task):
    out, subset, key = task
    from eval.affordance_grounding.eval_utils.rle import rle_decode

    labels = np.loadtxt(subset / (key + ".txt"), dtype=np.int64)
    valid = labels != 255
    gt_binary = ((labels > 0) & (labels < 255)) | (labels >= 1000)
    candidates = []
    for line in (out / (key + ".txt")).read_text().splitlines():
        if not line.strip():
            continue
        path, score = line.split()[:2]
        score = float(score)
        if score < 0.1:
            continue
        encoded = (out / path).read_text().strip()
        if encoded:
            candidates.append((score, rle_decode(encoded, len(labels)) > 0))
    candidates.sort(key=lambda item: item[0], reverse=True)
    pred = candidates[0][1] if candidates else np.zeros(len(labels), bool)
    a = pred[valid]
    b = gt_binary[valid]
    union = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum()) / union if union else 0.0


def evaluate_stage(task):
    model, stage, keys, subset = task
    rt = runtime(model)
    sys.path.insert(0, str(REPO / "evaluation"))
    from eval.affordance_grounding import evaluate as official_module
    from .eval_parallel import install

    install(official_module)
    official = official_module.main
    from eval.affordance_grounding.eval_utils.rle import rle_decode

    out = rt / "outputs" / model / stage
    if not all((out / (key + ".txt")).exists() for key in keys):
        raise RuntimeError("Incomplete predictions")
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        official(str(out), str(subset), 0)
    text = stream.getvalue()
    print(text, flush=True)
    values = re.findall(r"average\s*:\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)", text)
    if not values:
        raise RuntimeError("Official evaluator did not produce average AP")
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(max_workers=min(8, len(keys)), mp_context=get_context("fork")) as pool:
        ious = list(pool.map(top1_iou, [(out, subset, key) for key in keys]))
    return {
        **dict(zip(("AP", "AP50", "AP25"), map(float, values[-1]))),
        "mIoU": float(np.mean(ious)) * 100,
        "queries": len(keys),
        "per_query_IoU": dict(zip(keys, ious)),
    }


def evaluate(model):
    gt = Path(CFG.get("gt_dir") or "")
    if not CFG.get("gt_dir") or not gt.is_dir():
        raise FileNotFoundError("Set gt_dir for evaluation")
    rt = runtime(model)
    queries = json.loads((rt / "manifest.json").read_text())["queries"]
    subset = rt / "evaluation_gt"
    subset.mkdir(exist_ok=True)
    keys = [q["scene"] + "_" + q["desc_id"] for q in queries]
    for key in keys:
        source = gt / (key + ".txt")
        target = subset / source.name
        if not source.is_file():
            raise FileNotFoundError(source)
        if not target.exists():
            target.symlink_to(source)
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    stages = prediction_stages(rt / "outputs" / model)
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("fork")) as pool:
        metrics = dict(
            zip(
                stages, pool.map(evaluate_stage, [(model, stage, keys, subset) for stage in stages])
            )
        )
    atomic(ROOT / "reports" / model / "metrics.json", metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    evaluate(args.model)
