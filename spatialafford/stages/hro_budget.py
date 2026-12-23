"""Enforce the global HRO budget after group and DBSCAN selection."""

import argparse
import json
import shutil
from pathlib import Path

from spatialafford.io import PROJECTION_DIR
from .common import CFG, atomic, runtime


def cap_hro_frames(pick_dir, limit=30, cleanup_extras=True):
    for summary in Path(pick_dir).glob("*/summary.json"):
        rows = []
        for row in json.loads(summary.read_text())["rows"]:
            query_dir = next(summary.parent.glob(row["desc_id"] + "_*"))
            initial = [frame for frame in row["rows"] if not frame.get("is_appended_frame")]
            appended = sorted(
                [frame for frame in row["rows"] if frame.get("is_appended_frame")],
                key=lambda frame: int(frame["rank"]),
            )
            kept = initial + appended[:limit]
            for frame in appended[limit:]:
                if not cleanup_extras:
                    continue
                image = Path(frame["saved_image"])
                if image.parent.resolve() != query_dir.resolve():
                    raise RuntimeError("Budget cleanup outside isolated query folder")
                diagnostics = query_dir / "diagnostics/budget_extras"
                diagnostics.mkdir(parents=True, exist_ok=True)
                if image.exists():
                    shutil.move(image, diagnostics / image.name)
                name = (
                    f"rank_{int(frame['rank']):02d}_"
                    f"vid_{frame['video_id']}_t_{frame['frame_id']}"
                )
                unit = query_dir / PROJECTION_DIR / name
                if unit.exists():
                    shutil.move(unit, diagnostics / name)
            ranks = {int(frame["rank"]) for frame in kept}
            results = []
            for result in row.get("results", []):
                result = dict(result)
                result["rows"] = [
                    frame
                    for frame in result.get("rows", [])
                    if int(frame.get("rank", 0)) in ranks
                ]
                if result["rows"]:
                    results.append(result)
            row.update(
                rows=kept,
                picked=kept,
                saved=[frame["saved_image"] for frame in kept],
                appended_rows=kept[len(initial) :],
                num_appended_rows=len(kept) - len(initial),
                num_selected_frames=len(kept),
                hro_max_total_appended=limit,
                results=results,
            )
            atomic(query_dir / "summary.json", row)
            rows.append(row)
        atomic(summary, {"visit_id": summary.parent.name, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=CFG.get("hro_max_new_images", 30))
    parser.add_argument("--keep-extras", action="store_true",
                        help="Keep unused image and SAM files in place for later budgets")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    cap_hro_frames(runtime(args.model) / "picks" / args.model,
                   limit=args.limit, cleanup_extras=not args.keep_extras)
