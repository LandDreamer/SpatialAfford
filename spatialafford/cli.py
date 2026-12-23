"""Command-line entry point for preprocessing, grounding and evaluation."""

import argparse
import json
from pathlib import Path
from spatialafford.config import MODELS, STAGES, load_config
from spatialafford.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser(description="SpatialAfford: CVC → TCD → HRO → RPR")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--models", help="Comma-separated qwen,molmo,molmo2")
    parser.add_argument("--scenes", help="Comma-separated scene IDs; defaults to the config")
    parser.add_argument("--gpus", help="Comma-separated physical GPU IDs")
    parser.add_argument(
        "--run-dir", help="Override output directory, relative to the current directory"
    )
    parser.add_argument("--stage", choices=STAGES, help="Run one stage")
    parser.add_argument("--from-stage", choices=STAGES)
    parser.add_argument("--to-stage", choices=STAGES)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print settings without writing or running anything"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.models:
        cfg["models"] = [m.strip() for m in args.models.split(",")]
        if not cfg["models"] or any(m not in MODELS for m in cfg["models"]):
            parser.error("--models must contain qwen, molmo or molmo2")
    if args.scenes:
        cfg["scenes"] = [s.strip() for s in args.scenes.split(",") if s.strip()]
        if not cfg["scenes"]:
            parser.error("--scenes must not be empty")
    if args.gpus:
        try:
            cfg["gpus"] = [int(g.strip()) for g in args.gpus.split(",")]
        except ValueError:
            parser.error("--gpus must be comma-separated integers")
        if not cfg["gpus"] or len(set(cfg["gpus"])) != len(cfg["gpus"]) or min(cfg["gpus"]) < 0:
            parser.error("--gpus must contain distinct non-negative IDs")
    if args.run_dir:
        cfg["run_dir"] = str(Path(args.run_dir).expanduser().resolve())
    if args.stage and (args.from_stage or args.to_stage):
        parser.error("Use --stage or --from-stage/--to-stage, not both")
    first = STAGES.index(args.from_stage) if args.from_stage else 0
    last = STAGES.index(args.to_stage) if args.to_stage else len(STAGES) - 1
    if first > last:
        parser.error("--from-stage must precede --to-stage")
    stages = [args.stage] if args.stage else list(STAGES[first : last + 1])
    if args.dry_run:
        print(
            json.dumps(
                {
                    "run_dir": cfg["run_dir"],
                    "seed": cfg["seed"],
                    "models": cfg["models"],
                    "gpus": cfg["gpus"],
                    "scenes": cfg["scenes"],
                    "stages": stages,
                    "presegment": cfg["presegment"],
                    "frame_stride": cfg["frame_stride"],
                    "tracking_frame_stride": cfg["tracking_frame_stride"],
                    "track_views": "all_rgb" if cfg["select_all_rgb_frames"] else "observed",
                    "hro_scene_fallback": "all calibrated RGB frames",
                    "inference": cfg.get("inference", {}),
                },
                indent=2,
            )
        )
        return
    Pipeline(cfg).run(stages)


if __name__ == "__main__":
    main()
