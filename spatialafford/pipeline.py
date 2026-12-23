"""Run the validated stages in order, with one worker per configured GPU."""

import concurrent.futures as cf
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from spatialafford.config import REPO, STAGES, freeze_config, run_environment
from spatialafford.io import LEGACY_STAGES, PREDICTION_STAGES, PROJECTION_DIR, atomic_json, prediction_stages
from spatialafford.randomness import seed_everything

DEFAULT_BATCH = {
    "cvc_batch_size": {"qwen": 8, "molmo": 2, "molmo2": 1},
    "grounding_batch_size": {"qwen": 256, "molmo": 8, "molmo2": 4},
}
STAGE_MODULE = "spatialafford.stages."


class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg["run_dir"])
        self.env = run_environment(cfg)
        self.python = cfg.get("python", sys.executable)
        self.vlm_python = cfg.get("vlm_python", self.python)

    def command(self, args, label, model=None, gpu=None, vlm=False):
        log_dir = self.root / "logs" / (model or "shared")
        log_dir.mkdir(parents=True, exist_ok=True)
        env = {
            **self.env,
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        if model:
            env["SPATIALAFFORD_MODEL"] = model
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        python = self.vlm_python if vlm else self.python
        if list(args[:2]) == ["-m", "spatialafford.presegment"]:
            python = self.cfg.get("presegment_python", python)
        log = log_dir / (label + ".log")
        with log.open("a") as stream:
            try:
                subprocess.run(
                    [str(python), *map(str, args)],
                    env=env,
                    cwd=REPO,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            except subprocess.CalledProcessError as error:
                tail = ""
                try:
                    lines = log.read_text(errors="replace").splitlines()
                    tail = "\n".join(lines[-80:])
                except Exception:
                    pass
                detail = f"{label} failed; see {log}"
                if tail:
                    detail += "\n--- log tail ---\n" + tail
                raise RuntimeError(detail) from error

    def gpu_stage(self, module, label, model=None, extra=(), vlm=False, config=False):
        def one(item):
            shard, gpu = item
            args = ["-m", module]
            if config:
                args += ["--config", self.cfg["config_path"]]
            if model:
                args += ["--model", model]
            args += ["--shard", shard, *extra]
            self.command(args, label + f"_gpu{gpu}", model, gpu, vlm)

        with cf.ThreadPoolExecutor(len(self.cfg["gpus"])) as executor:
            list(executor.map(one, enumerate(self.cfg["gpus"])))

    def cpu_scenes(self, args, label, model=None, scene_arg="--scene_ids"):
        def one(scene):
            self.command([*args, scene_arg, scene], label + "_" + scene, model)

        with cf.ThreadPoolExecutor(self.cfg["cpu_workers"]) as executor:
            list(executor.map(one, self.cfg["scenes"]))

    def complete_empty(self, model, stage):
        rt = self.root / "runtime" / model
        out = rt / "outputs" / model / stage
        out.mkdir(parents=True, exist_ok=True)
        for query in json.loads((rt / "manifest.json").read_text())["queries"]:
            p = out / f'{query["scene"]}_{query["desc_id"]}.txt'
            if not p.exists():
                p.touch()

    def batch_size(self, model, kind):
        return self.cfg.get("inference", {}).get(kind, {}).get(
            model, DEFAULT_BATCH[kind][model]
        )

    def shared_stage(self, stage):
        alg = REPO / "spatialafford/algorithms/tracking"
        work = self.root
        if stage in ("track", "geometry"):
            active = work / "logs/shared/stream_shared_preprocess_active.json"
            complete = work / "logs/shared/stream_shared_preprocess_complete.json"
            failure = work / "logs/shared/stream_shared_preprocess_failure.json"
            if active.exists():
                while not complete.exists():
                    if failure.exists():
                        raise RuntimeError(f"Streaming shared preprocessing failed; see {failure}")
                    time.sleep(5)
                return {
                    "streamed_by_scene": True,
                    "record": json.loads(complete.read_text()),
                }
        source = self.cfg.get("initial_object_segmentation_dir")
        if source and stage in ("presegment", "project"):
            source = Path(source)
            missing = [s for s in self.cfg["scenes"] if not (source / (s + ".pkl")).is_file()]
            if missing:
                raise FileNotFoundError(
                    "Missing initial object segmentation PKLs: " + ",".join(missing)
                )
            if stage == "project":
                target = work / "projected/object_points"
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    if target.resolve() != source.resolve():
                        raise ValueError(
                            "Existing projection differs from initial_object_segmentation_dir; use a new run_dir"
                        )
                else:
                    target.symlink_to(source, target_is_directory=True)
            return {
                "initial_object_segmentation_reused": True,
                "stored_projection_reused": True,
                "source": str(source),
                "scenes": len(self.cfg["scenes"]),
            }
        if stage == "index":
            from spatialafford.index import build_index

            # Import compatibility packages only after setting the subprocess-equivalent paths.
            sys.path[:0] = self.env["PYTHONPATH"].split(os.pathsep)
            return build_index(self.cfg)
        if stage == "presegment":
            self.gpu_stage("spatialafford.presegment", stage, config=True)
            missing = [
                scene
                for scene in self.cfg["scenes"]
                if not (work / "object_masks" / scene / "summary.json").is_file()
            ]
            if missing:
                raise RuntimeError("Incomplete object segmentation scenes: " + ",".join(missing))
        elif stage == "project":
            import yaml

            cfg = {
                "gen_dino_feat_and_points": {
                    "data_source": str(work / "object_masks"),
                    "scene_info_root": str(work / "scene_index"),
                    "save_root": str(work / "projected"),
                    "save_name": "object_points",
                    "frame_stride": 1,
                    "num_workers": self.cfg["cpu_workers"],
                    "video_workers": 1,
                    "parallel_by_video": True,
                    "part_dir": str(work / "projection_parts"),
                    "min_mask_score": 0.0,
                    "min_valid_points_ratio": 0.1,
                    "voxel_size": 0.08,
                    "denoise_eps": 0.03,
                    "denoise_min_ratio": 0.2,
                    "do_statistical_outlier": False,
                    "do_denoise": True,
                    "max_raw_points": 0,
                    "exclude_classes": ["base", "wall", "floor"],
                }
            }
            path = work / "projection.yaml"
            path.write_text(yaml.safe_dump(cfg))
            self.command([alg / "project_masks.py", path], stage)
        elif stage == "track":
            common = [
                "--scene_ids",
                ",".join(self.cfg["scenes"]),
                "--num_workers",
                self.cfg["cpu_workers"],
            ]
            self.command(
                [
                    alg / "build_tracks.py",
                    "--data_source",
                    work / "projected/object_points",
                    "--desc_obj_rel_dir",
                    self.cfg["parsing_dir"],
                    "--save_root",
                    work / "tracks",
                    "--save_name",
                    "query_pairwise",
                    "--frame_stride",
                    str(self.cfg.get("tracking_frame_stride", 1)),
                    "--min_mask_score",
                    "0.3",
                    "--score_alpha",
                    "0.0",
                    "--combined_thresh",
                    "0.2",
                    "--voxel_down_sample",
                    "0.16",
                    "--post_merge_enabled",
                    "--post_merge_iou_thr",
                    "0.2",
                    *common,
                ],
                stage + "_query",
            )
            self.command(
                [
                    alg / "merge_tracks.py",
                    "--data_source",
                    work / "tracks/query_pairwise",
                    "--save_root",
                    work / "tracks",
                    "--save_name",
                    "query_union",
                    "--voxel_size",
                    "0.16",
                    "--containment_thr",
                    "0.5",
                    (
                        "--same_class_only"
                        if self.cfg.get("containment_same_class_only", True)
                        else "--ignore_class"
                    ),
                    *common,
                ],
                stage + "_containment",
            )
        elif stage == "geometry":
            self.command(
                ["-m", STAGE_MODULE + "geometry", "--workers", self.cfg["cpu_workers"]], stage
            )

    def model_stage(self, model, stage):
        rt = self.root / "runtime" / model
        out = rt / "outputs" / model
        if stage == "cvc":
            early_active = self.root / "logs/shared/stream_model_cvc_active.json"
            early_complete = self.root / "logs/shared/stream_model_cvc_complete.json"
            early_failure = self.root / "logs/shared/stream_model_cvc_failure.json"
            if early_active.exists() and os.environ.get("SPATIALAFFORD_STREAM_CVC_WORKER") != "1":
                while not early_complete.exists():
                    if early_failure.exists():
                        raise RuntimeError(f"Streaming model CVC failed; see {early_failure}")
                    time.sleep(5)
            batch = self.batch_size(model, "cvc_batch_size")
            self.gpu_stage(
                STAGE_MODULE + "cvc",
                "cvc_infer",
                model,
                extra=("--batch", str(batch)),
                vlm=True,
            )
            self.cpu_scenes(
                ["-m", STAGE_MODULE + "cvc_finalize", "--model", model],
                "cvc_finalize",
                model,
            )
        elif stage == "tcd":
            self.cpu_scenes(
                ["-m", STAGE_MODULE + "tcd", "--model", model],
                "tcd_strict",
                model,
                scene_arg="--scene",
            )
            # The selection module writes BASE/selection; keep each model's geometry input isolated.
            self.command(["-m", STAGE_MODULE + "tcd", "--model", model], "tcd_relax", model)
        elif stage in ("ground_initial", "ground_hro"):
            batch = self.batch_size(model, "grounding_batch_size")
            self.gpu_stage(
                STAGE_MODULE + "ground",
                stage,
                model,
                extra=("--batch", str(batch)) if batch is not None else (),
                vlm=True,
            )
            if model == "qwen":
                self.gpu_stage(STAGE_MODULE + "qwen_repair", stage + "_repair", model, vlm=True)
        elif stage in ("sam_initial", "sam_hro"):
            self.gpu_stage(STAGE_MODULE + "localize", stage, model, extra=("--stage", "sam"))
        elif stage in ("aggregate_initial", "aggregate_hro"):
            tcd, hro, _ = prediction_stages(out)
            initial = stage == "aggregate_initial"
            self.gpu_stage(
                STAGE_MODULE + "localize", stage, model,
                extra=("--stage", "aggregate", "--aggregation", "tcd" if initial else "hro"),
            )
            self.complete_empty(model, tcd if initial else hro)
        elif stage == "hro":
            args = [
                "-m",
                STAGE_MODULE + "hro",
                "--src_pick_dir",
                rt / "picks" / model,
                "--data_root",
                self.cfg["data_root"],
                "--track_data_source_dir",
                self.root / "tracks/query_union",
                "--desc_obj_rel_dir",
                self.cfg["parsing_dir"],
                "--scene_json_root",
                self.root / "scene_index",
                "--proj_dirname",
                PROJECTION_DIR,
                "--layout",
                "topframes_origin",
                "--use_frames",
                "20",
                "--lift_ratio_thr",
                "0.7",
                "--dbscan_eps",
                "0.02",
                "--dbscan_min_points",
                "10",
                "--num_select_per_result",
                "2",
                "--max_new_images",
                str(self.cfg.get("hro_max_new_images", 30)),
                "--min_visible_ratio",
                "0.01",
            ]
            for mode in ("group", "dbscan"):
                self.cpu_scenes([*args, "--aggregate_mode", mode], "hro_" + mode, model)
            self.command(
                ["-m", STAGE_MODULE + "hro_budget", "--model", model,
                 "--limit", str(self.cfg.get("hro_max_new_images", 30)), "--keep-extras"],
                "hro_cap",
                model,
            )
            atomic_json(self.root / "logs" / model / "hro_dbscan_complete.json", {"complete": True})
        elif stage == "rpr":
            self.gpu_stage(STAGE_MODULE + "localize", stage, model, extra=("--stage", "rpr"))
            self.complete_empty(model, prediction_stages(out)[2])
        elif stage == "evaluate":
            self.command(["-m", STAGE_MODULE + "evaluate", "--model", model], stage, model)

    def write_results(self):
        rows = [
            "# SpatialAfford results",
            "",
            "| Model | Stage | AP50 | AP25 | mIoU |",
            "|---|---|---:|---:|---:|",
        ]
        for model in self.cfg["models"]:
            path = self.root / "reports" / model / "metrics.json"
            if not path.exists():
                continue
            metrics = json.loads(path.read_text())
            keys = PREDICTION_STAGES if "rpr" in metrics else LEGACY_STAGES
            for key, stage in zip(keys, ("TCD", "HRO", "RPR")):
                value = metrics[key]
                rows.append(
                    f"| {model} | {stage} | {value['AP50']:.3f} | "
                    f"{value['AP25']:.3f} | {value['mIoU']:.3f} |"
                )
        (self.root / "RESULTS.md").write_text("\n".join(rows) + "\n")

    def run(self, stages):
        seed_everything(self.cfg["seed"])
        freeze_config(self.cfg)
        if self.cfg.get("local_runtime_dir"):
            local = Path(self.cfg["local_runtime_dir"])
            local.mkdir(parents=True, exist_ok=True)
            runtime = self.root / "runtime"
            if runtime.exists() or runtime.is_symlink():
                if runtime.resolve() != local.resolve():
                    raise ValueError(
                        "Existing runtime differs from local_runtime_dir; use a new run_dir"
                    )
            else:
                runtime.symlink_to(local, target_is_directory=True)
        # Workers read this exact effective configuration, including CLI overrides.
        import yaml

        effective = self.root / "effective.yaml"
        effective.write_text(yaml.safe_dump(self.cfg))
        self.env["SPATIALAFFORD_CONFIG"] = str(effective)
        self.cfg["config_path"] = str(effective)
        shared_stages = [
            stage for stage in stages if STAGES.index(stage) <= STAGES.index("geometry")
        ]
        model_stages = [
            stage for stage in stages if STAGES.index(stage) > STAGES.index("geometry")
        ]
        schedule = [(stage, None) for stage in shared_stages]
        schedule.extend(
            (stage, model) for model in self.cfg["models"] for stage in model_stages
        )
        for stage, model in schedule:
                control = self.root / "run_control.json"
                if model and control.exists():
                    allowed = json.loads(control.read_text())["allowed_models"]
                    if model not in allowed:
                        atomic_json(
                            self.root / "active_stage.json",
                            {"stage": "stopped_by_run_control", "before_model": model},
                        )
                        print("STOPPED_BY_RUN_CONTROL", model, flush=True)
                        return
                marker = self.root / "stages" / (f'{model or "shared"}_{stage}.json')
                if marker.exists():
                    print("STAGE_REUSED_WITHIN_RUN", model or "shared", stage, flush=True)
                    continue
                start = time.time()
                atomic_json(
                    self.root / "active_stage.json",
                    {"model": model, "stage": stage, "started_at": start},
                )
                print("STAGE_START", model or "shared", stage, flush=True)
                try:
                    result = self.model_stage(model, stage) if model else self.shared_stage(stage)
                except Exception as error:
                    atomic_json(
                        self.root / "failure.json",
                        {"model": model, "stage": stage, "error": str(error)},
                    )
                    raise
                atomic_json(
                    marker,
                    {
                        "complete": True,
                        "model": model,
                        "stage": stage,
                        "seconds": time.time() - start,
                        "result": result,
                    },
                )
                if stage == "evaluate":
                    self.write_results()
                print("STAGE_COMPLETE", model or "shared", stage, flush=True)
        atomic_json(
            self.root / "active_stage.json",
            {"stage": "requested_stages_complete", "stages": stages},
        )
