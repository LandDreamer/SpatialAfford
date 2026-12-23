import ast
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for directory in [
    "spatialafford/algorithms",
    "spatialafford/algorithms/tracking",
    "spatialafford/algorithms/selection",
    "spatialafford/algorithms/grounding",
    "spatialafford/algorithms/refinement",
]:
    sys.path.insert(0, str(ROOT / directory))
os.environ.setdefault("SPATIALAFFORD_CONFIG", str(ROOT / "configs/default.yaml"))


def function_from_source(path, name, namespace=None):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = namespace or {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


class PipelineContracts(unittest.TestCase):
    def test_projection_discovery_and_hro_cleanup(self):
        from spatialafford.io import PROJECTION_DIR
        from spatialafford.stages.hro_budget import cap_hro_frames

        source = ROOT / "spatialafford/algorithms/grounding/aggregation_base.py"
        ns = {"Path": Path, "re": re}
        function_from_source(source, "_parse_rank_from_frame_key", ns)
        discover = function_from_source(source, "_discover_proj_units", ns)
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory) / "123"
            query = scene / "a_handle"
            frames, units = [], []
            for rank in (1, 21, 22):
                name = f"rank_{rank:02d}_vid_v_t_{rank}"
                unit = query / PROJECTION_DIR / name
                unit.mkdir(parents=True)
                (unit / "projected_candidates.json").write_text("{}")
                units.append(unit)
                frames.append(dict(rank=rank, video_id="v", frame_id=str(rank),
                                   saved_image=str(query / (name + ".jpg")),
                                   is_appended_frame=rank > 20))
            (scene / "summary.json").write_text(json.dumps({
                "rows": [{"desc_id": "a", "rows": frames}]
            }))
            self.assertEqual(discover(query, PROJECTION_DIR, "topframes_origin"), units)
            cap_hro_frames(directory, limit=1)
            self.assertEqual(discover(query, PROJECTION_DIR, "topframes_origin"), units[:2])
            self.assertTrue((query / "diagnostics/budget_extras" / units[2].name).is_dir())

    def test_prediction_layout_and_summary(self):
        from unittest.mock import patch
        from spatialafford.io import prediction_stages
        from spatialafford.pipeline import Pipeline

        for names in [("tcd", "hro", "rpr"), ("tcd_seed", "seed", "final")]:
            with self.subTest(names=names), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rt = root / "runtime/qwen"
                out = rt / "outputs/qwen"
                out.mkdir(parents=True)
                if names[0] == "tcd_seed":
                    (out / "seed").mkdir()
                self.assertEqual(prediction_stages(out), names)
                (rt / "manifest.json").write_text(json.dumps({
                    "queries": [{"scene": "1", "desc_id": "a"}]
                }))
                pipe = Pipeline({"run_dir": tmp, "config_path": "unused", "models": ["qwen"]})
                with patch.object(pipe, "gpu_stage") as launch:
                    for i, stage in enumerate(("aggregate_initial", "aggregate_hro", "rpr")):
                        pipe.model_stage("qwen", stage)
                        if i < 2:
                            self.assertEqual(launch.call_args.kwargs["extra"][-1], ("tcd", "hro")[i])
                        self.assertTrue((out / names[i] / "1_a.txt").is_file())
                report = root / "reports/qwen"
                report.mkdir(parents=True)
                scores = {name: dict(AP50=i, AP25=i, mIoU=i) for i, name in enumerate(names)}
                (report / "metrics.json").write_text(json.dumps(scores))
                pipe.write_results()
                summary = (root / "RESULTS.md").read_text()
                for i, label in enumerate(("TCD", "HRO", "RPR")):
                    self.assertIn(f"| qwen | {label} | {i:.3f} |", summary)

    def test_only_object_prompts(self):
        from spatialafford.index import object_prompts

        rows = [
            {
                "main_object": ["Cabinet"],
                "locator_object": ["TV"],
                "affordances": ["handle", "knob"],
                "relations": [{"subject": "cabinet", "objects": ["table"]}],
            }
        ]
        self.assertEqual(object_prompts(rows), ["cabinet", "tv", "table"])

    def test_scene_question_vocabulary_collects_all_scene_queries(self):
        from spatialafford.index import segmentation_prompts

        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "101.json").write_text(
                json.dumps(
                    [
                        {
                            "desc_id": "a",
                            "main_object": ["Cabinet"],
                            "objects": ["cabinet"],
                            "locator_object": ["TV"],
                            "affordances": ["knob"],
                            "relations": [{"subject": "cabinet", "objects": ["table"]}],
                        },
                        {
                            "desc_id": "b",
                            "main_object": ["Door"],
                            "objects": ["TV"],
                            "on_object": ["shelf"],
                            "affordances": ["handle"],
                        },
                    ]
                )
            )
            (Path(directory) / "102.json").write_text(
                json.dumps([{"desc_id": "c", "objects": ["sofa"]}])
            )
            cfg = {
                "parsing_dir": directory,
                "scenes": ["101"],
                "scene_object_vocab_dir": "ignored",
                "presegment": {"vocabulary_mode": "scene_questions", "max_prompts": 0},
            }
            expected = ["cabinet", "tv", "table", "door", "shelf"]
            self.assertEqual(segmentation_prompts(cfg, "101"), expected)
            self.assertEqual(segmentation_prompts(cfg, "102"), ["sofa"])
            self.assertNotIn("sofa", segmentation_prompts(cfg, "101"))
            self.assertNotIn("knob", segmentation_prompts(cfg, "101"))
            self.assertNotIn("handle", segmentation_prompts(cfg, "101"))

    def test_scene_question_vocabulary_remains_local(self):
        from spatialafford.index import segmentation_prompts

        with tempfile.TemporaryDirectory() as directory:
            for scene, name in [("101", "cabinet"), ("102", "door")]:
                (Path(directory) / (scene + ".json")).write_text(
                    json.dumps([{"desc_id": scene, "objects": [name]}])
                )
            cfg = {"parsing_dir": directory, "presegment": {"vocabulary_mode": "scene_questions"}}
            self.assertEqual(segmentation_prompts(cfg, "101"), ["cabinet"])
            self.assertEqual(segmentation_prompts(cfg, "102"), ["door"])

    def test_full_rgb_views_preserve_observed_track_statistics(self):
        from types import SimpleNamespace
        from spatialafford.view_candidates import extend_track_views

        source = (
            ROOT
            / "spatialafford/algorithms/selection/cvc.py"
        )
        project = function_from_source(source, "_project_world_points", {"np": np})
        base = SimpleNamespace(
            _project_world_points=project,
            _img_size=lambda _: (20, 20),
            _compute_projected_visible_ratio=lambda *_: 1.0,
        )
        points = np.array(
            [[-0.2, -0.2, 2.0], [0.2, -0.2, 2.0], [-0.2, 0.2, 2.0], [0.2, 0.2, 2.0]], np.float32
        )
        info = {
            "image_path": "frame.jpg",
            "pose": np.eye(4).tolist(),
            "intrinsic": [[10, 0, 10], [0, 10, 10], [0, 0, 1]],
        }
        behind = {**info, "pose": np.eye(4).tolist()}
        behind["pose"][2][3] = 10
        frames = {"v": {"0": info, "1": info, "5": info, "6": behind}}
        observed = [
            {
                "video_id": "v",
                "frame_id": str(i),
                "bbox": [9, 9, 11, 11],
                "mask_score": 0.9,
                "prompt_name": "door",
            }
            for i in [0, 5]
        ]
        track = {
            "merged_id": "door-track",
            "instances_in_track": observed,
            "track_points": points,
            "track_len": 2,
            "name_counter": {"door": 2},
            "max_main_obj_conf": 0.9,
        }
        expanded = extend_track_views([track], frames, base)[0]
        self.assertEqual({r["frame_id"] for r in expanded["instances_in_track"]}, {"0", "1", "5"})
        self.assertEqual(expanded["track_len"], 2)
        self.assertEqual(expanded["name_counter"], {"door": 2})
        self.assertEqual(expanded["max_main_obj_conf"], 0.9)
        self.assertEqual(len(track["instances_in_track"]), 2)
        projected = next(r for r in expanded["instances_in_track"] if r["frame_id"] == "1")
        self.assertFalse(projected["segmentation_available"])
        self.assertEqual(projected["mask_score"], 0.0)

    def test_projected_view_bbox_uses_only_in_image_points(self):
        from types import SimpleNamespace
        from spatialafford.view_candidates import extend_track_views

        source = (
            ROOT
            / "spatialafford/algorithms/selection/cvc.py"
        )
        project = function_from_source(source, "_project_world_points", {"np": np})
        base = SimpleNamespace(
            _project_world_points=project,
            _img_size=lambda _: (20, 20),
            _compute_projected_visible_ratio=lambda *_: 1.0,
        )
        points = np.array([[-0.2, -0.2, 2.0], [0.2, 0.2, 2.0], [100.0, 100.0, 2.0]], np.float32)
        frame = {
            "image_path": "frame.jpg",
            "pose": np.eye(4).tolist(),
            "intrinsic": [[10, 0, 10], [0, 10, 10], [0, 0, 1]],
        }
        track = {
            "instances_in_track": [],
            "track_points": points,
            "track_len": 1,
            "name_counter": {"door": 1},
            "max_main_obj_conf": 0.9,
        }
        projected = extend_track_views([track], {"v": {"1": frame}}, base)[0]["instances_in_track"][
            0
        ]
        self.assertEqual(projected["bbox"], [9.0, 9.0, 11.0, 11.0])

    def test_cvc_and_tcd_can_select_an_unsegmented_rgb_frame(self):
        from spatialafford.stages.common import module
        from spatialafford.view_candidates import install_full_view_tracks

        td = module(
            ROOT
            / "spatialafford/algorithms/selection/tcd.py",
            "full_view_test_tcd",
        )
        install_full_view_tracks(td.base)
        points = np.array(
            [[-0.2, -0.2, 2.0], [0.2, -0.2, 2.0], [-0.2, 0.2, 2.0], [0.2, 0.2, 2.0]], np.float32
        )
        with tempfile.TemporaryDirectory() as directory:
            from PIL import Image

            p = Path(directory) / "rgb.jpg"
            Image.new("RGB", (20, 20)).save(p)
            center = {
                "image_path": str(p),
                "pose": np.eye(4).tolist(),
                "intrinsic": [[10, 0, 10], [0, 10, 10], [0, 0, 1]],
            }
            edge = {**center, "pose": np.eye(4).tolist()}
            edge["pose"][0][3] = 1.8
            frames = {"v": {"0": edge, "1": center, "5": edge}}
            observations = [
                {
                    "video_id": "v",
                    "frame_id": str(i),
                    "bbox": [0, 0, 2, 2],
                    "prompt_name": "door",
                    "mask_score": 0.9,
                }
                for i in [0, 5]
            ]
            data = {
                "videos_info": frames,
                "track_instances_dict": {
                    "door-track": {"points": points, "matched_objs": observations}
                },
            }
            tracks = td.base._build_all_tracks(data)
            rel = {"main_object": ["door"], "locator_object": [], "relations": []}
            cvc = td.base.find_topk_track_frames(
                tracks=tracks,
                frames=frames,
                desc_rel=rel,
                topk=100,
                max_tracks=0,
                use_locator_relations=False,
                min_matched_ratio=0.2,
                min_main_obj_conf=0.5,
            )
            self.assertEqual(cvc["rows"][0]["frame_id"], "1")
            resolved = [
                {"track": tracks[0], "track_idx": 0, "seed": {"rank": 1, "matched_object": "door"}}
            ]
            candidates = td._build_desc_frame_candidates(
                "scene", resolved, frames, rel, points, points, 0, 0, 0.05, 0.05
            )
            self.assertIn("1", {row["frame_id"] for row in candidates})

    def test_stride5_masks_are_not_subsampled_twice(self):
        from types import SimpleNamespace
        from spatialafford.config import load_config

        source = ROOT / "spatialafford/algorithms/tracking/project_masks.py"
        find = function_from_source(source, "_find_npz", {"Path": Path})
        ns = {
            "Path": Path,
            "np": np,
            "tqdm": lambda items, **_: items,
            "_find_npz": find,
            "_objs_from_npz": lambda path, info, cfg: [{"frame_id": info["frame_id"]}],
        }
        infer = function_from_source(source, "_infer_one_video", ns)

        class Dataset:
            scene_id = "scene"
            videos_info = {"v": {str(i): {"image_path": f"v_{i}.jpg"} for i in range(11)}}

            def get_video_frames_ids(self, video):
                return list(self.videos_info[video])

            def get_item_in_video(self, video, index):
                return {"frame_id": str(index), "pose": None}

        with tempfile.TemporaryDirectory() as directory:
            frames = Path(directory) / "scene/frames"
            frames.mkdir(parents=True)
            for i in [0, 5, 10]:
                (frames / f"v_{i}.npz").touch()
            objects = infer(Dataset(), "v", 1, directory, SimpleNamespace())
        self.assertEqual([row[0]["frame_id"] for row in objects], ["0", "5", "10"])
        cfg = load_config(ROOT / "configs/default.yaml")
        self.assertEqual(cfg["frame_stride"], 5)
        self.assertEqual(cfg["tracking_frame_stride"], 1)
        self.assertFalse(cfg["select_all_rgb_frames"])

    def test_containment_preserves_categories_in_main_profile(self):
        from types import SimpleNamespace
        from spatialafford.config import load_config

        f = function_from_source(
            ROOT / "spatialafford/algorithms/tracking/merge_tracks.py",
            "_can_merge",
        )
        large = {"object_class": "tv stand", "voxels": set(range(20))}
        small = {"object_class": "game controller", "voxels": set(range(10))}
        args = SimpleNamespace(same_class_only=True, min_overlap_voxels=10, containment_thr=0.5)
        self.assertFalse(f(large, small, args)[0])
        args.same_class_only = False
        self.assertTrue(f(large, small, args)[0])
        self.assertTrue(load_config(ROOT / "configs/default.yaml")["containment_same_class_only"])
        self.assertTrue(load_config(ROOT / "configs/default.yaml")["containment_same_class_only"])

    def test_full_visibility_precedes_partial_and_does_not_force_fill(self):
        from spatialafford.stages.tcd_selection import extend_views

        full = {
            "video_id": "1",
            "frame_id": "1",
            "main_obj_fully_visible": True,
            "visible_point_count": 2,
            "projected_visible_ratio": 0.1,
            "global_visible_point_indices": np.array([1, 2]),
        }
        partial = {
            "video_id": "1",
            "frame_id": "2",
            "main_obj_fully_visible": False,
            "visible_point_count": 100,
            "projected_visible_ratio": 0.9,
            "global_visible_point_indices": np.arange(100),
        }
        selected, counts = extend_views(None, [], [partial, full])
        self.assertEqual([r["frame_id"] for r in selected], ["1", "2"])
        self.assertEqual(len(selected), 2)
        self.assertEqual(counts, {"spatial_relaxed_full": 1, "spatial_relaxed_partial": 1})

    def test_fixed_views_survive_overlap_relaxation(self):
        from spatialafford.stages.tcd_selection import extend_views

        candidates = [
            {
                "video_id": "1",
                "frame_id": str(i),
                "main_obj_fully_visible": True,
                "visible_point_count": 2,
                "projected_visible_ratio": 1.0,
                "global_visible_point_indices": np.array([1, 2]),
            }
            for i in (1, 2)
        ]
        selected, _ = extend_views(None, [candidates[0]], candidates)
        self.assertEqual([r["frame_id"] for r in selected], ["1", "2"])
        self.assertEqual(selected[1]["relaxed_overlap_threshold"], 1.0)

    def test_valid_track_index_zero_is_retained(self):
        f = function_from_source(
            ROOT
            / "spatialafford/algorithms/selection/tcd.py",
            "_build_track_seed_rows",
        )
        result = f({"picked": [{"rank": 1, "track_idx": 0, "merged_id": "track-zero"}]})
        self.assertEqual(result[0]["track_idx"], 0)

    def test_molmo2_point_coordinates(self):
        f = function_from_source(
            ROOT / "spatialafford/stages/localize.py", "molmo2_normalize", {"re": re}
        )
        value = f('<points coords="1:1,500,250;2,300,100"/>')
        self.assertIn('x1="50.0" y1="25.0"', value)
        self.assertIn('x2="30.0" y2="10.0"', value)
        self.assertEqual(f('<points x="50" y="25"/>'), '<points x="50" y="25"/>')

    def test_rpr_seed_confidence_fallback(self):
        source = ROOT / "spatialafford/algorithms/refinement/rpr.py"
        aggregate = function_from_source(source, "_aggregate_predictions", {"np": np})
        finalize = function_from_source(source, "_finalize_prediction")
        seed_idx = np.array([0, 1])
        for votes, views, keep_seed, expected_mask, expected_conf in [
            ([0, 0, 0], 0, True, [1, 1, 0], 0.85),
            ([0, 0, 1], 2, True, [1, 1, 0], 0.85),
            ([1, 0, 0], 2, True, [1, 1, 0], 0.5),
            ([0, 0, 3], 4, True, [1, 1, 1], 0.75),
            ([0, 0, 3], 4, False, [0, 0, 1], 0.75),
        ]:
            with self.subTest(votes=votes, views=views, keep_seed=keep_seed):
                mask, scores, _ = aggregate(votes, views, "voting", 0.7)
                mask, conf = finalize(mask, scores, seed_idx, 0.85, keep_seed)
                np.testing.assert_array_equal(mask, expected_mask)
                self.assertAlmostEqual(conf, expected_conf)

    def test_fresh_npz_roundtrip(self):
        from spatialafford.presegment import atomic_npz

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "mask.npz"
            atomic_npz(
                p,
                scores=np.array([0.8]),
                prompt_names=np.array(["cabinet"]),
                image_rgb_sha256="rgb-sha",
            )
            with np.load(p) as data:
                self.assertEqual(str(data["image_rgb_sha256"]), "rgb-sha")
                self.assertEqual(data["prompt_names"].tolist(), ["cabinet"])

    def test_run_config_rejects_changes(self):
        from spatialafford.config import freeze_config

        with tempfile.TemporaryDirectory() as directory:
            cfg = {"run_dir": directory, "gpus": [0], "scenes": ["scene"], "models": ["qwen"]}
            freeze_config(cfg)
            with self.assertRaises(ValueError):
                freeze_config({**cfg, "models": ["molmo"]})

    def test_sam31_prompt_frame_is_not_erased_by_empty_propagation(self):
        from spatialafford.segmentation.sam31 import _run_prompt

        initial = {"out_binary_masks": np.ones((1, 2, 2), bool), "out_probs": np.array([0.95])}
        propagated = {"out_binary_masks": np.zeros((0, 2, 2), bool), "out_probs": np.array([])}

        class Predictor:
            def handle_request(self, request):
                if request["type"] == "start_session":
                    return {"session_id": "test"}
                if request["type"] == "add_prompt":
                    return {"outputs": initial}
                return {}

            def handle_stream_request(self, request):
                yield {"frame_index": 0, "outputs": propagated}
                yield {"frame_index": 1, "outputs": propagated}

        result = _run_prompt(Predictor(), Path("."), "door")
        self.assertIs(result[0], initial)
        self.assertIs(result[1], propagated)

    def test_sam31_confidence_gates_are_independent(self):
        from types import SimpleNamespace
        from spatialafford.segmentation.sam31 import configure_confidence_thresholds

        predictor = SimpleNamespace(model=SimpleNamespace())
        configure_confidence_thresholds(predictor, {"confidence": 0.1})
        self.assertEqual(predictor.default_output_prob_thresh, 0.1)
        self.assertEqual(predictor.model.score_threshold_detection, 0.4)
        self.assertEqual(predictor.model.new_det_thresh, 0.65)
        configure_confidence_thresholds(
            predictor,
            {"confidence": 0.2, "detection_confidence": 0.5, "new_detection_confidence": 0.7},
        )
        self.assertEqual(predictor.model.score_threshold_detection, 0.5)
        self.assertEqual(predictor.model.new_det_thresh, 0.7)
        with self.assertRaises(ValueError):
            configure_confidence_thresholds(predictor, {"confidence": 1.1})

    def test_original_scenefun3d_vocabulary_policy(self):
        from spatialafford.index import segmentation_prompts

        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "scene.json").write_text(
                json.dumps(
                    {
                        "objects_union": ["door", "Door", "wall", "floor", "CD", "door handle"],
                        "object_counts": {"door": 2},
                    }
                )
            )
            cfg = {
                "scene_object_vocab_dir": directory,
                "presegment": {"max_prompts": 100, "min_count": 1},
            }
            self.assertEqual(segmentation_prompts(cfg, "scene"), ["door", "CD", "door handle"])

    def test_ultralytics_joint_prompts_preserve_class_mapping(self):
        import torch
        from types import SimpleNamespace
        from PIL import Image
        from spatialafford.segmentation.sam3_ultralytics import _infer_one

        calls = []

        class Predictor:
            def set_image(self, image):
                self.image = image

            def __call__(self, text):
                calls.append(text)
                return [
                    SimpleNamespace(
                        masks=SimpleNamespace(data=torch.ones((2, 3, 3))),
                        boxes=SimpleNamespace(
                            xyxy=torch.tensor([[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 2.0, 2.0]]),
                            conf=torch.tensor([0.11, 0.94]),
                            cls=torch.tensor([1.0, 0.0]),
                        ),
                    )
                ]

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "image.jpg"
            Image.new("RGB", (3, 3)).save(p)
            result = _infer_one(str(p), Predictor(), ["door", "cabinet"], 1.0)
        self.assertEqual(calls, [["door", "cabinet"]])
        self.assertEqual(result["prompt_ids"].tolist(), [1, 0])
        self.assertEqual((result["proc_width"], result["proc_height"]), (3, 3))

    def test_sam31_tracker_consolidates_pending_conditioning(self):
        from spatialafford.segmentation.sam31 import _ensure_tracker_conditioning
        from types import SimpleNamespace

        class Tracker:
            calls = 0

            def propagate_in_video_preflight(self, state, run_mem_encoder=True):
                self.calls += 1
                state["output_dict"]["cond_frame_outputs"].update(state["pending"])

            def propagate_in_video(self, state, *args, **kwargs):
                if not state["output_dict"]["cond_frame_outputs"]:
                    raise RuntimeError("No points are provided; please add points first")
                yield state["output_dict"]["cond_frame_outputs"][0]

        tracker = Tracker()
        _ensure_tracker_conditioning(SimpleNamespace(model=SimpleNamespace(tracker=tracker)))
        state = {
            "obj_ids": [1],
            "output_dict": {"cond_frame_outputs": {}},
            "pending": {0: "actual prompt mask"},
        }
        self.assertEqual(list(tracker.propagate_in_video(state)), ["actual prompt mask"])
        self.assertEqual(list(tracker.propagate_in_video(state)), ["actual prompt mask"])
        self.assertEqual(tracker.calls, 1)

    def test_removing_one_object_preserves_other_prompt_mask(self):
        from spatialafford.segmentation.sam31 import _restore_condition_frame
        from types import SimpleNamespace

        mask = object()
        state = {
            "mask_inputs_per_obj": {1: {7: "actual mask input"}},
            "point_inputs_per_obj": {1: {}},
            "output_dict": {"cond_frame_outputs": {}, "non_cond_frame_outputs": {7: mask}},
            "consolidated_frame_inds": {"cond_frame_outputs": set(), "non_cond_frame_outputs": {7}},
            "output_dict_per_obj": {
                1: {"cond_frame_outputs": {}, "non_cond_frame_outputs": {7: mask}}
            },
        }
        tracker = SimpleNamespace(propagate_in_video_preflight=lambda *args, **kwargs: None)
        self.assertTrue(_restore_condition_frame(tracker, state))
        self.assertIs(state["output_dict"]["cond_frame_outputs"][7], mask)
        self.assertIs(state["output_dict_per_obj"][1]["cond_frame_outputs"][7], mask)
        self.assertEqual(state["consolidated_frame_inds"]["cond_frame_outputs"], {7})
        self.assertEqual(state["first_ann_frame_idx"], 7)


if __name__ == "__main__":
    unittest.main()
