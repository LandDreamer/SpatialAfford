# SpatialAfford

**SpatialAfford: Unified Spatial Context Parsing for 3D Affordance Grounding**

**AAAI 2027** · [Paper](https://arxiv.org/pdf/2612.30950v1) · [中文说明](README.zh-CN.md)

SpatialAfford locates actionable parts in a 3D point cloud from natural language instructions, such as the handle needed to open the left door of a TV stand.

SpatialAfford performs zero-shot grounding using calibrated RGB-D images and a 3D point cloud. It groups object masks across views into 3D instances and uses spatial relations in the instruction to select relevant views. It then locates candidate parts, checks them from additional camera views, and refines their masks using rendered views.

## Quick start

### Installation

Use Linux with an NVIDIA GPU, Python 3.11, and Git. Run these commands in Bash from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
source scripts/activate-environment.sh
python scripts/check_environment.py
```

### Data and checkpoints

Use the [SceneFun3D downloader](https://scenefun3d.github.io/documentation/toolkit/data-downloader/) to save the laser scans and calibrated RGB-D sequences for all 30 validation scenes under `data/scenefun3d/val_set/<scene_id>/`. Follow the [evaluation instructions](https://scenefun3d.github.io/documentation/benchmarks/task2/#local-evaluation) to generate ground-truth files for all 445 queries in `data/scenefun3d/val_set_gt_affordance_grounding/`.

Place the checkpoints in `checkpoints/`. The default configuration uses SAM 3, SAM 2.1, and Qwen3-VL. You can replace Qwen3-VL with Molmo or Molmo2 while keeping both segmentation models.

| Config key | Download | Local file or directory |
| --- | --- | --- |
| `sam3` | [SAM 3](https://huggingface.co/facebook/sam3) | `sam3.pt` |
| `sam2` | [SAM 2.1 Large](https://docs.ultralytics.com/models/sam-2/) | `sam2.1_l.pt` |
| `qwen` | [Qwen3-VL-8B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking) | `Qwen3-VL-8B-Thinking/` |
| `molmo` | [Molmo-7B-D](https://huggingface.co/allenai/Molmo-7B-D-0924) | `Molmo-7B-D-0924/` |
| `molmo2` | [Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B) | `Molmo2-8B/` |

### Segmentation vocabulary

Both vocabularies for SAM 3 segmentation are included in the repository.

- **[Question vocabulary](assets/parsing/) (default)** uses object names extracted in advance from all queries in each scene. Duplicate names are removed, with no limit on the number of prompts.
- **[Scene vocabulary](assets/scene_object_vocab/)** is built independently of the queries. A vision-language model lists visible objects in each of 50 RGB frames sampled uniformly across a scene. Names are merged, deduplicated, and ranked by frequency. After filtering out names ending in the word `wall` or `floor`, SAM 3 uses up to 100 prompts per scene.

### Inference and evaluation

Run the full pipeline on all 30 SceneFun3D validation scenes (445 queries). The [default configuration](configs/default.yaml) uses Qwen3-VL-8B-Thinking, the question vocabulary, and seed `2026`. Set `gpus` to the GPU IDs available on your machine. The default list is 0–7.

```bash
python -m spatialafford.cli --config configs/default.yaml --run-dir runs/val
```

SAM 3 segments every fifth frame. SpatialAfford projects the masks into 3D, groups observations of the same object, and uses spatial relations in each query to select views. It saves and evaluates predictions at three stages.

| Stage | How the mask is produced | Output folder |
| --- | --- | --- |
| TCD · Coarse discovery | Use up to 20 views per query to locate candidate parts and project their masks into 3D. | `tcd/` |
| HRO · Re-observation | Check each candidate in up to 2 additional camera views, with a limit of 30 new views per query. | `hro/` |
| RPR · Projection refinement | Render views around the verified regions and refine the masks with SAM. | `rpr/` |

**Changing the configuration**

- To use the scene vocabulary, replace `configs/default.yaml` with [`configs/scene_vocabulary.yaml`](configs/scene_vocabulary.yaml).
- Append `--models molmo` or `--models molmo2` to switch models. With `--models qwen,molmo,molmo2`, the models share preprocessing and run in sequence.
- Choose a new `--run-dir` when changing the configuration. To resume an interrupted run, repeat the same command. Completed stages are skipped.

**Running inference and evaluation separately**

If ground-truth masks are not yet available, stop after RPR. Once the annotations are in the configured `gt_dir`, run the second command to evaluate the saved predictions. The saved configuration preserves the model, scene, and GPU selections.

```bash
python -m spatialafford.cli --config configs/default.yaml --run-dir runs/val --to-stage rpr
python -m spatialafford.cli --config runs/val/effective.yaml --stage evaluate
```

**Reading the evaluation**

Open `runs/val/RESULTS.md` to compare models and stages. AP50 and AP25 measure average precision at 3D IoU thresholds of 0.50 and 0.25. For mIoU, the evaluator uses the highest-confidence mask per query, or an empty mask if no score reaches 0.1. It then averages point-wise IoU across queries. Use the RPR row for final performance.

To inspect a query, replace `<model>` with `qwen`, `molmo`, or `molmo2`. Paths below are relative to `runs/val/`.

- `reports/<model>/metrics.json` contains stage metrics and per-query IoU. Look up `<scene_id>_<desc_id>` under `rpr.per_query_IoU`.
- `runtime/<model>/outputs/<model>/rpr/<scene_id>_<desc_id>.txt` lists the relative mask path and confidence. The mask uses [run-length encoding](evaluation/eval/affordance_grounding/eval_utils/rle.py) in the original point order. Replace `rpr/` with `tcd/` or `hro/` to compare earlier predictions.

## Acknowledgements

We thank [SceneFun3D](https://scenefun3d.github.io/) for the dataset and [evaluation toolkit](https://github.com/SceneFun3D/scenefun3d). We also thank the teams behind [Segment Anything](https://github.com/facebookresearch/segment-anything), [SAM 2](https://github.com/facebookresearch/sam2), [SAM 3](https://github.com/facebookresearch/sam3), and [Ultralytics](https://github.com/ultralytics/ultralytics) for the segmentation tools, and [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Molmo](https://github.com/allenai/molmo), and [Molmo2](https://github.com/allenai/molmo2) for the vision-language models.

## License

SpatialAfford's original code is released under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for third-party code and data licenses and attribution.
