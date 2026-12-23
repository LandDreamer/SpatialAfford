# SpatialAfford

**SpatialAfford: Unified Spatial Context Parsing for 3D Affordance Grounding**

**AAAI 2027** · [论文](https://arxiv.org/pdf/2612.30950v1) · [English](README.md)

SpatialAfford 根据自然语言指令在三维点云中定位可操作的部位，例如打开电视柜左侧柜门时需要拉动的把手。

SpatialAfford 使用标定的 RGB-D 图像和三维点云进行零样本定位。它先将不同视角下的物体分割合并成三维实例，再根据指令中的空间关系选择视角。得到初步的部件掩码后，模型会从其他实拍视角重新观察候选区域，并用渲染视角细化掩码。

## 快速开始

### 安装

需要 Linux、NVIDIA GPU、Python 3.11 和 Git。在仓库根目录用 Bash 执行以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
source scripts/activate-environment.sh
python scripts/check_environment.py
```

### 数据与权重

使用 [SceneFun3D 下载工具](https://scenefun3d.github.io/documentation/toolkit/data-downloader/) 获取验证集全部 30 个场景的激光点云和带标定信息的 RGB-D 序列，放入 `data/scenefun3d/val_set/<scene_id>/`。按[官方评测说明](https://scenefun3d.github.io/documentation/benchmarks/task2/#local-evaluation) 生成 445 条指令的标注文件，放入 `data/scenefun3d/val_set_gt_affordance_grounding/`。

将模型放入 `checkpoints/`。默认配置需要 SAM 3、SAM 2.1 和 Qwen3-VL。使用 Molmo 或 Molmo2 时，只需替换视觉语言模型，两个分割模型保持不变。

| 配置键 | 下载入口 | 本地文件或目录 |
| --- | --- | --- |
| `sam3` | [SAM 3](https://huggingface.co/facebook/sam3) | `sam3.pt` |
| `sam2` | [SAM 2.1 Large](https://docs.ultralytics.com/models/sam-2/) | `sam2.1_l.pt` |
| `qwen` | [Qwen3-VL-8B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking) | `Qwen3-VL-8B-Thinking/` |
| `molmo` | [Molmo-7B-D](https://huggingface.co/allenai/Molmo-7B-D-0924) | `Molmo-7B-D-0924/` |
| `molmo2` | [Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B) | `Molmo2-8B/` |

### 分割词表

仓库提供两种用于 SAM 3 预分割的词表，无需重新生成。

- **[问题词表](assets/parsing/)（默认）** 从同一场景的全部问题中预先提取物体名称，合并去重后使用，不限制数量。
- **[场景词表](assets/scene_object_vocab/)** 独立于问题构建。视觉语言模型从每个场景均匀采样的 50 帧 RGB 图像中逐帧列出可见物体。物体名称合并去重后按出现频次排序，过滤掉以 `wall` 或 `floor` 为末词的名称，每个场景最多取 100 个作为提示词。

### 推理与评测

以下命令在 SceneFun3D 完整验证集（30 个场景、445 条指令）上运行预处理、推理和评测。[默认配置](configs/default.yaml) 使用 Qwen3-VL-8B-Thinking、问题词表和随机种子 `2026`。运行前请按实际设备调整 `gpus`，默认值为 GPU 0–7。

```bash
python -m spatialafford.cli --config configs/default.yaml --run-dir runs/val
```

SAM 3 每隔 5 帧执行一次分割。SpatialAfford 将掩码投影到三维空间，把不同视角下的同一物体合并成三维实例，再根据指令中的空间关系选择视角。以下三个阶段都会保存预测并参与评测。

| 阶段 | 处理方式 | 输出目录 |
| --- | --- | --- |
| TCD · 初次定位 | 每条指令最多选择 20 个视角，定位候选部位并将掩码投影到三维空间。 | `tcd/` |
| HRO · 重新观测 | 每个候选区域最多补充 2 个实拍视角进行验证，每条指令最多新增 30 个视角。 | `hro/` |
| RPR · 投影精修 | 围绕验证后的区域渲染新视角，使用 SAM 细化掩码。 | `rpr/` |

**调整运行配置**

- 使用场景词表时，将 `configs/default.yaml` 替换为 [`configs/scene_vocabulary.yaml`](configs/scene_vocabulary.yaml)。
- 切换模型时，在命令末尾添加 `--models molmo` 或 `--models molmo2`。使用 `--models qwen,molmo,molmo2` 可共享预处理结果，依次评测三个模型。
- 更改配置时，请为 `--run-dir` 指定新目录。若运行中断，重新执行原命令即可跳过已完成的阶段。

**分开运行推理和评测**

如果暂时没有真实标注，可先执行第一条命令，完成推理并保存 RPR 掩码。将标注文件放入配置指定的 `gt_dir` 后，再执行第二条命令。评测会读取已保存的配置和预测，沿用推理时的模型、场景和 GPU 设置。

```bash
python -m spatialafford.cli --config configs/default.yaml --run-dir runs/val --to-stage rpr
python -m spatialafford.cli --config runs/val/effective.yaml --stage evaluate
```

**查看评测指标与预测掩码**

打开 `runs/val/RESULTS.md` 可对比各模型在三个阶段的表现。AP50 和 AP25 分别表示三维 IoU 阈值为 0.50 和 0.25 时的平均精度。计算 mIoU 时，评测器取每条指令置信度最高的掩码，若没有置信度达到 0.1 的预测则使用空掩码，再将各条指令的点级 IoU 取平均。最终性能看 RPR 行。

查看单条指令时，将 `<model>` 替换为 `qwen`、`molmo` 或 `molmo2`。以下路径均相对于 `runs/val/`。

- `reports/<model>/metrics.json` 保存各阶段的指标。在 `rpr.per_query_IoU` 下按 `<scene_id>_<desc_id>` 查找该指令的最终 IoU。
- `runtime/<model>/outputs/<model>/rpr/<scene_id>_<desc_id>.txt` 记录掩码的相对路径和置信度。掩码按原始点云顺序使用[游程编码](evaluation/eval/affordance_grounding/eval_utils/rle.py)保存。将 `rpr/` 换成 `tcd/` 或 `hro/` 即可对比前两个阶段的预测。

## 致谢

感谢 [SceneFun3D](https://scenefun3d.github.io/) 提供数据集和[评测工具](https://github.com/SceneFun3D/scenefun3d)。感谢 [Segment Anything](https://github.com/facebookresearch/segment-anything)、[SAM 2](https://github.com/facebookresearch/sam2)、[SAM 3](https://github.com/facebookresearch/sam3) 和 [Ultralytics](https://github.com/ultralytics/ultralytics) 团队提供分割工具，以及 [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)、[Molmo](https://github.com/allenai/molmo) 和 [Molmo2](https://github.com/allenai/molmo2) 团队提供视觉语言模型。

## 许可证

SpatialAfford 的原创代码采用 [MIT 许可证](LICENSE)。第三方代码和数据的许可及署名信息见 [NOTICE.md](NOTICE.md)。
