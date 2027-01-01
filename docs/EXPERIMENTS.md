# 留出集评测协议

[结果表](HELDOUT_EVALUATION_V2.md)比较 1、2、4、10 步学生的原始与融合路径。每个学生使用自己的第 4,000 轮非 EMA 权重，时间步与训练一致。每种设置生成 32 条提示词 × 2 个种子，共 64 段视频。四种步数、两条路径合计 512 段。教师参考组另生成 64 段。

## 1. 输入和计时

完成[模型导出](STEP_ABLATION.md)并核对[留出划分](DATA.md)。激活[运行环境](ENVIRONMENT.md)，准备一张空闲的 H100。默认控制器使用设备 0，依次启动八个独立进程。每个进程先加载模型，再用一条开发提示词预热。随后的 64 次请求均包含新提示词编码、DiT、VAE 和 MP4 写出，两端同步 GPU。

```bash
python tools/run_heldout_comparison.py
python tools/run_heldout_comparison.py --execute
```

首次执行要求 `runs/heldout-eval-v2/` 尚不存在。程序将源码指纹、生成顺序、视频摘要和计时写入该目录。下文使用默认目录。两条路径仅改变推理算子，批量均为 1，视频均为 77 帧、832 × 448、16 fps。

## 2. 评分资产和本地清单

评分需要 PyAV、NumPy、OpenCV、Pillow、SciPy、PyTorch、Transformers、NVML Python 绑定、IQA-PyTorch 0.1.14.1 和 pytorch-fid 0.3.0。准备 [CLIP ViT-B/32](SOURCES.md) 至 `artifacts/evaluation/clip-vit-base-patch32/`，将 MUSIQ-SPAQ 和 Inception 权重放入对应模型缓存。教师分布评测另需能返回 400 维特征的 Kinetics-400 I3D TorchScript 文件。

评分脚本读取本地文件摘要，以校验运行期间源码和模型的一致性。生成完成后、评分开始前，按本次运行的实际文件创建清单。以下示例使用相对路径，将已核对来源的 I3D 文件放在 `artifacts/evaluation/i3d.pt`。如需绑定额外的本地评分实现或权重，可将其加入 `quality`。已有清单会阻止重复写入。

```python
from pathlib import Path
import hashlib
import json

out = Path("runs/heldout-eval-v2")
assert (out / "generation-complete.json").is_file()
indices = [i * 76 // 15 for i in range(16)]
quality = [Path("tools/score_heldout_comparison.py"), Path("tools/report_heldout_comparison.py")]
teacher = [Path("tools/evaluate_teacher_reference.py"), Path("tools/score_teacher_distribution.py"),
           Path("tools/check_distribution_models.py"), Path("configs/infer/heldout_ablation.json")]
fidelity = Path("tools/score_acceleration_fidelity.py")
i3d = Path("artifacts/evaluation/i3d.pt")

def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()

records = {
    "quality-implementation-lock.json": {"files": {str(p): digest(p) for p in quality}},
    "teacher-protocol.json": {"sha256": {str(p): digest(p) for p in teacher}, "frame_indices": indices},
    "distribution-models.json": {"file": str(i3d), "sha256": digest(i3d)},
    "fidelity-protocol.json": {"script_sha256": digest(fidelity), "frame_indices": indices},
}
for name, record in records.items():
    with (out / name).open("x") as dst:
        json.dump(record, dst, indent=2)
```

## 3. 评分和汇总

```bash
python tools/queue_teacher_evaluation.py --execute
```

[评测控制器](../tools/queue_teacher_evaluation.py)依次检查指标模型，生成 50 步教师参考，计算教师分布距离，评分 256 段融合输出，生成汇总表，再比较 256 对原始与融合视频。

| 输出 | 统计范围 |
| --- | --- |
| `efficiency.json` | 每条路径的延迟分布、加载时间、预热时间和峰值显存 |
| `quality-summary.json` | 融合视频的 MUSIQ-SPAQ、CLIP、一致性和全帧诊断 |
| `teacher-distribution.json` | 教师参考的帧级 FID 和 FVD-16 |
| `acceleration-fidelity.json` | 同一模型、提示词与种子的 MP4 配对 PSNR 和 SSIM |
| `comparison.md`、`comparison.csv`、`fidelity.md` | 本地汇总表和保真度表 |

可选的 [图表程序](../tools/build_evaluation_figures.py)使用 Matplotlib 和 Pillow 生成本地评测图。[抽帧程序](../tools/export_evaluation_frames.py)导出第 0、25、51、76 帧。两者默认预览，追加 `--execute` 后写入 `artifacts/evaluation/`。

[训练计时](TRAINING_ACCELERATION.md)使用独立的单卡训练程序和窗口。训练与推理的统计单位分别为每轮和每次请求。
