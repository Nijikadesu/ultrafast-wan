# 不同去噪步数的训练与导出

各组分别从同一份 Wan2.1 基础权重初始化，训练 4,000 轮，得到 800 次学生参数更新。每卡批量为 1，有效批量均为 4。训练和推理使用同一组去噪时间步。

| 步数 | 去噪时间步 | GPU 数 | 累积次数 | 默认训练目录 |
| ---: | --- | ---: | ---: | --- |
| 1 | 1000 | 2 | 2 | `runs/step-ablation-v1/steps-1` |
| 2 | 1000、500 | 4 | 1 | `runs/step-ablation-4gpu-v2/steps-2` |
| 4 | 1000、750、500、250 | 4 | 1 | 由[正式训练入口](TRAINING.md)的 `--run-dir` 指定 |
| 10 | 从 1000 至 100，每次减 100 | 4 | 1 | `runs/step-ablation-4gpu-v2/steps-10` |

## 运行

先准备[运行环境](ENVIRONMENT.md)、[教师权重](USAGE.md)和[训练嵌入](DATA.md)。下列命令分别预览两卡的 1 步组、四卡的 2 步与 10 步组。执行时仅暴露对应数量的 GPU，再追加 `--execute`。

```bash
bash scripts/train_step_ablation.sh --num-gpus 2 --order 1
bash scripts/train_step_ablation_4gpu.sh
```

用 `--max-hours` 设置本次队列的时间上限。`--resume` 从同一配置和相同进程数的最新完整检查点恢复。控制器比对配置及输入摘要，跳过已完成的模型。独立运行 10 步组可使用 `bash scripts/train_step10_4gpu.sh`。

## 导出

四步模型沿用 FastVideo 的学生导出入口。以下假定训练目录为 `runs/formal/base`。在仓库根目录激活 GPU 运行环境后执行。

```bash
UF_EXPORT_DIR="$PWD/artifacts/models/wan-dmd2-step4000-student" \
  bash scripts/day1/export_student.sh --checkpoint runs/formal/base/checkpoint-4000 --execute
```

其余三个模型使用 [DCP 导出工具](../tools/export_ablation_student.py)。它读取第 4,000 轮的学生参数，核对张量名称、数量、有限性与保存内容。省略 `--execute` 可在无 Torch 的环境中预览路径。

```bash
python tools/export_ablation_student.py --steps 1 --execute
python tools/export_ablation_student.py --steps 2 --execute
python tools/export_ablation_student.py --steps 10 --execute
```

如果训练时指定其他目录，传入 `--run-root` 并指向包含 `steps-K/` 的父目录。导出结果位于 `artifacts/models/wan-dmd2-Kstep-4000-student/`，其中 K 为 1、2 或 10。四步模型的目录名与上面的 `UF_EXPORT_DIR` 一致。[评测程序](../tools/evaluate_ablation.py)通过 `MODELS` 表读取四个目录。
