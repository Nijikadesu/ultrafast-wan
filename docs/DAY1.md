# 短程训练、恢复和推理

短程验证使用 [8 条样例提示词](../data/prompts/smoke_train.txt)和[开发样例](../data/prompts/smoke_validation.json)。模型分辨率、时间步、训练角色和更新间隔与四步配置相同。运行前完成[环境与模型准备](USAGE.md)。

## 编码样例

在单张 GPU 上运行。训练样例按 text-only 格式编码，输出目录默认为 `artifacts/data/text_smoke/`。

```bash
bash scripts/day1/preprocess_text.sh --execute
```

## 四卡训练与恢复

可使用[一体化控制脚本](CLUSTER.md)，也可按下列命令分步执行。两种方式使用各自的输出路径。下例从 `runs/day1-smoke/` 恢复，`--steps 40` 表示恢复后的总轮数。

```bash
bash scripts/check_nccl.sh --run-dir runs/nccl-check --execute
bash scripts/day1/preflight.sh --attention fa3 --expected-gpus 4 --execute
bash scripts/day1/smoke_distill.sh --steps 20 --execute
bash scripts/day1/smoke_distill.sh --resume-from runs/day1-smoke/checkpoint-20 --steps 40 --execute
bash scripts/day1/export_student.sh --checkpoint runs/day1-smoke/checkpoint-40 --execute
```

## 单卡推理与检查

选择一张已分配的 GPU。导出的学生模型默认放在 `artifacts/models/day1-student/`。推理配置采用 `WanDMDPipeline`，时间步为 `[1000, 750, 500, 250]`，CFG 为 1，flow shift 为 8。

```bash
bash scripts/day1/infer_student.sh --execute
```

核对两个检查点的分片、元数据和四份随机数状态，确认恢复指向第 20 轮。检查导出程序的 `--role student --verify` 回执并解码生成的视频，确认 77 帧、832 × 448 和 16 fps。再次推理时用 `--output` 指向新目录。

[短程配置](../configs/train/day1_smoke.json) · [推理配置](../configs/infer/day1_student.json) · [正式训练的输入要求](TRAINING.md)
