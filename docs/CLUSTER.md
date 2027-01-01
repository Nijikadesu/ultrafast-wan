# 在单节点上运行四卡短程验证

为控制脚本分配一个节点、四张完整 H100 和一个 Bash 进程。脚本自行启动分布式子进程。保留调度器设置的 `CUDA_VISIBLE_DEVICES`。

先完成[环境准备](ENVIRONMENT.md)、[权重转换](USAGE.md)和[样例文本编码](DAY1.md)，然后在仓库根目录运行。

```bash
bash scripts/cluster/run_four_gpu_smoke.sh --run-id smoke-a
bash scripts/cluster/run_four_gpu_smoke.sh --run-id smoke-a --execute
```

第一条只显示计划。第二条执行 [NCCL](NCCL.md) 和 FA3 环境检查，训练 20 轮，从第 20 轮恢复至总计 40 轮，导出学生模型并在第一张分配的设备上推理。若只验证环境，使用新标识和 `--checks-only --execute`。

| 本地产物 | 用途 |
| --- | --- |
| `runs/cluster/smoke-a/nccl/report.json` | 四卡集合通信结果 |
| `runs/cluster/smoke-a/preflight/report.json` | GPU 与注意力后端检查 |
| `runs/cluster/smoke-a/train-smoke/` | 训练日志及第 20、40 轮检查点 |
| `artifacts/models/smoke-a-student/` | 模型导出目录 |
| `runs/cluster/smoke-a/inference/` | 单卡推理输出 |
| `runs/cluster/smoke-a/status.json` | 命令结束状态 |

每次执行需使用新的运行标识。控制器记录各阶段的进程状态。正式训练还需要核验视频和开销，按[训练协议](TRAINING.md)整理短程验证回执。
