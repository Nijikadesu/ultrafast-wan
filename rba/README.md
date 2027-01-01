# ResearchBoost-Agent usage disclosure

UltraFastWan used [ResearchBoost-Agent (RBA), revision 223a085a297ca3ca058ad1cca56f034afe3bbac7](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/223a085a297ca3ca058ad1cca56f034afe3bbac7) for performance analysis and validation of Wan training and inference. The [source lock](../configs/upstreams.lock.json) records this revision.

| Stage | RBA contribution | Wan implementation and evidence |
| --- | --- | --- |
| Training | Task formulation, profiling skills, kernel-utilization analysis, prioritization of candidates and numerical comparisons | [Training tools](training/README.md) instrument FastVideo's trainer, compare optimizer, gradient, RNG and EMA states, and time a fixed workload. [Results](../docs/TRAINING_ACCELERATION.md) |
| Inference | Profile stages, fix a numerical tolerance before comparing candidates, then measure the selected path | [Inference tools](inference/README.md) compare latent and decoded outputs. The [held-out evaluation](../docs/HELDOUT_EVALUATION_V2.md) pairs original and fused runs at each step count. |

The upstream DMD2 example targets Stable Diffusion. This project uses a Wan-specific harness in this directory. The upstream autonomous orchestrator and official RBA judge were not run. Reported numbers come from the local benchmark programs.

## 中文说明

项目采用 RBA 的分析流程和工具辅助训练与推理优化。训练阶段使用其性能分析技能和内核利用率工具定位瓶颈，筛选候选方案，比较数值状态并固定计时窗口。推理阶段先分析各算子耗时，再按预设阈值检查融合前后的潜变量和解码结果。

训练与推理分别由本仓库的 Wan 脚本执行和计时。实验未启动 RBA 自主调度器，也未使用官方裁判。选择性保留注意力输出的设计还参考了 [Faster-SelfForcing 的实现](../docs/SOURCES.md)。
