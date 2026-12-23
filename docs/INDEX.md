# 文档导航

| 文档 | 作用 | 何时阅读 |
|---|---|---|
| [USAGE](USAGE.md) | 当前架构、进入环境、检查与训练推理操作顺序 | 第一次使用 |
| [STATUS](STATUS.md) | 当前里程碑、已验证事项、未执行事项 | 每次接手先读 |
| [TASKS](TASKS.md) | 任务、所有权、依赖、验收证据 | 认领和交接 |
| [ROADMAP](ROADMAP.md) | 七天节奏、资源预算、停止条件 | 排期 |
| [EXPERIMENTS](EXPERIMENTS.md) | D/T/I/S 对照矩阵、数据与计时协议 | 运行实验前 |
| [ARCHITECTURE](ARCHITECTURE.md) | 系统分层与模块输入输出 | 开发前 |
| [WORKFLOW](WORKFLOW.md) | 多 agent 协作、Git、冻结与审阅流程 | 修改前 |
| [ACCEPTANCE](ACCEPTANCE.md) | Scaffold、Day 1、正式实验与发布的验收门槛 | 宣告完成前 |
| [DAY1](DAY1.md) | 预处理→四卡 smoke→导出→独立推理 | 首个 GPU 闭环 |
| [ENVIRONMENT](ENVIRONMENT.md) | 系统 manager、独立 runtime/build、native wheel、单卡预检 | 准备 GPU 环境 |
| [Teacher视频验收](validation/teacher-video-2026-12-01.md) | 转换模型完整单卡GPU推理、视频规格与源配置 | 模型交接 |
| [文本预处理验收](validation/text-preprocess-2026-12-01.md) | 八条真实GPU编码、Parquet与训练reader检查 | 数据交接 |
| [GPU 验收记录](validation/gpu-environment-2026-11-30.md) | 单 H100、兼容补丁、数值参考与入口检查 | GPU 环境交接 |
| [环境验收记录](validation/environment-2026-11-30.md) | CPU 实测、native wheel 哈希、原始日志与 GPU 待验项 | 环境交接 |
| [SERVER](SERVER.md) | CPU/GPU 节点、旧 Git、共享文件系统和安装边界 | 远端接手 |
| [推理残差与布局融合](validation/inference-residual-2026-12-11.md) | 第二项有效设计、Agent 轨迹与累计 1.066× 推理收益 | 查看当前推理优化组合 |
| [推理瓶颈与局部融合](validation/inference-optimization-2026-12-11.md) | Text encoder–DiT–VAE trace、精确输出验证与 1.028× 请求收益 | 理解当前推理优化与预算优先级 |
| [训练加速设计汇总](TRAINING_ACCELERATION.md) | 有效设计、核心启发、Agent 轨迹与 1.358× 实测收益 | 理解当前训练优化或准备汇报 |
| [REPORT](REPORT.md) | 技术报告四个主章节、技术路线与图表 | 设计实验和写作 |
| [BLOG](BLOG.md) | 对外叙事、演示、可复现与性能口径 | 对外发布 |
| [SOURCES](SOURCES.md) | 官方资料、固定源码、待验证接口 | 核实事实 |
| [Handoff template](templates/handoff.md) | 任务交接材料 | 每次交接 |
| [Daily log template](templates/daily_log.md) | 每日决策、成本和证据 | 每日结束 |

机器可读的主协议见 [protocol.json](../configs/protocol.json)，源代码版本见 [upstreams.lock.json](../configs/upstreams.lock.json)。文档中标记“计划”的事项必须经过相应验收后才能更新为完成。

## Formal preparation

- [DATA: source, license, splits and embeddings](DATA.md)
- [TRAINING: formal launcher and pending gates](TRAINING.md)
- [NCCL: four-rank check and single-card refusal](NCCL.md)

- [CLUSTER: single-node four-H100 submission command](CLUSTER.md)

- [推理数值融合：1.193× 与画质对照](validation/inference-numeric-fusion-2026-12-11.md)
