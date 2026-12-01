# UltraFastWan 中文入口

项目目标：从原始 Wan2.1 T2V 1.3B 权重出发，自行复现四步 DMD2 蒸馏；用 RBA 分别优化训练和推理，形成可复现的技术报告、blog 与代码仓库。

**转换资产与真实单卡模型检查已通过。** native-conversion-v1 已就绪；八条文本已完成GPU编码，并通过Parquet内容与实际训练reader检查；一条正常50步teacher视频已通过全帧解码、规格和首中末帧检查。四卡训练、自有student导出/生成、RBA及正式benchmark仍待完成。UltraFast是项目名；证据见[当前状态](docs/STATUS.md)、[文本验收](docs/validation/text-preprocess-2026-12-01.md)与[teacher视频验收](docs/validation/teacher-video-2026-12-01.md)。

首次操作先读[使用手册](docs/USAGE.md)：进入环境、预览命令、资产准备、四卡 smoke、导出与推理。

## 阅读顺序

1. [当前状态](docs/STATUS.md)与[任务看板](docs/TASKS.md)：确认谁负责什么、目前允许执行什么。
2. [最终一周 roadmap](docs/ROADMAP.md)与[实验清单](docs/EXPERIMENTS.md)：确定每日交付和对照组。
3. [架构](docs/ARCHITECTURE.md)、[工作流](docs/WORKFLOW.md)、[验收标准](docs/ACCEPTANCE.md)：确定模块边界和证据要求。
4. [Day 1 操作手册](docs/DAY1.md)与[环境准备](docs/ENVIRONMENT.md)：核对未来执行所需的资产、环境、GPU 和命令。
5. [报告技术路线](docs/REPORT.md)与[blog 结构](docs/BLOG.md)：实验结果如何进入交付物。

主协议统一为 77 帧、832×448、16 FPS，四步时间表 `[1000,750,500,250]`。Pipeline 优化放在推理章节，先 profiling，最多半天，不作为独立主线。

## 当前可以运行

在服务器进入项目后，先用 Bash 执行 `source scripts/activate_project.sh`。它会加载既有工作区并保留代理开关，同时只在当前 shell 中配置信任该项目与固定依赖路径，解决共享文件系统 UID 不一致导致的 Git 检查；不会改全局 Git 配置。

环境由系统 `/opt/conda` 提供 manager，项目 runtime 放在 `$TOOLS_ROOT/conda-envs/ultrafast-wan`，CUDA 12.6.85/GCC 12 工具链放在独立 `ultrafast-wan-build` 环境。Runtime 创建后用 `source scripts/activate_runtime.sh` 激活；它不创建环境，也不代表 CUDA/包已验证。

```bash
python3 tools/verify.py --plans
# 无 GPU 的已安装环境检查：
bash scripts/day1/preflight.sh --cpu --execute
# 单独查看模型准备计划：
bash scripts/day1/prepare_model.sh --configs-only
```

`verify.py --plans` 先做静态检查与测试，再展示六个 Day 1 入口的执行计划，不依赖 make、不安装环境、不下载资产、不运行 GPU 作业。每个入口仅在显式传入 `--execute` 时才执行对应操作；不能把 dry-run 记成运行通过。

glibc 2.31 节点另需源码构建 native `fastvideo-kernel` wheel：先预览 `bash scripts/day1/build_kernel.sh`，实际构建须加 `--execute`；安装时用 `install_env.sh --kernel-wheel` 指定构建产物。不能靠改 wheel 标签解决 ABI 问题，metadata 校验也不等于 ABI/GPU 验证。FA3 安装计划同时源码编译 pinned FA2 `flash-attn==2.8.1`；FastVideo no-pad/等长 packed 路径仍使用 FA2，不能把整个模型宣称为全 FA3。用 `scripts/with_cuda_toolchain.sh` 将编译器设置限于子命令，不设置 `LD_LIBRARY_PATH`；编译 flags 和门禁见[环境准备](docs/ENVIRONMENT.md)。

复验单卡环境使用 `preflight.sh --expected-gpus 1`，不改默认四卡协议，不启动四卡 smoke。权重获取、四卡训练、RBA 与正式实验另按当前任务和授权推进。

服务器部署使用现有工作区激活方式；内部 wrapper 使用 `--keep-proxy`，保留用户当前代理开关。环境、权重和日志均不提交 Git，不修改真实 HOME、base Conda 或工作区凭证。工作区变量与本机路径通过忽略的 `configs/local.env` 配置。

后续 agent 先读 [AGENTS.md](AGENTS.md)，再认领任务、确定文件所有权、记录命令和证据，完成后写[交接记录](docs/templates/handoff.md)。详细目录与开源规范见 [English README](README.md)和[贡献指南](CONTRIBUTING.md)。

## Formal preparation / 正式训练准备

The 5,000/8/32 prompt subset is pinned to a public Self Forcing release with separate data licensing. Data preparation, single-H100 text embeddings, a formal DMD2 launcher and a four-rank NCCL check are documented in [DATA](docs/DATA.md), [TRAINING](docs/TRAINING.md), and [NCCL](docs/NCCL.md). Preparation does not establish four-GPU training or acceleration results; current execution status and pending gates are in [STATUS](docs/STATUS.md). Formal training is not started in this milestone.
