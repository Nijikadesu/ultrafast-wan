# 使用手册

本仓库为 Wan2.1 T2V 1.3B 四步 DMD2 工程项目提供环境、资产和 Day 1 流程控制。
CPU 准备与单张 H100 80GB 的环境验收已通过，详见 [STATUS](STATUS.md)。
目前完整原生权重已下载，并已转换为独立的 Diffusers 资产 `native-conversion-v1`，通过 CPU 加载和数值验收。
本机 `configs/local.env` 已选择该转换目录；原官方约 28.93 GB Diffusers 快照仍只有配置/tokenizer。
八条真实GPU T5 embeddings和一条普通teacher视频已生成并验收。四卡训练、自有student导出/视频闭环尚未执行；详见 [文本验收](validation/text-preprocess-2026-12-01.md) 与 [teacher验收](validation/teacher-video-2026-12-01.md)。
RBA 的 Wan adapters、冻结 judges 和正式 benchmark harness 尚未实现。

## 架构与目录

| 层 / 目录 | 职责 |
| --- | --- |
| `scripts/day1/` | 用户入口；默认预览，显式 `--execute` 才执行 |
| `src/ultrafast_wan/` | 环境、源码/资产门禁与 Day 1 命令控制器 |
| `tools/` | 源码锁定、精确补丁、模型准备、构建与静态验证工具 |
| `configs/` | 上游/模型锁、资产清单、训练与推理配置、实验协议草稿 |
| `third_party/` | ignored 的固定上游源码；FastVideo 负责实际训推 |
| `artifacts/`、`runs/` | ignored 的模型、预处理数据、checkpoint 与执行证据 |
| `rba/`、`results/` | 优化任务规范与结果规范；目前无 RBA/benchmark 实测 |
| `docs/`、`tests/` | 使用/实验文档、交接记录与离线检查 |

这是调用固定 FastVideo 的控制层；具体算法实现仍在上游源码中。
现有共享环境与已验证 wheels 可直接复用，无需重新安装或编译。

## 进入服务器环境

用户日常在 **Bash** 中先加载根工作区，再进入项目：

```bash
source ${WORKSPACE_ROOT}/activate.sh
cd ${PROJECT_ROOT}
source scripts/activate_runtime.sh
```

`activate_runtime.sh` 激活现有项目 prefix，不创建或验证环境。
项目 wrappers 内部按工作区规则使用 `--keep-proxy`，保留已有工作区设置和真实 HOME。
当前已配置的 FastVideo checkout 包含锁定的 FA3 varlen 兼容补丁，不要 reset 掉它。
仅新 checkout 尚未应用补丁时，先预览，再显式应用：

```bash
python3 tools/apply_source_patches.py --repo FastVideo
python3 tools/apply_source_patches.py --repo FastVideo --execute
```

## 常用检查

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tools/verify.py --plans
python3 tools/upstreams.py status --strict --repo FastVideo
python3 tools/upstreams.py status --strict --repo ResearchBoost-Agent
bash scripts/day1/preflight.sh --attention fa3 --expected-gpus 1 --execute
```

前三项检查离线仓库、命令计划和已准备源码；最后一项执行单卡环境/GPU检查。
源码门禁要求原始锁定 HEAD、官方 origin 和精确声明补丁，不允许夹带其他改动。
单卡环境 PASS 不代表完整模型可运行，也不代表四卡容量、训练或速度验收通过。

## 当前可用的转换 teacher

本机入口已选择 `artifacts/models/Wan2.1-T2V-1.3B-Diffusers/`，无需重新下载权重即可进入下一步 GPU 文本预处理。其他 checkout 可在自己的 `configs/local.env` 设置同样的 `UF_MODEL_PATH`，前提是转换资产及其完整 receipt 已就绪。

该目录包含 transformer/VAE FP32、UMT5 BF16，保留原生精度；使用独立的 `configs/wan_converted_assets.json` 门禁。来源、转换命令、逐 tensor 校验、离线加载和 UMT5 数值结果见 [转换验收](validation/wan-conversion-2026-11-30.md)。原始下载及原官方 Diffusers 清单均保留。

```bash
# 先预览；在已验收的单卡 GPU 节点显式执行
bash scripts/day1/preprocess_text.sh
bash scripts/day1/preprocess_text.sh --execute
```

## 原官方快照的替代准备路线与文本 embeddings

以下是另行获取原官方快照的路线；当前已验证的转换资产不需要执行它。显式指定 target 可避免与本机选择的转换目录混用。
先查看完整资产计划；默认没有网络下载、模型加载或 GPU 执行：

```bash
bash scripts/day1/prepare_model.sh --target artifacts/models/Wan2.1-T2V-1.3B-Diffusers-Upstream
```

完整资产由固定 revision 的 19 个文件组成，总计 **28,928,887,859 bytes（28.93 GB）**。
需要获取完整权重时，使用已有工作区代理并显式执行：

```bash
activate_proxy
bash scripts/day1/prepare_model.sh --target artifacts/models/Wan2.1-T2V-1.3B-Diffusers-Upstream --execute
```

原占位目录已删除；其 11 个参考配置/tokenizer 文件保存在 `artifacts/conversion-source/wan-reference-configs/`，供转换复现使用。另行下载官方快照时使用上述独立的 `-Upstream` 目录。
只有完整文件、尺寸与完整验证 receipt 均通过门禁，才可进入模型流程。
tokenizer 的 token IDs/masks 不是 T5 embeddings；后者需要完整 UMT5 权重和 encoder 执行。
完整 teacher 准备好后，可用单 GPU 运行八条 smoke prompts 的真实文本预处理：

```bash
bash scripts/day1/preprocess_text.sh --execute
```

该步骤只产生 text-only embeddings/Parquet，不做视频编码或 ODE 轨迹生成。
已有预处理输出目录会被拒绝；重跑须选择新的 `UF_TEXT_DATA`，不会自动删除旧数据。

## 四卡训练、恢复、导出与推理

必须先在目标节点确认 **四张 H100 实际可见**；不要在当前单卡节点执行四卡 smoke。
后续四卡阶段按顺序执行，完整 teacher 和预处理数据必须已就绪：

```bash
bash scripts/day1/preflight.sh --attention fa3 --expected-gpus 4 --execute
bash scripts/day1/smoke_distill.sh --execute
bash scripts/day1/smoke_distill.sh \
  --resume-from runs/day1-smoke/checkpoint-20 --steps 40 --execute
bash scripts/day1/export_student.sh \
  --checkpoint runs/day1-smoke/checkpoint-40 --execute
bash scripts/day1/infer_student.sh --execute
```

首次 smoke 运行 20 个 outer iterations；恢复后的 `--steps 40` 是累计目标，再运行 20 轮。
恢复要求完整四 rank DCP，包括训练状态与 RNG；导出选择 student 并严格重新加载验证。
推理用独立进程的 `WanDMDPipeline`：四步 `[1000,750,500,250]`、flow shift 8、CFG=1。
统一输出 77 帧、448×832、16fps；MP4 存在仍需人工检查画面与运动。
初始 smoke 推理关闭 compile，每次启动独立进程；常驻服务与 warm latency benchmark 尚待实现，进程启动总耗时不等于 warm 推理时延。
这些 smoke prompts 与 20→40 闭环仅验证工程链路，不能证明收敛、质量或加速。

## 默认产物与重跑配置

| 产物 | 相对项目根目录的默认路径 |
| --- | --- |
| 当前本机 teacher / receipt | `artifacts/models/Wan2.1-T2V-1.3B-Diffusers/` |
| 原官方快照可选下载目录（未下载） | `artifacts/models/Wan2.1-T2V-1.3B-Diffusers-Upstream/` |
| 文本 embeddings Parquet | `artifacts/data/text_smoke/` |
| 完整训练 checkpoint | `runs/day1-smoke/checkpoint-20/`、`checkpoint-40/` |
| 合并训练配置 | `runs/day1-smoke/runtime/train.json`、`train-resume20-to40.json` |
| Student 导出 | `artifacts/models/day1-student/` |
| 推理配置 / 视频 | `runs/day1-smoke/runtime/infer.json`、`inference/**/*.mp4` |
| 子进程日志 / JSON receipts | `runs/day1-smoke/logs/` |

视频的完整默认目录是 `runs/day1-smoke/inference/`，不固定具体 MP4 文件名。
机器路径可参考 `configs/local.env.example`，在 ignored 的 `configs/local.env` 设置。
常用变量为 `UF_MODEL_PATH`、`UF_TEXT_DATA`、`UF_RUN_DIR`、`UF_EXPORT_DIR`；输出须留在项目内。
已有 checkpoint、export 或 inference 输出受到保护，不会自动覆盖；重跑选择新目录。
例如自定义 prompt 并使用新的输出目录：

```bash
bash scripts/day1/infer_student.sh \
  --prompt "A red panda plays a guitar on a small stage." \
  --output runs/day1-smoke/inference-2 --execute
```

## Agent 接手与执行边界

先读 [AGENTS](../AGENTS.md)、[STATUS](STATUS.md)、[TASKS](TASKS.md)，再接管明确文件与任务。
执行实验前读 [DAY1](DAY1.md)、[WORKFLOW](WORKFLOW.md)、[EXPERIMENTS](EXPERIMENTS.md)。
Day 1 与资产入口默认 dry-run；`UF_EXECUTE=1` 不替代显式 `--execute`。
保留原始日志、配置、源码/权重 revision 和种子；不要把计划、CLI help 或环境 PASS 当成模型结果。
接下来需实现 Wan adapters、冻结 judges 与正式 benchmark harness，再执行 RBA 与正式评测。

当前默认 text_smoke 已存在；不要覆盖它。只检查现有数据可用 `tools/check_text_smoke.py`，默认dry-run，显式执行时指定新的JSON输出路径。

## 正式准备入口（2026-12-01）

正式数据来源、许可、确定性分层、隔离embeddings及验收见[DATA](DATA.md)。当前train/dev/final-test=5000/8/32；完整文本与tensor在ignored工作区目录，代码及hash锁入仓。已有数据不覆盖、不重新抽样。

```bash
# 只展示计划，无网络、模型加载或训练
python3 tools/prepare_formal_data.py fetch
bash scripts/preprocess_formal_text.sh
bash scripts/check_nccl.sh
bash scripts/train_distill.sh
```

NCCL实际执行必须有同节点四张H100；当前单卡会在torchrun前拒绝。正式训练入口另有完整数据/资产/四卡/通信/smoke/预算门禁；configs/formal_training_protocol.json当前draft，预算pending。用户本轮只授权准备，不能启动训练。未来流程与执行命令见[TRAINING](TRAINING.md)和[NCCL](NCCL.md)。

## 集群四卡启动

提交1节点/4张完整H100/1个启动进程，使用`bash scripts/cluster/run_four_gpu_smoke.sh --execute`。入口包含目录与环境初始化，按NCCL→四卡preflight→20→40smoke→严格导出→单卡视频顺序执行，失败即停；详见[CLUSTER](CLUSTER.md)。外层不要再包torchrun/mpirun，默认不加--execute只显示计划；正式4000轮仍是独立门禁入口。
