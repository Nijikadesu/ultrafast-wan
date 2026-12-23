# 步数消融训练启动说明

## 当前恢复：只训练剩余 10 步（2026-12-13）

2 步已经完成 4000 轮，`runs/step-ablation-4gpu-v1/steps-2/checkpoint-4000` 通过四 rank 完整性结构检查，8 个最终验证视频已保存；未做实际恢复或画质验收。运行约 7.53 小时，退出发生在 tracker 收尾，不是中途训练失败。无需重训 2 步。

此前清空 project_name 的修复不完整：`_build_training_config` 会把空字符串补回 `fastvideo`，触发隐式 W&B。之前隔离测试绕过了这一层，结论已撤回。新版明确设置 `trackers=["none"]`，保留原 project_name；回归测试覆盖上游完整 training config 归一化函数、实际 dataclasses、tracker 选择和 finish，确认旧设置触发 W&B、新设置返回 DummyTracker。测试隔离 GPU 包初始化，不代表四卡实跑验收。

任务平台使用前台命令（不要 nohup 或后台 &）：

```bash
source scripts/activate_project.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash scripts/train_step10_4gpu.sh --execute
```

默认只预览；必须带 `--execute` 才训练。新输出 `runs/step-ablation-4gpu-v2/steps-10/checkpoint-4000`；日志在对应 `attempts/<启动时间>/train.log`。已完成的 1、2、4 步产物不修改。若新 10 步任务中断且已有完整 checkpoint：

```bash
bash scripts/train_step10_4gpu.sh --resume --execute
```

实现修改会改变冻结 specification，不能对旧 v1 使用新版 `--resume` 或改写旧 spec；采用独立 v2 目录从原始 teacher 训练剩余 10 步。通用四卡入口也已修正为显式 none tracker 和 v2 默认目录，但当前无需重跑 2 步。36 小时仍为单次队列上限，不是耗时估计。

证据：`runs/step-ablation-recovery-20261213/`，包括旧产物结构检查、配置归一化回归日志、离线检查。未启动训练。

## 四卡续做 2 步与 10 步（通用入口）

通用入口可从原始 Wan 权重依次训练 2/10 步。目前 2 步已完成，请优先使用上方只训练 10 步的入口；不将两卡 checkpoint 当作四卡恢复点。

```bash
source scripts/activate_project.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash scripts/train_step_ablation_4gpu.sh          # 仅预览

# 四张已分配、空闲的 H100 上运行；两组严格串行。
mkdir -p runs
nohup bash scripts/train_step_ablation_4gpu.sh --execute \
  > "runs/step-ablation-4gpu-$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1 < /dev/null &
```

默认每组 4000 outer iterations，4 卡、HSDP shard=4、每卡 batch=1、梯度累积=1、有效 batch=4，其余训练超参数沿用原四步 run。默认 36 小时是整个调用上限，可通过 `--max-hours` 调整，不是耗时承诺。输出为：

```text
runs/step-ablation-4gpu-v2/steps-2/checkpoint-4000/
runs/step-ablation-4gpu-v2/steps-10/checkpoint-4000/
```

每组日志在 `steps-*/attempts/<启动时间>/train.log`；每 200 轮保存和验证，保留最近三个 checkpoint。全部成功后写入根目录 `checkpoints.json`。失败即停止，不把任意非零退出码视为成功。恢复同一四卡队列使用：

```bash
bash scripts/train_step_ablation_4gpu.sh --resume --execute
```

**收尾错误处理**：上游会在 `trackers=[]` 且 `project_name` 非空时隐式启用 W&B，即使环境为 disabled，仍会写入不存在的临时 summary 目录。四卡 overlay 显式设置 `trackers=["none"]`，让上游实际选择 `DummyTracker`，从根源移除该 W&B 收尾路径。stdout/stderr、配置、checkpoint 和验证视频仍保存；不产生 W&B 指标曲线或 summary。没有修改上游锁定源码，也没有改变训练数学计算。

验收证据在 `runs/step-ablation-4gpu-validation/`：该目录保存历史 133 项离线检查，但其 tracker 隔离测试未覆盖配置归一化，不能支持禁用 W&B 的结论；以本页顶部新版恢复验收为准。实际四卡 NCCL、训练和恢复尚未执行。旧两卡运行记录保持不变；由于控制器实现 hash 已更新，不用修改旧 specification 强行恢复，已完成的 1 步 checkpoint 直接保留用于评测。

## 历史两卡入口

入口：[scripts/train_step_ablation.sh](../scripts/train_step_ablation.sh)。依次训练 1、2、10 步三个独立 student，各自从原始 Wan1.3B 初始化，默认每组 4000 outer iterations。已有四步 checkpoint 保留用于后续统一评测。本入口只负责训练及完整 checkpoint 保存，不执行导出或测试集评测。

## 启动

在已经分配两张 H100 的 Bash 中，从项目根目录执行：

```bash
source scripts/activate_project.sh
export CUDA_VISIBLE_DEVICES=0,1

# 默认 dry-run，不加载模型，不创建训练目录。
bash scripts/train_step_ablation.sh

# 两卡共享一个训练任务，三个任务严格串行。
bash scripts/train_step_ablation.sh --execute
```

SSH 断开后继续运行，可使用：

```bash
mkdir -p runs
nohup bash scripts/train_step_ablation.sh --execute \
  > "runs/step-ablation-launch-$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1 < /dev/null &
```

`CUDA_VISIBLE_DEVICES` 必须指定两张不同的、已分配且空闲的 GPU；需要时替换索引。执行前检查模型完整性、冻结训练数据/embeddings/dev 清单、上游源码锁和兼容补丁，随后运行实际两卡 NCCL all-reduce。任一训练或 checkpoint 校验失败，队列立即停止。此 NCCL 检查不等于训练容量或长程稳定性验收。

## 参数和产物

| 参数 | 默认值 / 含义 |
| --- | --- |
| `--run-root` | `runs/step-ablation-v1`，已有模型目录禁止静默覆盖 |
| `--order` | `1 2 10`，也可用 `--order 2` 单独执行一组 |
| `--iterations` | 每组 4000 outer iterations，可用独立目录做短 smoke |
| `--resume` | 跳过已完整完成的组，未完成组从自己最新 checkpoint 恢复 |
| `--max-hours` | 本次队列调用最多 36 小时；不是预计完成时间，每次重新调用重新计预算 |
| `--execute` | 明确执行；省略则只打印计划 |

最终三个 checkpoint：

```text
runs/step-ablation-v1/steps-1/checkpoint-4000/
runs/step-ablation-v1/steps-2/checkpoint-4000/
runs/step-ablation-v1/steps-10/checkpoint-4000/
```

每个 checkpoint 包含完整训练状态，必须有 `.complete`、DCP metadata/非空 shards、两份 rank RNG 和匹配的训练配置。每 200 轮保存一次，每组最多保留最近三个 checkpoint，因此中间恢复点与三个最终模型可同时存在。全部成功后生成 `runs/step-ablation-v1/checkpoints.json`，供后续导出/评测定位。

各组 `ablation-spec.json` 固定配置和输入 hashes；`attempts/<启动时间>/runtime.json` 保存真正传给 FastVideo 的配置，`train.log` 保存 stdout/stderr，`receipt.json` 保存命令、状态、退出码与占卡时间。日志同时输出到控制台。锁文件防止同一个 run-root 被两个队列同时执行。

## 与四步实验保持一致

已对照实际旧入口 `runs/launchers/train_wan_dmd2.sh` 及其已完成四步 run 保存的 runtime 配置，并运行旧入口 `--prepare-only` 复核。三组完整配置各只有 8 个预期字段差异：训练时间表、验证步数/时间表、GPU 数、HSDP 分片数、梯度累积、输出目录及运行名称；其余字段完全一致。CPU 对照证据：`runs/step-ablation-script-validation/launcher-alignment.json`。执行时补齐旧入口的 Conda 激活、离线开关、W&B 禁用/目录和无缓冲日志设置；OMP 线程显式固定为 1。模型和源码使用当前已验证的固定目录，不沿用任意模型或源码路径覆盖。

两卡设置为 HSDP shard=2、SP=TP=1、每卡 batch=1、梯度累积=2，保持有效 batch=4。Student 每五个 outer iterations 更新一次，4000 轮对应约 800 次 student 更新。学习率、optimizer、EMA、精度、full gradient checkpointing、训练数据、seed=1000、77 帧和 448×832 沿用原正式配置。

训练与 dev 推理时间表同步修改：1 步 `[1000]`；2 步 `[1000,500]`；10 步 `[1000,900,800,700,600,500,400,300,200,100]`。flow shift 保持 8，沿用原 FastVideo 的处理方式。三个模型之间不继承权重或 optimizer 状态。没有默认挂载此前的实验性训练优化。

两卡累积保持有效 batch 和更新预算，不能保证与原四卡的随机数顺序或数值轨迹逐位一致。执行前建议先使用独立目录进行三组短 smoke：

```bash
bash scripts/train_step_ablation.sh \
  --run-root runs/step-ablation-smoke-v1 --iterations 20 --max-hours 2 --execute
```

短 smoke 验证训练执行和最终保存；恢复功能需在单独的同配置 run 中实际中断/恢复后另行验收。不要把 smoke checkpoint 接到正式训练目录，正式组从原始权重重新开始。

## 中断与恢复

```bash
bash scripts/train_step_ablation.sh --resume --execute
```

恢复要求原 run specification 不变，包括目标轮数、实现和输入绑定。已完成组会重新校验最终 checkpoint 后跳过；未完成组读取最新 checkpoint，拒绝跨步数、四卡状态、缺失或不完整的 checkpoint。没有任何 checkpoint 的失败组不能假称恢复，应使用新的 run-root 和 `--order` 从头启动该组。若训练在最终保存后、进程收尾时报错，队列先停止；人工检查日志后使用 `--resume`，脚本会校验已保存的完整最终状态再继续。

如果修改了轮数、数据或源码，用新的 run-root。SIGINT/SIGTERM 会终止本启动器自己的 torchrun 进程组；强制断电或 SIGKILL 无法保证写完当前 checkpoint，应以已经发布的完整 checkpoint 为恢复依据。

## 当前验收边界

已通过 131 项离线测试、默认 dry-run、三组真实上游 recipe 的 CPU 配置合并、冻结训练数据/embeddings/dev 清单校验及仓库静态检查。证据在 `runs/step-ablation-script-validation/`。脚本开发阶段不启动训练；两卡 NCCL、真实梯度累积、三种步数显存容量、保存/恢复和训练质量仍需在两卡上执行验收。36 小时是可调整的调用上限，不是三组训练耗时承诺；先用 smoke 测量再决定预算。
