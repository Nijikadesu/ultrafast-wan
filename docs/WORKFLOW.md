# 工作流、权限与交接

开始工作前读仓库 [`AGENTS.md`](../AGENTS.md)、[STATUS.md](STATUS.md)、[TASKS.md](TASKS.md)、[ACCEPTANCE.md](ACCEPTANCE.md) 和 [EXPERIMENTS.md](EXPERIMENTS.md)。以用户最新授权决定 milestone；工具默认 dry-run，不能用文档中的未来计划代替执行授权。

## 当前 milestone

当前处于正式数据/单卡embeddings/正式launcher/NCCL脚本准备阶段；用户明确本轮不启动正式训练。环境与teacher单卡验收已完成。节点分配、已完成的 CPU 环境检查、正在执行或已结束的单卡 preflight，以及资产的 partial/full 状态，统一以 [STATUS.md](STATUS.md)、[TASKS.md](TASKS.md) 及其原始证据为准。本文件规定流程，不预判正在运行的 native/FA2/FA3 门禁是否通过。GPU 已分配或命令已启动都不等于 GPU PASS；单卡环境通过也不能代替四卡训练、完整资产或正式实验验收。已授权的同阶段常规操作无需反复确认，后续任务按各自授权与门禁执行。

本轮本地暂存目录：`${LOCAL_STAGING_ROOT}`。旧的work/ultrafast-wan暂存副本落后于服务器，不得整树覆盖；共享服务器为当前事实源，按文件所有权窄同步。

共享服务器项目路径：`${PROJECT_ROOT}`；CPU 控制节点为 `CPU control node`，当前 GPU 环境节点为 `H100 GPU node`。文档与本地 staging 变更需由协调者审核同步，不能以本地修改声称远端已更新。

## 服务器 shell 约定

服务器的每个 shell 均使用 Bash，并加载已有 workspace 环境：

```bash
source ${WORKSPACE_ROOT}/activate.sh --keep-proxy
```

约定 `WORKSPACE_ROOT=${WORKSPACE_ROOT}`，工具位于 `$WORKSPACE_ROOT/.workspace-env/tools`。保持真实 HOME、现有 workspace 设置和代理语义；不要设置虚假 HOME，不要修改现有共享/系统环境或用户凭证。项目专用 prefix 按当前安装授权更新。服务器 Git 身份使用 `Nijikadesu <mingkun502@gmail.com>`，本地配置由协调者处理。安装与环境细节以 [ENVIRONMENT.md](ENVIRONMENT.md) 为准。

系统 `/opt/conda` 只提供 manager；runtime 放在 `$TOOLS_ROOT/conda-envs/ultrafast-wan`，CUDA 12.6.85/GCC 12 放在独立 `ultrafast-wan-build`。Runtime 存在后使用 `source scripts/activate_runtime.sh`，不要修改 base、运行 `conda init` 或移动系统 manager。`scripts/with_cuda_toolchain.sh` 将 compiler/PATH 限于子命令，默认 `MAX_JOBS=4`/`NVCC_THREADS=1`，不设置 `LD_LIBRARY_PATH`。

glibc 2.31 上先准备 runtime Torch 与 build toolchain，再用默认 dry-run 的 `scripts/day1/build_kernel.sh` 构建 native kernel wheel（实际构建加 `--execute`），完整安装用 `--kernel-wheel` 指定该产物。保留 build manifest/hash，另行核验 ABI/import 和 GPU。FA3 plan 包含源码编译的 pinned FA2 2.8.1，build flags 见 ENVIRONMENT；FastVideo no-pad/等长 packed 仍走 FA2，不能宣称全 FA3。当前只做单卡 `--expected-gpus 1` 调试，不能据此勾选四卡 G2。

## 固定源码再操作

1. 阅读 [`configs/upstreams.lock.json`](../configs/upstreams.lock.json)，记录所选 FastVideo/RBA commit。
2. 核验实际 checkout HEAD/origin 与 lock 一致；用默认只展示计划的 `tools/apply_source_patches.py` 应用锁定兼容补丁（执行需显式 `--execute`）。保存 base SHA、patch SHA、精确实际 diff、所需 submodule 与依赖版本；其他修改仍拒绝。元数据锁不等于 runtime 已通过。
3. 禁止在实验中静默 `git pull` 更新基线。要更新时新建 protocol/run family，说明影响。
4. 模型、数据、judge、配置同样记录 revision/hash。配置参数一致不等于代码与权重一致。

## 一次实验的标准流程

1. 在 TASKS 认领任务、固定文件集合、写目标和验收条件。
2. 确认该操作已授权；先查看 dry-run 命令和静态配置，不把 dry-run 成功写成训练成功。
3. 使用独立 run ID 和输出目录，保存 manifest，执行前记录 baseline/judge/protocol hash。
4. 执行期间保存原始 stdout/stderr、启动/结束时间、退出码和资源信息；失败也保留记录与消耗。
5. 验证产物、质量与成本；对比必须同 protocol，按 [EXPERIMENTS.md](EXPERIMENTS.md) 判定。
6. 更新 STATUS/日报：引用 manifest、说明实际做了什么、剩余门禁和下一步。交接后释放文件所有权。

## RBA 工作目录隔离

Training RBA 与 inference RBA 使用独立 baseline checkout、candidate checkout、输出目录和预算记录。Judge 来自锁定的 RBA commit，保存其源码 hash 与配置；候选不能写 judge、评分数据、baseline 或冻结协议。运行前核验、运行后复核这些 hash。

Training 的统计轨迹门禁先完成官方 baseline 多 seed 校准，再运行候选配对短轨迹和最终 B–C–B；inference 另行冻结输出/质量 judge，不能套用 training 的 σ。禁止删减官方协议后继续标记 official PASS。若需要更便宜的开发检查，命名 `development_check`；自定义 inference gate 也明确标注适配范围，与官方 judge 结果分开。完整统计和成本规则见 [EXPERIMENTS.md](EXPERIMENTS.md)。

## Agent 交接契约

每个任务只允许一个活跃 owner。交接消息和 TASKS 至少包含：任务 ID、目标、范围、独占文件、依赖、当前状态、实际改动、执行过的命令、证据路径、未解决问题和交接接受者。需要改他人文件时先协商；不能覆盖其他 agent 的未提交改动。

Scaffold 阶段的历史分工如下；当前安装/debug owner 和文件集合以 TASKS 及最新交接为准，旧表中的“不安装/不启动 GPU”仅描述当时任务边界：

| 角色 | 文件所有权 | 交接要求 |
| --- | --- | --- |
| 主协调者 `/root` | AGENTS、README、源码锁、RBA/证据工具、集成与 Git | 汇总全部静态检查，接收其他角色交接后统一更新集成状态 |
| 环境角色 `systems_eval` | 环境工具、安装/preflight wrapper、ENVIRONMENT 文档与对应测试 | 不安装环境；交付 dry-run 与依赖无关验证 |
| 训练角色 `wan_distillation` | Day 1 scripts、day1 module、smoke/infer configs、smoke prompts、DAY1 文档 | 不启动 GPU；smoke 数据不能用作正式质量结果 |
| 文档角色 `qwen_feasibility` | ROADMAP、EXPERIMENTS、REPORT、BLOG、ARCHITECTURE、WORKFLOW、ACCEPTANCE、TASKS、STATUS、SOURCES | 先建立并验证协议/链接；完成后将 TASKS/STATUS 维护权交还协调者 |

文件集合的精确清单以当前任务交接为准。角色名只表示协作身份，不改变当前项目仅做 Wan1.3B 的范围。

## 每日更新格式

```text
日期（Asia/Shanghai）/ owner / milestone
完成：run IDs + manifest paths + 实际状态（planned / dry_run / executed / validated / failed）
证据：检查日志、checkpoint、图表所对应的 manifest
成本：本日/累计 GPU-hours，judge 成本，token/API 成本，估算或实测标记
发现：有效改动、失败原因、影响结论的限制
下一步：任务 ID、owner、依赖、未通过门禁
```

日报不能把计划中的运行记成已执行。未经验证的 README 数字、截图或手写表格不是 benchmark 证据。公开发布前执行 [ACCEPTANCE.md](ACCEPTANCE.md) 的 release gate；当前不发送消息、push、上传或公开发布。

正式准备按[DATA](DATA.md)、[TRAINING](TRAINING.md)、[NCCL](NCCL.md)操作。只冻结数据和预备配置不代表正式训练预算、四卡通信或训练闭环已通过；保持对应pending门禁。
