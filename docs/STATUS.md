# 当前状态

## 当前里程碑

**正式准备阶段（2026-12-01）**：用户授权正式prompt数据与划分、单卡embeddings、正式配置/launcher、NCCL脚本及文档；明确不启动正式训练。5000/8/32数据已冻结并字节级重建一致，5040条单卡编码/逐行审计及各split真实reader批次全部通过，81shards共10,446,580,513 bytes。正式训练和四卡通信/20→40 smoke保持pending，训练预算待实测。见[DATA](DATA.md)、[TRAINING](TRAINING.md)、[NCCL](NCCL.md)。


**D1-ENV-CPU 与 D1-ENV-SINGLE 已通过。** 当前节点 `H100 GPU node` 已分配单张 H100 80GB HBM3（driver580.95.05）。共享环境已完成 GPU import、native 归一化前向、FA2/FA3 前反向及 masked varlen 数值验收。项目位于 `${PROJECT_ROOT}`，Git 分支为 `main`，未 push/公开发布；原生权重及独立 Diffusers 转换资产已通过 CPU 验收；四卡训练和性能实验仍待后续。

系统 `/opt/conda/bin/conda` 继续提供 manager。Runtime 和 build 分别在 `$TOOLS_ROOT/conda-envs/ultrafast-wan` 与 `ultrafast-wan-build`；新增环境、缓存、源码、资产和日志集中在 workspace。没有修改 Conda base、系统软件、真实 HOME 配置或根 `activate.sh`；保留原工作区允许的 native pip cache 和登录设置。

## 已完成并实际核验

| 项目 | 证据与范围 |
| --- | --- |
| Runtime | Python 3.12.16、Torch 2.12.0+cu126、完整 FastVideo editable 安装；精确锁定源码来源 |
| Build | 独立 CUDA 12.6.85、GCC/G++ 12.4、CMake 4.5.1 与 Ninja |
| Native wheels | fastvideo-kernel 0.3.5、FA2 2.8.1、FA3 3.0.1 均已构建、SHA256 校验并安装；单卡实际检查通过（native 为前向范围） |
| GPU preflight | 新 shell 的 FA3 r3 / FA2 r1 均 passed=true、errors=[]、exit0；原始 SHA + 精确补丁通过门禁 |
| Attention 数值 | FA2/FA3 fixed 与真实 FA3 masked varlen 对照显式 FP32 计算，输出/梯度在预设容差内；非零 dropout 明确拒绝 |
| GPU 实际入口 | preprocess/train/export/infer 的离线 --help 均 exit0，不等同模型执行 |
| CPU preflight | `cpu-preflight-r2.json`：passed=true、gpu_checked=false；9 基础 imports、精确 package pins 与 editable origin 通过 |
| 依赖一致性/快照 | `uv pip check`：189 packages compatible；原始 freeze/Conda metadata 与公开脱敏版本快照已保存 |
| 工作区规则 | check_workspace exit 0；Codex/Claude/Node/npm 固定入口保持优先；Python/uv 指向项目 prefix |
| Teacher 资产准备 | native-conversion-v1 已转换/封存：46 文件、17.57GB、converted_verified；标准路径可用。原官方28.93GB快照仅保留为可选独立路线 |
| CPU tokenizer | 8 条 smoke prompts 加中英文/空串/长文本截断共 12 项离线 tokenize 通过；不加载 T5 权重、不产生 embeddings，不等同正式文本预处理 |
| RBA 源码 | 官方固定 SHA 已获取；88 Python/34 Bash 静态检查通过。Wan task adapters 和动态执行尚未完成 |
| 本地/服务器回归 | 最近转换/路径归一回归为84项；历史GPU配置阶段77项。静态检查、离线测试及六个默认计划通过；partial teacher 在 GPU 调用前被拒绝 |
| 仓库安全门禁 | 默认 dry-run；teacher 执行入口核实际全文件/尺寸及完整 receipt，防止 partial 资产误入 GPU 流程 |

完整版本与 wheels 见[CPU 历史验收](validation/environment-2026-11-30.md)，本次两处修复、源补丁 SHA、数值容差与实际结果见[GPU 验收记录](validation/gpu-environment-2026-11-30.md)。单卡通过不代表完整模型、四卡训练或性能验收。

## 历史证据与待完成事项

环境构建早期，`H100 GPU node` 的 H100 80GB HBM3（driver 580.95.05）已运行 Torch BF16 矩阵与 Torch SDPA 前反向，输出/梯度有限。这发生在完整 attention 安装前，仅是基础 Torch 历史检查；本次实际分配与新验收已另行记录在 GPU 验收文档中。

尚未完成：官方锁定 Diffusers 快照的全量获取（可选替代路线）、四卡容量与互联、20→40 训练保存/恢复、student 严格导出与视频推理、RBA 任务执行和正式质量/性能评测。没有模型训练或 benchmark 结果。

首次使用见 [USAGE 操作手册](USAGE.md)，包含进入环境、现有目录职责、后续资产/训练/导出/推理命令与默认产物。

## 接手顺序

1. 读 [AGENTS](../AGENTS.md)、[SERVER](SERVER.md)、[ENVIRONMENT](ENVIRONMENT.md)；每个远端 Bash shell 先 source 根 workspace。复用共享 prefix 和已有 wheels，避免重复编译/并发安装。
2. 新 checkout 先用 `tools/apply_source_patches.py --execute` 应用校验锁定的 FA3 varlen 兼容补丁；复用现有 checkout 则保持精确补丁状态，不能 reset 掉修复或允许其他未审查改动。
3. 固定转换teacher、单卡teacher视频与smoke文本已完成；正式数据/embeddings与独立launcher按[DATA](DATA.md)/[TRAINING](TRAINING.md)接续。四卡分配后核验容量/互联/NCCL，再按[DAY1](DAY1.md)完成训练闭环，依据实测冻结正式预算。
4. 正式 prompt 来源/许可、train/dev/final-test、judge 阈值、seeds 和预算须在候选结果可见前建立并冻结；当前 protocol 为 draft，8 条 smoke prompts 仅验证流程。

## 已有项目交付

一周 roadmap、四个技术章节、D/T/I/S 实验矩阵、报告/blog 结构、开源规范、任务所有权、协议与交接模板均已建立。Day 1 入口覆盖环境、纯文本预处理、四卡 smoke、恢复、导出和独立四步推理；默认计划不代表执行成功。

Scaffold 的历史验收见 [G0 记录](validation/scaffold-2026-11-30.md)。当前提交和工作树使用 `git log -1 --oneline`、`git status --short` 查询，作者沿用工作区 Nijikadesu 身份。

## ModelScope 原生模型资产（2026-11-30）

用户已授权从 ModelScope 下载 `Wan-AI/Wan2.1-T2V-1.3B`；已下载并通过全部文件大小与 SHA256 校验，目标为 `artifacts/models/Wan2.1-T2V-1.3B/`。固定 revision 为 `020b9e59db399efa534e408fb295b14a75700daf`，22 文件共 17,573,830,997 bytes。文件清单、下载脚本与日志在 `runs/modelscope-wan-download/`。这是 Wan 原生格式，不能替代 `configs/models.lock.json` 中锁定的 Diffusers teacher，也不表示文本预处理或训练门禁已通过。

验收：下载进程 exit 0，22/22 文件通过，完成于 `2026-11-30T13:29:09Z`。主模型 5,676,070,424 bytes、UMT5 11,361,920,418 bytes、VAE 507,609,880 bytes；其余为 tokenizer/config/license/README/示例素材。完整清单及官方逐文件哈希见 `runs/modelscope-wan-download/manifest.json`，结果见 `receipt.json`，最终日志见 `download-clean.log`。执行节点为 `CPU conversion executor (private identity retained in local evidence)`，未使用 GPU。

实际成功命令（Bash，项目根目录）：

```bash
source scripts/activate_project.sh
python3 -u runs/modelscope-wan-download/download.py > runs/modelscope-wan-download/download-clean.log 2>&1
```

下载器仅此进程直连 ModelScope，使用 TLS 校验、固定提交、分段续传和单实例锁；没有安装软件或更改全局代理。初次重启遗留实例造成临时文件异常，已停止相关实例并删除本次受影响的临时文件后重新下载；最终每个文件均匹配官方 SHA256，无残留 partial 文件。原始失败/重试日志保留在 `download.log`。未转换 Diffusers 格式、未加载模型、未运行文本预处理或训练。文档更新后 `PYTHONDONTWRITEBYTECODE=1 python3 tools/check_repo.py` 通过。

## Diffusers 转换资产（native-conversion-v1，2026-11-30）

已按用户授权完成离线 CPU 转换，保留原生模型。转换产物现已按用户要求从 `-Converted` 重命名为 `artifacts/models/Wan2.1-T2V-1.3B-Diffusers/`，旧占位目录已删除：46 个资产文件 / 17,567,096,954 bytes，另附完成 receipt。全部文件 SHA256 已固定在 `configs/wan_converted_assets.json`；转换来源和输入哈希见 `configs/wan_conversion.lock.json`。本机 ignored 的 `configs/local.env` 已将 `UF_MODEL_PATH` 指向该目录，Day 1 使用独立转换门禁，原官方快照门禁未放宽。

实际通过：825 transformer / 194 VAE / 242 UMT5 tensor 的严格加载与保存后精确一致性；三个组件 `from_pretrained` 离线重载，无缺失/多余/形状错误；三条中英文/空串 tokenizer 对照；UMT5 CPU 前向 `[3,8,4096]` 有限值；24 个真实 UMT5 block 的 FP32 masked/unmasked 对照在预设 `rtol=atol=1e-4` 内通过，最大绝对误差 0。转换、最终文本检查、数值检查、封存均 exit 0。83 项离线测试及六个默认计划通过。

原生精度保持：transformer/VAE FP32、UMT5 BF16。该版本不冒充官方 28.93 GB Diffusers 快照；正式运行需固定 `native-conversion-v1` 及对应 embeddings。当前 CPU 检查不代表 FastVideo 全模型 GPU、正式八条文本 Parquet 预处理或训练已执行。

详细命令、工具版本、执行节点、失败修复与原始证据见 [转换验收](validation/wan-conversion-2026-11-30.md) 和 `runs/wan-conversion/validation.json`。下一步是在单卡节点执行 `bash scripts/day1/preprocess_text.sh --execute`，之后再核验四卡并完成 smoke 闭环。

### 转换产物目录归一（2026-11-30）

按用户明确要求删除原标准路径的占位目录，并将转换产物原地重命名到标准路径。46 个资产的 inode、大小和 mtime 均未改变，manifest 和 receipt 字节保持不变；历史转换日志保留原执行路径。11 个参考文件移存 `artifacts/conversion-source/wan-reference-configs/` 供复现。已同步本机配置、模型锁、转换工具及 Day 1 门禁；门禁按模型锁中的转换资产位置选择，缺失 receipt 仍拒绝执行。证据：`runs/wan-conversion/path-migration.json`。未运行 GPU 任务。

目录调整后验收：84 项离线测试、六个入口 dry-run、静态检查及 `git diff --check` 通过；新路径的真实资产元数据门禁通过，保存的参考文件哈希与官方清单一致。未执行 GPU 或重新转换。

## 单卡真实文本预处理（2026-12-01）

八条 smoke prompts 已通过真实 FastVideo UMT5 GPU 编码，预处理 exit0；一个 Parquet 共8条 FP32[512,4096]，caption/ID、payload、有限值和零padding检查通过。真实训练reader在CPU world1/rank0适配下已读取1batch，embedding逐位保持不变；分布式sampler未验。证据见 [文本预处理验收](validation/text-preprocess-2026-12-01.md) 及 runs/text-preprocess-20261201/manifest.json。一条正常50步 Wan teacher 视频亦已生成并通过全77帧解码、规格和首中末帧目视检查；见 [teacher视频验收](validation/teacher-video-2026-12-01.md)。框架首次请求耗时67.55秒、不含初始化，非正式benchmark。用户明确四卡稍后安排，未启动训练或RBA。

## 正式准备证据（2026-12-01）

- 数据：Self Forcing固定revision f48227f5ec5bf61819d498ca2ae85d6480a892be，248221源prompts→5000train/8dev/32final；每主体625/1/4。词面去重/来源/许可/分布见DATA。独立重建8个split payload逐字节相同；完整文本不入Git。
- 正式入口：独立四卡dense DMD2 overlay和scripts/train_distill.sh，默认dry-run。实际执行要求正式data receipt、四卡preflight/NCCL、完整20→40闭环报告与实测预算，不复用smoke的100轮上限。
- NCCL：脚本、10项CPU测试与真实单卡拒绝门禁通过；未运行4rank collectives。证据runs/nccl-preparation-20261130T171834Z-12115/（ID为UTC；北京时间2026-12-01）。
- 源码与资产保持原始Wan teacher/student/critic初始化及锁定FastVideo+精确补丁；未运行训练、RBA、最终质量或性能评测，未push/发布。

5040条embeddings总任务exit0，train/dev/final-test各自receipt passed；5000/8/32行及81个Parquet的schema、caption/ID、payload、finite/nonzero/unique与真实CPU reader批次已验。数据共10,446,580,513 bytes，未触达512非零context上限；GPU最终0MiB/0%。来源与metadata绑定、源码快照、失败重试、重建对照及launcher真实CPU配置加载见[正式准备验收](validation/formal-preparation-2026-12-01.md)。正式预算protocol仍draft/pending；没有真实四卡通信或训练结果。

## 四卡集群入口（准备完成，未执行）

用户需要自行提交集群的启动脚本，新增scripts/cluster/run_four_gpu_smoke.sh及[CLUSTER说明](CLUSTER.md)。默认计划、Bash与5段内嵌Python语法、参数拒绝检查通过；静态复核已完成。入口执行NCCL/preflight/20→40smoke/export/infer，未在单卡准备节点实际执行；没有新的四卡PASS或训练结果。

## Local main privacy cleanup

The public source tree uses `WORKSPACE_ROOT` / `PROJECT_ROOT` and generic executor roles instead of private machine paths or hostnames. The generated conversion manifest is now ignored and remains available locally with its original bytes, preserving existing asset receipts. Weights, embeddings, logs, run outputs and third-party checkouts remain ignored. Third-party source identities are indexed by URL, immutable commit and patch hashes in `configs/upstreams.lock.json`.

The clean `main` is a new root snapshot: earlier private commits are not ancestors. A recovery bundle is retained only under ignored `runs/privacy-cleanup/`; local reflogs may still reference old history. No remote push or history garbage collection was performed. See [source privacy and dependencies](SOURCE_PRIVACY.md).

Cleanup validation: dependency-free regression and all configured dry-run entry plans passed; source-only export static checks passed without local assets/settings. The converted teacher receipt remains valid. Local audit results and logs are under ignored `runs/privacy-cleanup/`. No training process was started, stopped or restarted by this cleanup.
