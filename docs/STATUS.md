# 当前状态

## 当前里程碑

**核心源码整理（2026-12-23）**：训练与推理优化、消融启动器、评测和图片导出脚本及配套文档纳入版本控制；本次离线检查 134 tests，1 skipped，其余通过。模型、数据、运行产物保持忽略；第三方依赖保持锁定索引方式。

**独立帧图片包完成（2026-12-17）**：按用户最新要求取消拼图交付，全部 32 prompts × 2 seeds × teacher/student 五模型 × 四帧，共 1280 张原尺寸 PNG 已打包。无文字、缩放或裁剪，按 case/seed/模型分目录并附 prompt.txt。`artifacts/presentation/raw-evaluation-frames.zip` 的 CRC 及解码 RGB 一致性校验通过；证据：`runs/heldout-eval-v2/raw-frames-validation.json`。

**全量极简配图完成（2026-12-17）**：按用户新要求，64 个已测 prompt/seed 全部重排，仅保留步数列标、帧号行标与底部完整 prompt。全量 PNG/ZIP、64 页 PPT 与离线浏览页位于 `artifacts/presentation/heldout-minimal/`；1280 个帧块逐像素一致，未修改视频或指标。报告已改用极简配图。

**报告配图完成（2026-12-17）**：已生成 teacher 与 1/2/4/10 步的 64 组同 prompt/seed 时序对照、8 组固定分层正文样本、agent 局部对照及效率/质量图，共 13 页图片型 PPT。原尺寸帧、PNG、SVG/PDF、图注、离线图集与 ZIP 均在 ignored `artifacts/presentation/heldout-v2/`；源视频哈希、图像解码和 PPT 结构检查通过，见 [带配图报告](HELDOUT_EVALUATION_V2.md)。

**四模型优化前后评测（2026-12-15，完成）**：1/2/4/10 步第 4000 轮非 EMA student，共 512 视频生成及优化后 256 视频评分完成；效率与质量分别报告，源码/协议哈希和同卡身份复核通过。见 [四模型结果](HELDOUT_EVALUATION_V2.md)。

**1/2/4 步冻结测试集评测完成（2026-12-14）**：32 prompts × 2 seeds × 3 模型，共 192 视频全帧解码与评分通过；同一单 H100 请求中位数 3.541/4.134/5.359 秒，CLIP 均值 0.3077/0.3215/0.3214。32 条 prompt 均超过 CLIP 77-token 上限，因此仅表示前段文本匹配，不是整体画质等价证明。全部为非 EMA 第 4000 轮 student，见 [评测报告](HELDOUT_EVALUATION.md)。

**步数消融 checkpoint 核验与清理（2026-12-14）**：1/2/4 步的 checkpoint-4000 与 10 步的 checkpoint-400 均通过完成标记、rank RNG、DCP metadata 及分片索引范围核验。10 步实际已启动，在保存 checkpoint-600 时失败，该目录不完整。按用户授权删除 1/2/4 步各自的 checkpoint-3600、3800，以及 10 步的 checkpoint-200、损坏的 checkpoint-600，共 8 个目录 / 263,481,089,132 bytes；删除前后保留文件的清单、大小与修改时间一致。清理清单、少量元数据归档及执行日志位于 `runs/checkpoint-cleanup-20261214T040909Z/`；归档不含模型权重，不能恢复已删除 checkpoint。现有 10 步入口加 `--resume` 将选择 checkpoint-400；本次未启动训练。

**四卡收尾修复 v2（2026-12-13）**：2 步已完成 4000 轮并保存完整结构的四 rank checkpoint，W&B 收尾失败令 10 步未启动。上一版清空 project_name 会被解析器补回 fastvideo，原修复结论撤回。现改为显式 trackers=[none]，新增只跑剩余 10 步入口；CPU 回归覆盖实际配置归一化、tracker 构建与 finish。旧产物保留，新目录 v2；未启动训练。见 [恢复说明](STEP_ABLATION.md)。

**四卡步数消融入口（2026-12-12）**：新增 2→10 步串行入口，4 卡 × batch 1 × 累积 1，每组 4000 轮，独立目录保留完整状态。尝试清空 tracker project_name 和 trackers；实际运行证实该方案无效，由上方 v2 修复取代。未启动训练，见 [启动说明](STEP_ABLATION.md)。

**旧启动器对齐复核（2026-12-11）**：两卡消融配置已与用户实际旧启动器及已完成四步 runtime 逐字段比较，仅 8 个预期字段不同；补齐执行环境与日志设置。旧入口 prepare-only 已验证，未启动训练。证据见 `runs/step-ablation-script-validation/launcher-alignment.json`。

**课程步数消融脚本（2026-12-11）**：两卡串行 1/2/10 步独立训练入口已实现，保持有效 batch=4，每组4000 outer iterations，输出三个独立最终 checkpoint，支持显式恢复与失败停止。默认 dry-run；本次未运行 GPU 训练，真实两卡容量/累积/恢复尚待验收。见[启动说明](STEP_ABLATION.md)。

**允许微小数值误差的推理优化（2026-12-11）**：VAE 归一化/SiLU/BF16/布局融合与既有 DiT 残差组合，独立对照 **5.3176 → 4.4557 秒，1.1934×，耗时下降 16.21%**。未严格达到 1.2×；基线漂移 1.536%，latent 精确，最差视频 PSNR 57.897 dB、SSIM 0.9999853，每请求 580 次融合、零回退。四组画质对照已落盘，峰值 allocated 显存 31.149 → 29.516 GiB；默认入口不变。见[设计与证据](validation/inference-numeric-fusion-2026-12-11.md)。此前 1.0658× 是更严格的逐位一致路径，单独保留。

**推理优化续轮完成（2026-12-11）**：VAE 融合 + DiT 残差/布局融合，相对同卡原始四步 student **5.28619 → 4.96001 秒，1.0658× / 耗时下降 6.17%**。残差项独立 B–C–B 增量 1.0400×，参照漂移 0.335%；四进程共 44 次精确输出通过，1,320 次实际残差融合、零回退。正常入口不默认启用。见[续轮设计与证据](validation/inference-residual-2026-12-11.md)。

**推理侧瓶颈优化（2026-12-11）**：单 H100 四步 student 的 VAE 归一化后乘加融合通过独立 B–C–B，完整请求中位数 5.28648 → 5.14089 秒，**1.0283× / 耗时下降 2.75%**，基线漂移 0.51%。33 次请求 latent、原始解码张量与视频 RGB 精确一致。首次编译/形状检查有额外开销，常规入口未默认启用；基线与候选完整 trace 已校验归档，126 项离线测试、入口计划和静态检查通过，GPU 实验已退出。见[推理优化记录](validation/inference-optimization-2026-12-11.md)。

当前有效训练加速设计、核心启发与 Agent 优化轨迹，统一见[训练加速设计汇总](TRAINING_ACCELERATION.md)。

**训练优化续轮完成（2026-12-11，候选未采纳）**：guarded EMA snapshot reuse 通过 825 形状 × 10 次组件比较，以及对原始重复基线的十轮梯度/参数/Adam/EMA/RNG 精确诊断；真实短测保留 15 次 EMA 更新，4 次快照拷贝、11 次复用。现有组合 7.39370 → 候选 7.38671 秒/轮，仅 0.0946%，未达 2% 门槛，未追加长测或修改已选配置。两份第5/6轮 trace 已校验归档，显示传输减少但没有可确认的净提速；队列已完成。继续保留前轮 1.3579× 结果，见[续轮证据](validation/training-rba-loop-2026-12-11.md)。

**训练优化复验完成（2026-12-10）**：async EMA + student/critic 双角色 FA3 attention 缓存通过单 H100 独立 B–C–B：9.79161 → 7.21100 秒/轮，**1.3579×，耗时下降 26.36%**。三组各 125 轮，稳定性、时钟、独占和工作量门禁通过；重复五轮确定性诊断的梯度/参数/Adam/EMA/CPU与CUDA RNG 全部一致。两份典型 trace（第5轮 student 更新、第6轮 critic-only）已压缩归档并校验原始哈希。GPU allocated 峰值约 53.26 → 57.27 GiB，新增固定页主机缓冲约 5.68 GB。仅代表排除保存/验证的单卡稳态；四卡、恢复和完整质量仍待验收。队列已完成，正式默认配置未改，保留其他项目优先级。见[本轮报告](validation/training-rba-loop-2026-12-10.md)及 `runs/rba-loop-20261210/evidence-index.json`。

**持续训练 infra 优化（2026-12-06，进行中）**：用户明确授权单卡优化 loop。异步 EMA 已通过组件与五轮完整状态诊断；较长 B–C–B 测量全部完成，但基线中位数从 9.825 变为 11.042 秒，候选为 7.460 秒，窗口稳定性门禁未通过，暂不能验收最终加速比。延后范数读取、FSDP 驻留、无梯度 residual 融合和四 block 保留增益不足 2%；独立拷贝流无收益；更激进 block 保留触及 OOM。参考 Faster-SelfForcing，critic 30 层 FA3 attention 输出缓存已通过五轮完整状态诊断及 15 轮真实执行；均值 7.650 秒，相对早期 async 短测仅约 0.14%，未达 2% 采纳门槛，暂不启用。双角色缓存五轮数值检查通过，但速度筛选被其他项目并发占用 GPU 干扰，在加载时 OOM；不据此拒绝候选。后续 B–C–B 被空闲门禁拒绝，未计时。当前 GPU UUID 已变化，需独占时段重新取得同设备 async/双角色筛选及最终对照。原基线、正式配置与上游源码保持不变，未启动四卡或正式长训。见[优化 loop 记录](validation/training-rba-loop-2026-12-06.md)。

**训练 RBA 开发验证（2026-12-06）**：用户授权查看 RBA 并尝试加速既有 DMD 训练，历史准备阶段的“不运行 RBA”不再描述本任务。已读取锁定版 RBA，完成真实单 H100 两阶段 profile；EMA 异步拷贝候选通过 825 张量形状 × 3 次逐位一致性检查，独立 B–C–B 单卡短测已全部 exit 0：基线 9.736 秒/轮、候选 8.782 秒/轮，观察到耗时下降 9.80%（不含保存/验证事件）。15 次真实 EMA 更新无回退，额外固定页主机内存约 5.68 GB；完整训练 baseline loss 本身不逐位复现，不能宣称 whole-training 数值 PASS。正常训练配置与上游基线未改。用户确认先完成单卡验证、四卡稍后提供；四卡整体提速及官方 judge 尚未验收。见[训练优化记录](validation/training-rba-2026-12-06.md)。

**Student 导出与独立验证（2026-12-06）**：已确认既有正式 run 到达 4000 轮并保存 checkpoint；退出错误发生在 tracker 收尾。非 EMA student 已完整导出，825 个张量通过 Diffusers 全量加载和官方 DCP reader 逐项一致性验证；单 H100 六次独立推理与视频解码全部通过。Student 四步请求中位数 7.68 秒，teacher 50 步为 67.42 秒（8.78×）；含进程启动加载则为 157.64/217.12 秒（1.38×）。这是单提示词 smoke，不代表正式画质或常驻服务评测。下文准备阶段的 pending 描述为历史状态，当前证据见[导出与对比记录](validation/student-export-comparison-2026-12-06.md)。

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

## DMD run inspection (2026-12-01; supersedes earlier pending-training status)

The formal run reached 4000 iterations and saved its final checkpoint/validation videos, then exited with code 1 in W&B tracker summary finalization. Three retained checkpoints passed structural checks and all eight final validation videos decoded successfully. At that inspection, full restore, standalone export and quality evaluation remained unverified; the later student export/inference evidence is recorded above. See [DMD postmortem](validation/dmd-run-postmortem-2026-12-01.md). No training was restarted or source patch applied during this inspection.
