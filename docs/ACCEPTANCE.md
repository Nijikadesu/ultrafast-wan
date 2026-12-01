# 验收门禁

每一项验收必须提供文件、日志或 run manifest；没有执行证据时标为 pending。静态通过、命令 dry-run、真实运行成功和测得有效加速是不同层级。当前环境阶段与实际执行结论见 [STATUS.md](STATUS.md)；本页的条件清单不预判进行中的 GPU preflight 结果。

## G0：Scaffold 历史验收

以下勾选记录 G0 当时的范围；后续源码获取、环境安装和兼容性检查的进展由 STATUS 及对应证据维护，不回写成 G0 当时已执行。

- [x] 目录、README、AGENTS、任务看板、状态、协议、来源与 Day 1 文档齐全，链接可解析。
- [x] FastVideo 与 RBA 使用源码锁中的精确 SHA；锁文件写明仅元数据核验，未伪称 checkout/runtime validated。
- [x] Runtime scripts 默认 dry-run，产生副作用须显式 `--execute`；不存在 import 即安装/下载/训练等行为。
- [x] 配置载入、命令构造、协议基本字段和 manifest 示例通过依赖无关检查。
- [x] 不同数据划分和 `smoke only` 标识明确；正式数据/阈值/预算未冻结时保留 pending。
- [x] 没有安装环境、下载权重/数据、启动 GPU/RBA、push 或发布；无凭据、模型/环境/缓存入仓。
- [x] TASKS/STATUS 列出实际检查命令、结果、owner 和待执行门禁；dry-run 不写成 GPU PASS。

G0 通过后可以称“仓库 scaffold 完成”，不能称“蒸馏跑通”“训练加速成功”或“模型已发布”。

## G1：环境与完整资产分层验收

CPU、单卡与四卡训练准备分别留证。CPU 和单卡已有 [实际验收](validation/gpu-environment-2026-11-30.md)；四卡与完整资产仍待完成。只有实际结果与日志经协调者核验后才更新相应清单；不能因设备可见、任务开始或上一个层级通过而自动勾选下一层。

### G1-CPU：共享环境与源码

- [x] 使用 Bash 并加载 `${WORKSPACE_ROOT}/activate.sh --keep-proxy`；真实 HOME 与 workspace 设置未改。
- [x] 上游 checkout HEAD 与 lock 相符；共享 runtime/build 路径、依赖精确版本、编译器与环境记录可追溯。
- [x] CPU imports、版本与 editable origin 检查具有实际证据；明确 `gpu_checked=false`，不据此声称 GPU kernel 可运行。

### G1-SINGLE：单张 H100 环境兼容性

- [x] 记录实际分配的单卡节点、H100 型号/容量、driver 与 CUDA；不能以历史节点记录代替本次分配。
- [x] 在该 H100 上实际执行 native kernel 与 FA2/FA3 的对应检查，按 ENVIRONMENT 区分 native forward-only 和 attention 前反向范围。
- [x] 保存单卡 preflight 的完整退出状态、JSON 与原始日志；开始运行或部分检查通过不等于整项 PASS。

### G1-4GPU+ASSETS：四卡训练准备

- [ ] 四张 H100 的可见性、容量、互联与所需分布式最小检查在实际训练环境验证；单卡通过不替代这一项。
- [x] 原始 teacher 的 revision、许可、完整文件与 hashes 清单可追溯；native-conversion-v1全量资产已验收，真实单卡smoke embeddings与teacher视频另有证据。
- [ ] 环境安装、完整模型/数据获取及准备均在对应授权范围内，执行日志、磁盘空间与失败成本保存。

G1-SINGLE 通过只代表已验证的单卡环境范围。G1-4GPU+ASSETS 和下面 G2 的四卡训练闭环必须另行完成。

## G2：自行蒸馏闭环

- [ ] Teacher/student/critic 初始化均能追溯到原始 pretrained base；未用公开少步模型冒充自有蒸馏。
- [ ] 四卡、77 frames、448×832 的真实短程训练完成，发生有效反传和 optimizer 更新，loss/梯度无非有限值。
- [ ] 保存 checkpoint，验证恢复训练；导出 student 并完成匹配四步 scheduler 的真实视频推理。
- [ ] 输出视频的尺寸、帧数、FPS、可解码性和非空内容已检查；记录 seed 与完整命令。
- [ ] 实测 step time、峰值显存和 GPU-hours；预算预测根据实测调整。

完成 G2 仅表示训练执行闭环。Smoke 的 8 条 prompts 不能证明正式质量；要宣称完成正式蒸馏，还需正式数据协议、训练结束/选点依据和 dev/final 结果。

## G3：Training RBA

- [ ] 原始训练 baseline 已实际运行；训练任务、batch/精度/更新次数等语义冻结。
- [ ] 锁定 judge 文件和配置 hash；使用统计轨迹门禁时完成至少 6 baseline seeds 的校准并冻结 σ。
- [ ] Candidate 使用 baseline 首个 seed 配对，按官方 5–7 endpoints / 3σ 判定；保存所有原始记录。
- [ ] 最终 B–C–B 由三个独立进程执行，未缩减协议后冒称 official PASS。
- [ ] 候选没有修改 judge/baseline/数据划分；hash 与 diff 复核通过。
- [ ] 在真实训练中另查稳定性、checkpoint 和 dev 视频质量；没有用短轨迹 PASS 替代最终训练质量。
- [ ] 校准、candidate、最终检查、验证、失败和 agent API 成本均有记录。

无收益或未通过也可以作为完整负结果交付，但不能写成训练加速成功。

## G4：Inference RBA 与 pipeline

- [ ] 使用固定自有 checkpoint、四步、CFG=1 和主工作负载；baseline/candidate 输入配对。
- [ ] 独立冻结推理 judge、数值/质量阈值和计时规则；没有套用训练 σ 作为视频质量阈值。
- [ ] 保存 judge 结果及视频质量证据，候选未偷改步数、帧数、尺寸、权重或评分规则。
- [ ] Cold/warm、kernel/DiT/end-to-end、单卡延迟/四 worker 吞吐分别测量和标记。
- [ ] 有实际同步边界、样本量、P50/P90 和显存口径；最终优化组合重新测过。
- [ ] Pipeline 工作不超过半天，改动来自 profile，并用端到端结果验收；没有把 kernel speedup 当整管线 speedup。

## G5：最终实验与技术报告

- [ ] 正式 train/dev/final-test 去重且有来源、许可、hash 和 frozen protocol；dev=8，final=32×2 seeds。
- [ ] Final-test 在 checkpoint、配置、评价脚本冻结后运行，未用于调参或挑选 checkpoint。
- [ ] 至少包含原始 base、自有四步 student、同 checkpoint 优化版的真实对照；不比较不一致的负载后宣称等价加速。
- [ ] 六项主要图表能追溯 manifest 和原始日志；样本量、指标方向、成本与质量代价完整。
- [ ] 训练 RBA、推理 RBA 各自结论成立；不成立时明确写负结果或未完成。
- [ ] 报告包含四个技术主章节，说明工程复现贡献和适用限制；小样本子集不冒称完整标准榜单。

## G6：公开发布准备与发布

- [ ] Quickstart 在目标环境真实复现，安装/权重/数据要求清楚；保留 tested/unverified 区分。
- [ ] 许可证、上游版权、引用、权重与数据条件逐项核对；新增代码许可不覆盖上游。
- [ ] 凭据/私有路径/大文件检查完成，公开 manifest 脱敏；不提交缓存、环境、权重或受限数据。
- [ ] README、blog、report 中性能数字与证据一致；无未证实的 ultra-fast、实时、无损或 SOTA 主张。
- [ ] 发布目标与内容可审查，取得对应 push/上传/发布授权后再执行；发布成功要保存真实 URL/revision。

G6 分为“准备完成”和“发布完成”；本地 commit 不代表已 push、开源或上线。当前没有发布授权，也没有外部发布结果。

## G1-PREP：正式训练前准备（2026-12-01）

- [x] 固定公开prompt来源revision/字节/SHA及该版本许可；数据license和代码license分开。
- [x] 5000/8/32分层划分、来源行号、prompt/split hash与词面去重留档；独立重建逐字节一致，明确不是语义均匀保证。
- [x] 5040条真实单GPU UMT5 embeddings分别完成，全部行审计与各split实际reader批次通过，独立receipt出具。
- [x] 正式配置/launcher独立于smoke，默认dry-run并拒绝未就绪protocol；总outer目标/更新比例/恢复/保存/验证/预算明确。
- [x] NCCL脚本具有4唯一H100/设备绑定/多collective数值/超时/清理/报告门禁；CPU tests和真实单卡拒绝通过。
- [ ] 真实四卡preflight/NCCL和formal-data分布式短验证通过。
- [ ] 真实20→40训练/恢复/导出/四步student视频通过，实测容量/成本后预算protocol ready。

本轮只完成CPU/单卡准备；后两项等待四卡和后续执行授权，不能勾选或启动正式训练。整体实验/judge仍未冻结，数据冻结不等同RBA或最终评测ready。
