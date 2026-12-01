# 实验协议与证据口径

本文定义 v0.1 的测量边界；机器可读协议由 [`configs/protocol.json`](../configs/protocol.json) 管理。当前环境准备、CPU/单卡检查与资产状态以 [STATUS.md](STATUS.md) 及原始证据为准；它们不代表下面的模型实验已执行。正式数据、质量阈值、总预算等未核验项必须保持 pending，不能为通过静态检查填造实测值。正式运行前先完成协议冻结。

## 1. 主实验固定项

| 项目 | 固定设置 |
| --- | --- |
| 基础模型 | 原始 Wan2.1-T2V-1.3B；teacher/student/fake-score critic 的初始化来源分别留证 |
| 蒸馏 | 双向四步 DMD2；不引入因果架构转换；不以公开蒸馏权重代替自己的训练 |
| 输出负载 | 77 frames，448×832，16 FPS |
| Teacher | guidance、采样器及训练参数沿用锁定 recipe，实际数值随配置归档 |
| Student 推理 | 四步、guidance=1；时间点/flow shift 与训练 recipe 配套，不能任意替换 scheduler |
| 训练硬件 | 四张 H100，记录具体容量、SXM/PCIe、互联、CUDA/driver、电源/频率设置 |
| 推理硬件 | 单张 H100 的单请求延迟；四个独立 worker 的吞吐单列 |
| 上游实现 | FastVideo/RBA 的精确 commit 由源码锁固定 |

Day 1 smoke 当前计划为 training seed=1000、inference seed=2026；这只是执行闭环，不能当正式模型质量基准。训练 batch、microbatch、梯累、分片、精度、优化器、student/critic 更新比必须随 run 保存。正式配置的 4000 outer iterations 是待成本验证的目标，generator update interval=5；不能把 outer iterations 直接写成 student 更新次数。上游 recipe 能运行不等于本仓库已验证。

## 2. 数据与 prompt 划分

| 划分 | 大小/用途 | 使用边界 |
| --- | --- | --- |
| `smoke` | 8 条独立手写 prompts | 仅验证预处理、反传、保存/恢复、导出和推理，不用于质量结论或正式调参 |
| `train` | 计划 5000–10000 prompts，实际大小与来源待冻结 | 用于 DMD2 在线生成；不要求真实视频作为主训练输入，但需记录来源/许可 |
| `dev` | 8 条固定 prompts | checkpoint 选择、候选快速质量检查与开发调参；必须承认样本量很小 |
| `final-test` | 32 条 prompts × 2 seeds | 最终配置冻结后一次性正式比较；不回流训练/RBA/调参 |

正式 prompts 按内容哈希去重，检查跨 split 重复和近重复；记录 prompt ID、来源、许可、清洗规则与 split hash。保证主体、运动、场景、镜头、长短描述有覆盖，不能只收集容易生成的展示样例。训练 text embedding 缓存也按 split 隔离，不能把 final-test 放进训练预处理输出。完整列表或受许可约束的数据放在既定数据目录；Git 只存允许公开的小体积协议与元数据。

`configs/protocol.json` 是配置入口；`data/protocol/` 用于运行时保存冻结的数据清单、hash 和来源记录。冻结记录至少包含版本、时间、执行者、数量、prompt manifest hash、seed list、评价脚本与阈值 hash。当前目录/清单是否已存在以实际文件为准。

Final-test 结果不得用于选 checkpoint、改 judge、改 tolerance 或挑 blog 样例。若测试暴露严重错误，应明确宣布该版失效，修复后创建新协议与新 holdout；不能反复查看同一测试集仍称一次性测试。公开样例索引与完整 test IDs 对齐，失败不得被悄悄排除。

## 3. 对照与消融

| ID | 条件 | 要回答的问题 |
| --- | --- | --- |
| D0 | 原始权重在配套四步流程上的训练前输出 | 诊断训练前状态；仅减步数不等于已蒸馏，不承诺其质量 |
| D1 | 自行 DMD2 蒸馏的各个 checkpoint | 观察验证质量与成本，按冻结规则选点 |
| T0 | 冻结的四卡 DMD2 训练 baseline | 训练 RBA 的原始执行任务与成本 |
| T1 | Training RBA 候选，相同训练语义/预算的验证 | 是否改善训练执行成本，是否保持训练轨迹和最终质量 |
| I0 | 原始 Wan 多步参考，计划 50 steps | 质量/采样成本参考；采样设置冻结，不与系统优化混为一谈 |
| I1 | 自有四步 student，未额外推理优化 | 自行蒸馏的推理 baseline |
| I2 | 同 I1 checkpoint，Inference RBA 候选与已测 pipeline 改动 | 同权重固定负载的端到端速度与质量 |
| I3 | 公开 FastWan 三步模型 | 仅作公开参考；不同权重/训练协议，不能算自己的蒸馏或等价实现收益 |
| S0 | I2 的一个单卡 worker 与四个独立单卡 workers | 独立测量多请求吞吐，不宣称单请求四卡加速 |

I0/I1/I2 是主报告的基本对照；T1 或 pipeline 无收益也保留负结果。I3 的三步时间表不能复制到自己的四步 student；若公开模型不能在同主负载下有效运行，单列其原始负载并放弃直接速度倍数比较。Pipeline 是 I2/S0 的半天 profiling 子任务，不另起大型 infra 主线。消融一次改变一个可解释因素；组合配置最终必须重新测量，不能把各自 speedup 直接相乘。

## 4. Training RBA：官方校准与独立验证

以锁定的 ResearchBoost-Agent `docs/judge.md` 和 judge 实现为准。此处规则来自该版本上游协议，不是任意简化的搜索打分：

1. 使用统计训练轨迹门禁时，baseline 先运行**至少 6 个 seeds**，估计并冻结标准差 σ；轨迹长度按官方 judge 执行，不默认等于每 seed 都重新跑完整 4000 iterations。
2. Candidate 使用 baseline 的第一个 seed 做配对短轨迹；按官方规定使用 **5–7 个 endpoints** 和 **3σ** 检查。
3. 最终性能检查遵循 **B–C–B**，三次运行使用独立进程，保留每次原始记录。
4. Baseline 统计、候选判定逻辑与阈值在候选结果可见前冻结。不得通过减种子、减少 endpoints 或放宽阈值后仍标记 official PASS。

项目建议 baseline seeds 为 `[1000,1001,1002,1003,1004,1005]`、candidate paired seed 为 `1000`；这是**待冻结的项目建议值，不是已核验的上游默认值**。正式执行前核对锁定 judge 是否允许配置及实际 seed 注入，保存最终列表。seed 不同的两条训练轨迹不能冒称 paired comparison。

官方 judge 的短轨迹 PASS 还需与真实 DMD2 训练验证分开：检查相同训练目标、数据顺序、精度、RNG、有效 batch、optimizer/EMA 状态、更新次数、有限 loss/梯度、可恢复 checkpoint，以及固定 dev prompts 的生成质量。训练更快但没有有效更新、改变目标或偷减工作量的候选无效。经过 judge 的候选不能自动视为长程稳定或最终质量无损。

## 5. Inference RBA：独立的 frozen judge

推理任务使用单独配置和输出目录。**不能把 training 的 σ/3σ 轨迹门槛直接套在视频输出上。** 在候选生成前冻结输入 prompts/seeds、checkpoint、步数/时间点、dtype、输出 shape、数值容差、质量阈值、预热与计时次数。

推荐 baseline/candidate 使用相同 prompt、初始 noise/seed 配对；具体 seeds 和容差由 inference protocol 独立冻结。实现需证明 seed 注入实际生效。数值或 perceptual tolerance 先由 baseline 重复执行、精度与允许算子误差决定，并记录 rationale；当前未测时保持 pending，不能先跑候选再调阈值使其通过。

推理候选至少需要：接口/shape/非有限值检查、冻结 judge 检查、固定 dev 视频质量核查、同条件端到端性能测量。不能修改 checkpoint、推理步数、尺寸、帧数、guidance 或评价规则来获得系统加速分数。若拟探索这些质量—速度选项，应建立新的独立实验，不纳入等价实现对照。

## 6. 计时、显存与吞吐

- **Cold start**：从干净进程启动，包括模型加载和首次编译；记录下载是否已预先完成，网络下载不混入 warm latency。
- **Warm latency**：模型已加载，按固定次数预热后计时；当前计划 16 个 prompts × 3 repeats，包含新 prompt 的 text encoding。报告实际样本量、P50/P90 和分布；不足时只能标小样本探索结果。
- **GPU timings**：使用 CUDA events 或明确同步边界；CPU wall time 使用单调时钟。不能只读异步 launch 时间。
- **End-to-end**：明确起止为已准备请求输入到 MP4 产物完成，包含 text encoding、denoise、VAE、编码；如排除任何阶段单独标注。
- **Memory**：区分 peak allocated、peak reserved 和进程显存；在一致的复位/测量方式下比较。
- **Throughput**：独立指定请求数、batch、并发、worker 数和卡数；报告 videos/s、frames/s、GPU-seconds/video。四卡吞吐不能写成单卡单请求加速。
- **Training performance**：固定 warmup、计时区间、有效 batch 和更新次数，报告 step time 分布、samples/s、峰值显存及完整训练 GPU-hours。
- **可比性**：每组 B/C 使用相同硬件、无同卡竞争；记录热状态、编译、缓存、功耗/频率，必要时按官方 B–C–B 检查漂移。

Judge 的预热、恢复、统计和重复进程必须与锁定协议一致；自定义最终 benchmark 的样本量不能替代官方 judge 要求。

## 7. 质量评测

保留未经筛选的同 prompts 配对视频，分别检查视觉质量、文本对齐、运动合理性、主体/背景一致性、闪烁及明显失败。对采用的自动指标固定模型/代码 revision、预处理、方向和聚合方式；评价模型下载与运行成本也计账。

可使用 VBench 的适用维度，但 32 prompts 的自定义子集只能标为自定义子集结果，不能称标准完整 VBench leaderboard score。小样本不使用不稳定的 FVD 数值证明质量无损。人工评价若只由作者执行，应公开这一限制；若加入多人盲评，记录人数、随机顺序、rubric、ties 与统计。

最终必须同时展示速度和质量；“loss 正常”“judge PASS”“seed 一样”都不能单独证明生成质量等价。没有达到预先冻结质量门槛的候选，应拒绝或作为明确标注质量代价的实验结果。

## 8. 成本与预算

运行前在 protocol 中设置训练迭代/总时长、RBA trial 数和 timeout、judge GPU-hours、评测样本数、存储上限，以及停止条件。当前 RBA 训练计划窗口 8–12 小时、推理 4–6 小时，pipeline 最多 4 小时；这些是计划窗口，不是已消耗 GPU-hours，也不是已证明足够的完整 judge 预算。必须先测单次成本并把校准/候选/最终验证计入；预算空缺时不能启动无人值守搜索。

Training RBA 成本至少为：

```text
baseline 多seed校准 + 全部candidate配对短轨迹
+ 最终B–C–B重复运行 + 预热/恢复/统计
+ 独立训练质量验证 + 失败/OOM/超时运行
```

按实际 seed 数计算，不能只计一次 candidate。Inference RBA 单独计校准、候选、编译、预热、最终计时和质量评测。共享 baseline 校准时说明复用依据与 protocol hash；改变 workload/judge 后不能继续沿用旧 σ 或容差。

记录总 wall time、每阶段实际占用卡数×时间、GPU-hours、teacher 在线采样、存储、agent token/API 成本。四卡执行两小时为 8 GPU-hours；`nvidia-smi utilization` 不是 GPU-hours。所有成本标 `measured` 或 `estimated`，报价/估算不能写成账单实付。

## 9. Run manifest 与日报

运行 manifest 需关联以下语义字段；实际键名和验证以仓库 schema/示例为准：

- schema/protocol version、run ID、任务类型、执行模式和状态、owner、起止时间、退出码。
- 完整命令、工作目录、Git HEAD/dirty diff、全部上游 commits、环境版本和硬件。
- 配置内容/hash、数据 split/hash、模型/teacher/student/critic/checkpoint revision/hash、seed list。
- RBA baseline/candidate revision、judge 源码/配置 hash、校准统计、判定与成本。
- raw stdout/stderr、metrics、checkpoint、视频、profile 和图表源文件路径及必要 hash。
- wall time、GPU-hours、API/token/存储成本，估算/实测标记、失败原因和验收结论。

日报只引用 manifest 并更新 [STATUS.md](STATUS.md)，不凭手写数字生成结论。`dry_run` 只能证明命令构造与静态契约；`executed` 不自动意味着 `validated`。示例 manifest 和 synthetic fixtures 必须明确标示，不能作为性能数据。

## 10. 冻结与变更

进入正式 RBA 前冻结源码、baseline、judge、种子、工作负载、候选权限、成本上限和判定阈值。进入 final-test 前再冻结 checkpoint、最终配置和评分脚本。每次变更写入 TASKS/决策记录并新建 protocol version，重跑受影响比较，保留旧记录。环境兼容性检查、历史 Torch smoke 与正式模型实验分别归档；当前实际结论见 [STATUS.md](STATUS.md)，不能把环境检查结果写成四卡训练或正式质量/性能结果。
