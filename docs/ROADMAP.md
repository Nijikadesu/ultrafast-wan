# 一周执行路线

本项目由一人完成，使用四张 H100，将 Wan2.1-T2V-1.3B 的四步双向 DMD2 蒸馏、训练性能优化与推理性能优化整理成可复现的课程技术报告、开源代码和 blog。当前已完成环境、完整转换权重、单卡文本与 teacher 验收；本轮已完成正式数据、5040条单卡 embeddings、正式 launcher 和 NCCL 脚本准备。四卡 smoke、正式训练与性能收益尚未执行，本文性能和质量均为待验证目标。

## 范围与固定工作负载

- Teacher、student、fake-score critic 均以原始 Wan2.1-T2V-1.3B 为起点，不把公开少步权重接入冒称自行蒸馏。
- 固定主工作负载为 77 frames、448×832、16 FPS，四步 student、CFG=1；teacher 的 guidance 和采样设置以锁定的上游 recipe 为准。
- 四卡用于训练分片和并行独立实验。单请求推理主结果使用一张 H100；四个独立 worker 的吞吐另报。
- 训练 RBA 和推理 RBA 分别验证，baseline、judge、预算与输出分开管理。
- Pipeline 优化最多半天，围绕 profile 中的实际瓶颈。v0.1 不做新蒸馏算法、因果模型转换、VSA 联合训练、FP8 训练或单请求多卡并行。

## 逐日计划与退出条件

| 日期 | 主要工作 | 可交付证据 | 继续条件／止损 |
| --- | --- | --- | --- |
| Day 0：已完成 | 仓库、环境、完整转换权重和单卡 teacher/text 检查 | 来源/哈希、单卡验收、teacher 视频 | 不把单卡通过当作四卡训练通过 |
| Day 1 | 四卡分配后做 NCCL 检查与 DMD2 20→40 smoke；原模型单卡推理已完成 | 源码 SHA、环境与硬件记录、首个真实训练 checkpoint、原始日志 | 当天必须形成能反传、保存、恢复、推理的闭环；失败时先定位环境/recipe，不开始搜索 |
| Day 2 | 测量并冻结四卡训练基线与正式预算；可限时开展训练 RBA，通过后或采用稳定基线启动正式训练 | baseline manifest、step-time/显存、judge、候选与基线配对验证 | RBA 为可选限时窗口，含验证共 8–12 小时；不阻塞正式基线，最迟 Day 3 上午用已验收候选或稳定基线启动 |
| Day 3 | 持续正式蒸馏，按固定 dev prompts 检查各 checkpoint；CPU 侧准备评测和报告 | 自有 checkpoint、训练曲线、固定验证样例与 GPU-hours | 正式训练先设约 36 小时上限，按实测确定迭代数；无稳定 RBA 收益时不阻塞训练 |
| Day 4 | 固定训练 checkpoint；建立推理 baseline；开展独立推理 RBA | 同权重、同输入推理结果，速度和质量记录 | 候选不得通过改步数、分辨率、帧数、checkpoint 或质量评分规则获得伪加速 |
| Day 5 | 完成半天内的 pipeline 子任务及组合回归；中午冻结权重/配置并运行最终评测 | paired runs、耗时分解、延迟/吞吐/质量矩阵、失败样例、final-test manifest | 中午起停止功能开发；final-test 不回流调参，剩余时间只补证据与修复交付问题 |
| Day 6 | 写完整技术报告与 blog，核查图表、原始日志与复现说明 | 主要图表、报告与 blog 初稿、命令复现审核 | 所有图表可回溯 raw logs；缺失项明确写未测 |
| Day 7 | 第二人视角复现检查、清理公开内容、完成课程材料和发布准备 | README quickstart、报告、blog、配置、日志摘要、license 与来源 | 上传/push/发布属于独立授权步骤；本阶段不自行执行 |

## 三层交付，不以单个实验决定成败

1. **最低完整交付**：自己的 DMD2 训练闭环及 checkpoint、可靠的固定工作负载基准、训练/推理 profile、可复现技术报告和仓库。
2. **目标交付**：完成训练和推理 RBA 的独立验证，记录有效配置与失败配置，发布同条件速度—质量证据。
3. **加分项**：有证据的 pipeline 优化、四 worker 吞吐或第二工作负载。主交付未完成前不启动。

## 资源管理

先以短程训练和原模型推理的实测耗时排预算。配置中限制训练迭代数、RBA trials、每轮 timeout、评测样本数和总 GPU-hours；训练、teacher 采样、judge、编译、失败运行、最终评测分别记账。四卡连续使用一周的理论上限为 672 GPU-hours，不能把理论上限当可用余额或计划消耗。

安排训练时优先保证主 recipe 闭环。独立评测可分散到空闲卡，但同一性能测量期间禁止同卡混跑。不要让并行 judge、视频编码或下载干扰性能实验。

## 改变计划的规则

所有超出范围的想法先记到 [TASKS.md](TASKS.md) backlog。改变 baseline、judge、数据划分、随机种子策略或主工作负载，必须产生新 protocol version、说明原因，并重新做受影响的对照。完整验收见 [ACCEPTANCE.md](ACCEPTANCE.md)，实验细则见 [EXPERIMENTS.md](EXPERIMENTS.md)。

## 当前接续路线（2026-12-01）

用户本轮授权的是不依赖四卡的准备，明确不启动正式训练。按最新 CLI 会话路线：已验收资产与单卡 teacher/text → 正式数据/embeddings/launcher/NCCL 脚本准备 → 四卡通信和 20→40 smoke → 实测冻结预算 → 正式 DMD2 基线。Training RBA 可在已验证 baseline 后限时尝试；Inference RBA 和 pipeline profile 后置。

正式数据使用 Self Forcing 固定版本公开扩写文本的 5,000/8/32 子集，每主体类 625/1/4，种子20261201。来源、许可、启发式分层与实际分布见 [DATA](DATA.md)。我们复用数据来源，不复现其约25万prompt规模、14B teacher 或因果训练。

[正式训练入口](TRAINING.md)独立于1–100轮 smoke，并保留默认dry-run；4,000 outer iterations只是可配置目标，36小时/144 GPU-hours是待实测核定的计划上限。缺四卡preflight、[NCCL](NCCL.md)、真实smoke闭环及实测预算时不能正式execute。参数、数据冻结与全部脚本通过不等于训练完成。
