# 训推架构与模块边界

主线采用 FastVideo 的原始 Wan2.1-T2V-1.3B 双向四步 DMD2 recipe。源码 revision 的唯一来源是 [`configs/upstreams.lock.json`](../configs/upstreams.lock.json)，不能在实验途中追踪移动的 `main`。本地仓库负责配置、包装、协议、结果归档和分析，上游训练/推理引擎保留自己的来源与许可。

```mermaid
flowchart LR
    P[冻结的 train prompts] --> T[FastVideo DMD2 training]
    B[原始 Wan1.3B base] --> T
    T --> C[自己的 checkpoint]
    C --> I[固定四步推理 pipeline]
    D[开发验证 prompts] --> I
    I --> V[质量与性能验证]
    RT[训练 RBA · 适配待实现] --> T
    RI[推理 RBA · 适配待实现] --> I
    F[冻结 final-test] --> E[最终评测]
    C --> E
    V --> S[配置与 checkpoint 冻结]
    S --> E
    E --> M[manifest / 原始日志 / 图表]
```

## 1. DMD2 training

- **Teacher**：原始 pretrained base、冻结参数，通过带 guidance 的预测提供目标分布信息。
- **Student / generator**：也从原始 pretrained base 初始化，在四步生成轨迹上训练；最终推理使用 CFG=1。
- **Fake-score critic**：从 base 初始化并更新，估计 student 生成分布的 score；与 teacher 构成 DMD 梯度，不默认等同于 GAN discriminator。
- **数据**：主训练读 prompts 并在线生成需要的样本。Prompt-only 不等于无数据、无 teacher 计算或无存储成本。
- **四卡执行**：跟随锁定 recipe 的 HSDP/FSDP 分片策略，shard size=4；开启与 recipe 匹配的精度、gradient checkpointing 和梯度累积。
- **检查点**：原始恢复 checkpoint 与推理导出的 student 权重分开；记录 step、EMA/非 EMA、optimizer 保存情况、导出命令和文件 hash。

训练 seed、采样时间点、FlowMatch scheduler、teacher guidance、student/critic 更新比与有效 batch 均是实验语义。改动这些项必须记录，不能仅以更低 step time 判断训练等价。

## 2. Two separate RBA tasks

| 项目 | Training RBA | Inference RBA |
| --- | --- | --- |
| 输入 | 已跑通的固定 DMD2 baseline | 固定自有 checkpoint 的推理 baseline |
| 目标 | 在有效训练语义下改善运行性能 | 在质量门槛下改善固定负载推理 |
| 可探索范围 | 允许的执行实现、kernel、内存与通信配置 | attention、编译、驻留、算子和可复用 pipeline 实现 |
| 不可变项 | judge、数据划分、目标训练任务、结果可见后的 baseline | judge、checkpoint、分辨率、帧数、步数、CFG、评价输入 |
| 结果 | 官方 judge 证据 + 真实短程/正式训练验证 | 冻结推理 judge 证据（标明适配范围）+ 同输入端到端质量/性能验证 |

RBA 输出的候选必须留存 diff、基线/候选 revision、judge 原始结果和成本。官方 judge 的 PASS 只证明其覆盖范围内通过；不能替代完整训练稳定性、视频质量或端到端 pipeline 测量。两套任务不能共享可变工作目录或将一套得分写成另一套收益。

## 3. Inference pipeline

```text
request → tokenize / text encode → four-step denoise → VAE decode → video encode → response
```

固定主负载为 77 frames、448×832、16 FPS，使用训练所匹配的四步调度配置。FPS 是视频播放/编码设置；生成速度另外以秒/视频、帧/秒和请求吞吐测量，不能混为实时生成。

模型常驻和重复调用是默认的 warm 模式；首次加载/编译另测 cold 模式。缓存只能在输入和 key 完全正确的条件下复用；报告区分固定重复 prompt 与不同 prompts。只缓存 benchmark 答案或候选专用测试结果属于无效实现。

主性能结果在单卡、无同卡竞争条件下测量。四卡部署指四个独立单卡 worker，吞吐与单请求延迟分开。v0.1 不实现 tensor/sequence parallel 的单请求多卡推理。

## 4. Protocol and evidence layer

`data/protocol/` 用于存放将来冻结的正式 protocol、小体积 prompt ID/许可元数据/划分 hash；实际数据与缓存不入 Git。当前 smoke prompts 单独标记，不替代正式 protocol。最终测试清单由评测执行者保管，训练、RBA 和 checkpoint 选择过程不能读取其输出。

每次运行生成 manifest，关联 config、源码、数据和权重 hash、硬件、命令、seed、judge、状态、成本、原始日志和产物。日报仅汇总 manifest，不手工编造 benchmark 表。具体 schema 以仓库实现为准，必需字段见 [EXPERIMENTS.md](EXPERIMENTS.md)。

## 当前边界

以上为目标架构与接口约束。当前 CPU 和单 H100 环境验收已通过：依赖安装、锁定源码与精确兼容补丁、native 归一化前向、FA2/FA3 小规模前反向及数值参考、四个入口 help 和 77 项离线测试均有证据。native-conversion-v1完整资产、八条真实GPU embeddings、CPU适配的训练reader和一条完整teacher视频现已验收；四卡训练、自有student导出/生成和正式benchmark尚未执行。`rba/` 目前是两套任务规范，Wan adapters/judges/launcher 待实现。Day 1 推理入口使用独立进程；常驻 warm 服务属于后续性能实验与工程实现。操作顺序见 [USAGE.md](USAGE.md) 和 [DAY1.md](DAY1.md)，当前证据以 [STATUS.md](STATUS.md) 与 [GPU 验收](validation/gpu-environment-2026-11-30.md) 为准。
