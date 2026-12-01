# 课程技术报告写作计划

暂定题目：**Agent-Assisted Distillation and End-to-End Acceleration of Wan2.1-1.3B**。若最终有可靠实测，可在副标题写速度与质量结果；当前不得把预期数值写成摘要结论。定位为工程复现与性能分析技术报告，不要求提出新算法。

## 主张与证据

| 可以主张的工作 | 必须具备的证据 |
| --- | --- |
| 从原始 Wan1.3B 复现四步 DMD2 | 三模型初始化来源、原始训练命令、训练日志、自己保存的 checkpoint、固定验证集结果 |
| 在四卡 H100 上给出可复现训练配置 | 源码/环境锁、FSDP 配置、显存、step time、总 GPU-hours、恢复测试 |
| 分别分析训练和推理 RBA | 两套不可混用的 baseline/judge/预算、官方或自定义评估的明确范围、配对验证、失败运行成本 |
| 交付可复现推理加速管线 | 同 checkpoint 的同输入对照、质量门槛、端到端计时和分阶段 profile |

“自主训练”“上游支持”“静态检查通过”“GPU 实际执行”“测得加速”必须分别陈述。不能把自有训练等同于从头预训练；不能把 RBA 的配置搜索写成新的 DMD2 方法。没有等预算结果时，只能描述 agent workflow，不能声称其提高研究效率。

## 报告结构

摘要、引言和 related work 简述问题、范围、使用的上游实现和最终实测主结果。主体保留以下四个技术章节：

### 1. Four-step DMD2 reproduction

- Flow matching 的速度场输出与采样；说明 DMD 实现需要的 score/velocity 转换沿用哪个上游实现。
- Frozen teacher、student generator、fake-score critic 的角色与更新频率。Critic 是 student 分布的 score estimator，不能默认描述成 GAN discriminator。
- CFG 蒸馏：teacher 的 guidance、student 的 CFG=1，以及四步时间点与训练/推理 scheduler 的匹配。
- 原始 base 的初始化、prompt-only 主训练、训练数据 provenance、冻结验证/测试划分、checkpoint 选择规则。
- 从 smoke 到正式训练的配置变化、自己的 checkpoint 与质量结果。只有有 teacher 监督/分布匹配损失的训练才称自行蒸馏；仅减少 base 模型推理步数不算。

### 2. Training acceleration and RBA

- 四卡 FSDP、BF16、gradient checkpointing、梯度累积和 attention backend 的选择；区分 outer iterations 与 student 更新次数。
- 训练 baseline 的有效 batch、更新次数、主工作负载、精度、optimizer、随机性约束。
- 训练 RBA 的可修改区域、冻结 judge、预算、官方 baseline 与候选配对种子；分别报告 judge 收益和真实训练验证。
- 同训练语义下的 step-time、峰值显存和 GPU-hours；若改变 batch 或训练长度，作为独立配置说明，不混称等价加速。

### 3. Inference acceleration and RBA

- 固定自己训练得到的 checkpoint、四步、448×832、77 frames、16 FPS。
- Attention、编译、驻留/复用等候选；说明实际测过的组合和数值容差。
- 推理 RBA 独立 baseline/judge、配对验证、质量门槛、预热与冷启动、P50/P90 统计方法。

### 4. Pipeline profiling and end-to-end engineering

- 此章保留为轻量、至多半天的 profiling 子任务，不另起大型工作流平台。
- 拆分 text encoding、条件张量准备、四步 DiT、VAE decode、GPU→CPU 与 MP4 编码；注入中的 attention 计算归入 DiT，避免重复计时。
- 明确 attention 加速覆盖范围：锁定实现的 [UMT5](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/models/encoders/t5.py#L119) 使用自己的 einsum/softmax attention，[Wan VAE](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/models/wan/vae.py#L539) 使用 Torch SDPA；FA3 结果对应 Wan transformer 路径，端到端收益另测。此项是静态实现核查。
- 按真实占比选择同步/复制消除、模型常驻、内存复用、异步导出等候选。文本编排没有明显收益时保留定量分析即可。
- 新 prompt 的端到端延迟包含文本编码；重复 prompt 的缓存结果另列。异步导出与四 worker 调度主要关注多请求吞吐，单请求完成时间另测。
- 用阶段耗时图、Amdahl 上限和组合端到端复测解释收益或负结果；pipeline 不是项目成败条件。

### Evaluation, reproducibility and limitations

- 开发验证与 final-test 隔离、最终配置冻结、质量和性能测量协议、样本量与实际成本。
- 完整消融、失败案例、RBA 未获益的配置、兼容性和数值敏感性。
- 本项目只覆盖一个基础模型和固定工作负载；不以未经测量的跨模型泛化或 SOTA 作为结论。
- 公开配置、revision、运行 manifest、原始日志与图表生成关系，以及数据/权重许可边界。

结尾写结论与后续工作；把未完成实验放入 limitations，不能补造结果。篇幅服从课程模板；若无指定模板，正文以 6–8 页为目标，复现命令和完整日志索引放附录。

## 主要图表：控制在六项

1. **主结果表**：原始模型、自己四步 student、最终优化 student；质量、延迟、显存、训练和评测成本。原模型与 student 的差异不能全部归因于 inference optimization。
2. **速度—质量图**：固定工作负载的真实 Pareto 关系，明确 checkpoint 与配置。
3. **端到端耗时分解图**：text encoder、DiT、VAE、视频编码；说明蒸馏后瓶颈迁移。
4. **训练曲线**：验证质量随 GPU-hours/迭代的变化；训练 loss 只作辅助，不能代替生成质量。
5. **RBA 对照与消融表**：训练/推理分开，列官方 judge、paired validation、总成本、通过与拒绝原因。
6. **固定 prompts 的样例矩阵**：teacher、自己的 student、最终版本，包含失败案例与未经筛选的测试索引。

每张图注明 raw log/manifest 路径、样本量和 protocol version。表格中的占位符用 `not measured`，不能写成 0。正式稿生成前按 [ACCEPTANCE.md](ACCEPTANCE.md) 逐项核查。

## Formal preparation evidence to include

Data: [DATA](DATA.md) records the actual public prompt release, upstream license and 5000/8/32 heuristic coverage subset; do not claim the original paper's training scale. Record isolated embedding receipts and raw reader limitations. Training configuration/launcher, actual CPU schema load and future four-card gates are in [TRAINING](TRAINING.md); NCCL script preparation and a single-card rejection are in [NCCL](NCCL.md), not a successful four-card communication result. The in-training callback uses fixed training seed1000, while separate final quality evaluation plans seeds2026/2027. No training, RBA, convergence or acceleration result exists at this stage.
