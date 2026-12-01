# 来源、锁定与引用

本项目区分四种证据：**上游文档/代码能力、计划、静态验证、目标硬件实测**。以下链接提供方法和实现依据，不是本仓库已经训练/加速成功的证明。当前已完成锁定源码/精确兼容补丁和单 H100 环境数值验收；完整模型、四卡训练与性能结果仍待验证，详见 [STATUS](STATUS.md)。

## 本项目的来源锁

[`configs/upstreams.lock.json`](../configs/upstreams.lock.json) 是上游 commit 的唯一机器可读来源。2026-11-30 记录的主要 revision：

| 项目 | Commit | 用途与当前证据范围 |
| --- | --- | --- |
| FastVideo | `a04639fa976d9f27ea0ff0c3febb9e7643ecbc37` | 原始 Wan1.3B DMD2 训练/推理 recipe；源码已获取并锁定，另加 checksum 固定的 FA3 零 dropout 兼容补丁；单卡环境已验，完整训练/推理待验 |
| ResearchBoost-Agent | `223a085a297ca3ca058ad1cca56f034afe3bbac7` | Training/Inference RBA 适配与 judge；冻结其源码和协议，不追踪移动 main |

Wan2.1、flash-attention、SageAttention、VBench 的可选源码 revision 也在 lock 中。可选条目被锁定不代表已安装、兼容或会纳入最终结果。模型与数据需另记 revision/hash，不能用 Git commit 替代权重/数据锁。

## 核心实现依据

1. [Wan2.1 官方仓库](https://github.com/Wan-Video/Wan2.1)、[Wan2.1-T2V-1.3B 官方模型卡](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) 与 [Diffusers 格式 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)：基础模型、组件、原始采样设置与许可。格式转换后的 pretrained base 仍不是少步蒸馏权重。正式报告需引用模型技术报告，权重 revision 运行前冻结。
2. [FastVideo 锁定源码](https://github.com/hao-ai-lab/FastVideo/tree/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37) 与 [Wan DMD2 FA3 recipe](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/examples/train/configs/distribution_matching/wan/dmd2_t2v_fa3.yaml)：项目四卡蒸馏主线。所有配置覆盖、执行接口和效果均需要目标环境验证。
3. [ResearchBoost-Agent 锁定源码](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/223a085a297ca3ca058ad1cca56f034afe3bbac7) 与 [judge protocol](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/223a085a297ca3ca058ad1cca56f034afe3bbac7/docs/judge.md)：Training RBA 的统计门禁采用至少 6 baseline seeds、候选 paired short trajectory、5–7 endpoints/3σ 与最终 B–C–B；实际执行前核验文件和实现 hash。推理 judge 应单独适配和冻结，不沿用训练 σ 判定视频。
4. [DMD2 官方代码](https://github.com/tianweiy/DMD2)：分布匹配蒸馏方法背景。项目复用方法和 FastVideo 实现，不提出新的 DMD2 算法。
5. [公开 FastWan 三步参考模型](https://huggingface.co/FastVideo/FastWan2.1-T2V-1.3B-Diffusers)：仅用于 I3 参考；模型 revision 仍需冻结，不与自有四步 student 混用时间表，不称为自己的蒸馏结果。

## 可选工具的依据与边界

- [FlashAttention 官方仓库](https://github.com/Dao-AILab/flash-attention)：attention backend。实际版本、Hopper kernel、dtype、训练反向和形状支持需逐项实测；不得只凭安装成功宣布兼容。
- [SageAttention 官方仓库](https://github.com/thu-ml/SageAttention)：可选推理优化。不能默认推断适用于训练反向或本项目的全部 shape；质量与性能必须独立验证。
- [VBench 官方仓库](https://github.com/Vchitect/VBench)：视频质量维度及评价实现。项目小样本自定义 prompts 不能冒称完整标准榜单分数。
- [LightX2V step-distillation 文档](https://github.com/ModelTC/LightX2V-Doc/blob/main/docs/method_tutorials/step_distill.en.md)：仅作少步 scheduler/CFG 与训练配置匹配的参考。它不是本项目主训练代码，移动链接只作背景，不作为运行锁。

## 报告引用与公开规则

正文明确引用 Wan、FastVideo、DMD2、RBA 和实际用到的 attention/评价方法；BibTeX 从相应官方论文/仓库提取并核对，不能凭名字编造作者或会议。

上游 README 的宣传速度不能填入本项目实测表。引用他人结果需标明来源、硬件、工作负载和口径；不同 workload 的速度不作直接倍数比较。社区模型卡或代码声明只能证明对方发布的信息，不能替代自己的训练/推理验证。

发布前核对代码、模型、数据与评测工具各自许可，保留 copyright 和 attribution。公开模型、下载样本、创建远程仓库、push、PR 或发帖均须在对应授权范围内。当前来源清单不授予这些操作权限。

## Formal prompt subset source (2026-12-01)

- Self Forcing paper, Appendix A: https://self-forcing.github.io/static/self_forcing.pdf . Public filtered/expanded prompt source, not our causal-method implementation or training scale.
- Pinned prompt release: https://huggingface.co/gdhe17/Self-Forcing/tree/f48227f5ec5bf61819d498ca2ae85d6480a892be . Exact version README license CC-BY-NC-SA-4.0; do not use stale search-cache Apache labels.
- Original VidProM: https://huggingface.co/datasets/WenhaoWang/VidProM . Prompt license CC-BY-NC-4.0.
- Our source SHA/selection details: [DATA](DATA.md), [source lock](../configs/prompt_source.lock.json). 5,000/8/32 is our deterministic coverage subset, not a published equal-size reproduction claim.
