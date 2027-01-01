# 技术文档索引

[English overview](../README.md) · [中文概览](../README_zh.md)

| 环节 | 文档 | 内容 |
| --- | --- | --- |
| 入门 | [复现指南](USAGE.md) · [系统结构](ARCHITECTURE.md) | 运行顺序、输入与产物 |
| 准备 | [环境](ENVIRONMENT.md) · [数据](DATA.md) | 依赖版本、编译、权重和提示词 |
| 分布式验证 | [集群运行](CLUSTER.md) · [通信检查](NCCL.md) · [短程验证](DAY1.md) | 设备分配、通信、恢复、导出和推理 |
| 蒸馏 | [四步训练](TRAINING.md) · [步数对照](STEP_ABLATION.md) | 配置、预算、检查点与去噪时间表 |
| 性能优化 | [RBA 使用披露](../rba/README.md) · [训练](../rba/training/README.md) · [推理](../rba/inference/README.md) | 性能分析、实现与数值检查 |
| 评测 | [评测协议](EXPERIMENTS.md) · [推理结果](HELDOUT_EVALUATION_V2.md) · [训练结果](TRAINING_ACCELERATION.md) | 计时范围、质量指标与内存开销 |
| 来源 | [引用清单](SOURCES.md) · [第三方许可](../THIRD_PARTY_NOTICES.md) · [兼容补丁](../patches/README.md) | 依赖版本、来源和使用范围 |
