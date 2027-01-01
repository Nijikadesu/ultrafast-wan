# UltraFastWan

[English](README.md) · [复现指南](docs/USAGE.md) · [评测结果](docs/HELDOUT_EVALUATION_V2.md) · [ResearchBoost-Agent 使用披露](rba/README.md)

UltraFastWan 基于 FastVideo 的双向 DMD2 配方，从 **Wan2.1-T2V-1.3B** 分别训练 1、2、4、10 步文本生成视频模型。仓库提供训练与导出脚本、可选的训练和推理优化，以及对照评测工具。

## 推理结果

每一行使用同一份第 4,000 轮的非 EMA 学生模型权重，分别运行原始路径和融合路径。在一张 H100 80 GB 上，32 条留出提示词各使用两个随机种子，每条路径生成 64 段视频。单次请求生成一段 77 帧、832 × 448、16 fps 的视频。

| 步数 | 原始中位数（秒） | 融合中位数（秒） | 加速比 | 融合 P95（秒） | 配对 SSIM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.540 | 2.893 | 1.224× | 3.021 | 0.9589 |
| 2 | 4.148 | 3.402 | 1.219× | 3.506 | 0.9653 |
| 4 | 5.338 | 4.475 | 1.193× | 4.586 | 0.9648 |
| 10 | 9.069 | 7.827 | 1.159× | 8.006 | 0.9671 |

每个进程先预热一次，再计入文本编码、去噪、VAE 解码和 MP4 写出时间。加速比取两条路径的耗时中位数之比。SSIM 衡量同一提示词和种子下两条路径输出的相似度。四步模型的 PyTorch 峰值显存从 31.15 降至 28.35 GiB，首次请求由 7.70 增至 10.01 秒。[完整评测](docs/HELDOUT_EVALUATION_V2.md)分别列出启动时间、画质、与教师模型的分布距离及融合保真度。

## 训练优化

训练时将 CPU 上的 EMA 更新与 GPU 计算重叠，并在激活检查点中保留部分 FlashAttention-3 输出。单张 H100 上，每轮稳态耗时从 **9.792 秒降至 7.211 秒**，加速 1.358 倍。计时窗口排除验证和保存检查点的时间。显存代价和数值检查见[训练性能分析](docs/TRAINING_ACCELERATION.md)。

## 快速开始

离线检查需要 Python 3.8 及以上版本、Bash 和 Git。检查使用 Python 标准库，运行单元测试并预览执行计划，无需安装 GPU 环境或下载权重。

```bash
git clone https://github.com/Nijikadesu/ultrafast-wan.git
cd ultrafast-wan
python3 tools/verify.py --plans
```

运行 `python3 tools/run_heldout_comparison.py` 可单独预览评测顺序。仓库包含代码、版本锁和汇总指标。模型权重、提示词原文、生成视频和原始日志由复现者在本地准备或生成。

| 目标 | 文档 |
| --- | --- |
| 安装 Python 3.12、CUDA、FastVideo 和 FA3 | [运行环境](docs/ENVIRONMENT.md) · [依赖版本](configs/upstreams.lock.json) |
| 准备 Wan 权重和 5,000 / 8 / 32 条提示词 | [复现指南](docs/USAGE.md) · [数据划分](docs/DATA.md) |
| 检查多卡环境并训练学生模型 | [短程验证](docs/DAY1.md) · [四步训练](docs/TRAINING.md) · [步数对照](docs/STEP_ABLATION.md) |
| 复现原始路径与融合路径的对照实验 | [评测协议](docs/EXPERIMENTS.md) · [评测结果](docs/HELDOUT_EVALUATION_V2.md) |
| 阅读实现 | [系统结构](docs/ARCHITECTURE.md) · [文档索引](docs/INDEX.md) |

## ResearchBoost-Agent 使用披露

训练和推理优化采用 [ResearchBoost-Agent（RBA）](rba/README.md) 的工作方法开展性能分析、候选方案筛选和数值检查。表中结果由本项目的 Wan 评测程序测得，未运行上游自主调度器或官方 RBA 裁判。

## 引用与许可

引用时请注明所用提交版本，元数据见 [CITATION.cff](CITATION.cff)。项目原创代码采用 [MIT 许可](LICENSE)。[上游实现、模型权重和提示词](THIRD_PARTY_NOTICES.md)各自适用原有许可，具体来源见[引用清单](docs/SOURCES.md)。
