# 四种蒸馏步数：推理效率与视频质量

1、2、4、10 步均采用第 4000 轮非 EMA student；同一单 H100 80GB、冻结测试集 32 prompts × 2 seeds，每种模型/路径 64 次请求。

## 效率：inference agent 优化前后

原始路径与 VAE activation/layout + DiT residual 融合路径分别在独立进程测量。同步请求时间包含 T5、DiT、VAE 和 MP4 写出，排除加载、首次预热与质量评分。未改变步数、分辨率、帧数或权重。

| 步数 | 原始中位数 s | 优化中位数 s | agent 加速 | 原始 P95 s | 优化 P95 s | 原始/优化峰值 GiB | 优化视频/分钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.540 | 2.893 | 1.224× | 3.649 | 3.021 | 31.15 / 28.35 | 20.71 |
| 2 | 4.148 | 3.402 | 1.219× | 4.236 | 3.506 | 31.15 / 28.35 | 17.63 |
| 4 | 5.338 | 4.475 | 1.193× | 5.439 | 4.586 | 31.15 / 28.35 | 13.39 |
| 10 | 9.069 | 7.827 | 1.159× | 9.227 | 8.006 | 31.15 / 28.35 | 7.64 |

显存为 PyTorch peak allocated，不包含所有驱动开销。吞吐按串行平均请求耗时计算；这不是并发服务吞吐。加速比仅表示本次相邻原始/优化窗口的直接对照，不与训练加速相乘。

| 步数 | 原始/优化加载 s | 原始/优化首次请求 s |
| --- | ---: | ---: |
| 1 | 60.06 / 56.99 | 6.10 / 8.92 |
| 2 | 55.55 / 53.01 | 6.59 / 8.89 |
| 4 | 54.56 / 53.09 | 7.70 / 10.01 |
| 10 | 53.24 / 53.35 | 11.44 / 13.17 |

## 质量：只评测优化后的输出

每段视频均匀抽取 16 帧。表中为均值及 95% prompt bootstrap 区间：2000 次重采样，保持同一 prompt 的两个 seed 在一起。

| 步数 | MUSIQ-SPAQ ↑ | CLIP 文本匹配 ↑ | CLIP 帧间一致性 ↑ |
| --- | ---: | ---: | ---: |
| 1 | 0.5213 [0.4791, 0.5609] | 0.3078 [0.2972, 0.3191] | 0.9609 [0.9526, 0.9683] |
| 2 | 0.6138 [0.5765, 0.6466] | 0.3213 [0.3101, 0.3333] | 0.9693 [0.9590, 0.9781] |
| 4 | 0.6508 [0.6163, 0.6791] | 0.3216 [0.3118, 0.3319] | 0.9715 [0.9623, 0.9790] |
| 10 | 0.6438 [0.6091, 0.6732] | 0.3197 [0.3077, 0.3318] | 0.9736 [0.9654, 0.9804] |

MUSIQ-SPAQ 评估逐帧技术画质，原分数除以 100；长边缩放至 512，bilinear、antialias=False。采用 [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) 0.1.14.1 的固定权重与实现，借鉴 [VBench imaging quality](https://vchitect.github.io/VBench-project/assets/vbench/VBench_paper.pdf)，但抽帧和测试集不同，不能冒充官方完整 VBench 分数。

CLIP 使用 ViT-B/32 归一化余弦。全部 32 条 prompt 超过 77 token，因此文本分数只表示前段匹配。帧间一致性是相邻采样帧的 CLIP 余弦，会奖励静止画面，不代表运动自然或人物身份完全一致。MUSIQ 也不能验证动作、物理合理性或文本遵循。

| 步数 | Laplacian 方差（描述性） | 相邻帧 RGB L1（运动/闪烁混合） |
| --- | ---: | ---: |
| 1 | 470.11 | 0.03075 |
| 2 | 310.84 | 0.03658 |
| 4 | 600.78 | 0.03599 |
| 10 | 585.34 | 0.03422 |

测试集只有 prompt，没有真实参考视频。新增 teacher-reference 分布指标与加速保真度在后文单列，不代表真实视频重建质量。不同模型即使使用同一个 seed，也未必逐像素对齐；模型间 PSNR 不能替代真实画质评估。

## 可比范围与证据

统一 77 帧、448×832、16 fps、CFG=1、flow shift=8、FA3。1 步训练使用两卡与累积 2，其余使用四卡与累积 1；有效 batch 都是 4，但不能保证随机训练轨迹相同。没有用测试集选择 checkpoint、修改模型或调优融合实现。

原始证据在 `runs/heldout-eval-v2/`：`protocol.json`、`quality-implementation-lock.json`、`commands.json`、逐模型 `results.json` 与硬件记录、视频、日志、`efficiency.json`、`quality-summary.json`、`comparison.csv`。GPU telemetry 从 1 步原始路径中途开始；逐请求独占检查覆盖全部计时请求。此次仅单次顺序窗口，不声称跨天或跨硬件稳定性。1 步原始路径最初几次请求与 CPU 仓库检查短暂重叠，P95 可能受影响；全部样本保留，未事后剔除。

重跑使用 `tools/run_heldout_comparison.py --execute`（新输出目录），评分使用 `tools/score_heldout_comparison.py --execute`。默认 dry-run，既有结果受保护。历史三模型未加速评测保留在 [v1 报告](HELDOUT_EVALUATION.md)。


## 相对 50 步 teacher 的分布距离

参考：原始 WanPipeline，50 步、CFG=3、flow shift=3，未启用 agent 融合；与 student 使用相同 prompt、seed、77 帧、448×832、16 fps。Teacher 与 student 的采样策略不同，不是单纯只改变步数。

| 优化 student 步数 | Teacher-reference frame FID ↓ | Teacher-reference FVD-16 ↓ |
| --- | ---: | ---: |
| 1 | 142.167 | 1519.574 |
| 2 | 134.206 | 1562.318 |
| 4 | 140.784 | 1771.815 |
| 10 | 150.810 | 2000.112 |

每组 64 视频，均匀抽取 16 帧。FID 使用 pytorch-fid 0.3.0 的 2048 维 Inception 特征，每组 1024 帧；这些帧存在视频内相关性，不能当成 1024 个独立视频。FVD 使用 Kinetics-400 I3D TorchScript 特征、224×224 双线性缩放、[-1,1] 输入。特征维度、模型 revision/hash、抽帧和原始特征均归档。

这些分数表示接近 teacher 的程度，不代表接近真实视频。每组只有 64 段，属于小样本探索性结果，不宜据微小差异做强排名，也不与其他数据集或不同 FVD 帧数/预处理的分数横向比较。证据：`teacher-protocol.json`、`distribution-models.json`、`teacher-distribution.json` 与 `distribution-features-*.npz`。

## 加速保真度：PSNR / SSIM

参考为同一 checkpoint、同一 prompt/seed 的未加速视频；只衡量优化后的输出保留程度，不评价各模型的绝对画质。使用解码后的 MP4 RGB，包含有损视频编码差异；不可与历史未压缩张量 PSNR 直接比较。

| 步数 | PSNR 均值 dB ↑ | 最低单视频 PSNR | SSIM 均值 ↑ | 最低单视频 SSIM |
| --- | ---: | ---: | ---: | ---: |
| 1 | 37.951 | 34.471 | 0.958855 | 0.905478 |
| 2 | 38.223 | 33.657 | 0.965269 | 0.924500 |
| 4 | 37.854 | 33.440 | 0.964841 | 0.927942 |
| 10 | 37.961 | 33.109 | 0.967082 | 0.916224 |

均匀抽取 16 帧；PSNR 使用 RGB [0,1] 全部采样像素的 MSE，先算每段视频再取均值。SSIM 使用 11×11 Gaussian 窗口、sigma=1.5、K1=0.01、K2=0.03，剔除 5 像素边缘，RGB/帧平均。逐视频结果及 prompt bootstrap 区间见 `runs/heldout-eval-v2/acceleration-fidelity.json`。这是新增描述性协议，没有事后修改融合验收阈值。

## 全量独立抽帧下载

[下载全部 1280 张独立 PNG](../artifacts/presentation/raw-evaluation-frames.zip)

覆盖全部 32 prompts × 2 seeds，包含 Teacher 50 步与优化后 Student 1/2/4/10 步。每段视频抽取第 0、25、51、76 帧（从 0 开始），保留 832×448 解码分辨率，不拼图、不加文字、不缩放或裁剪。

按 `case_XX/seed_YYYY/模型/frame_NNN.png` 分目录；每个 case 附完整 `prompt.txt`，包内 manifest 记录来源和哈希。PNG 无损保存 MP4 解码 RGB，不是视频编码前的模型张量。Teacher CFG=3 / shift=3，Student CFG=1 / shift=8；同 seed 不保证不同模型构图一致。
