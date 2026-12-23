# 少步模型冻结测试集评测

本轮固定比较 1、2、4 步的第 4000 轮非 EMA student。32 条 final-test prompt 与训练/dev 分离；每条使用 2026、2027 两个 seed，每个模型 64 个视频，共 192 个。测试集及顺序由原始 `configs/formal_data.lock.json` 校验，不根据测试结果选择 checkpoint 或调参。

三个模型使用相同单 H100、77 帧、448×832、16 fps、CFG=1、flow shift=8，以及各自训练的去噪时间表。使用原始 FA3 推理路径，不启用实验性融合、compile、offload 或近似 cache。1 步训练使用两卡累积 2，2/4 步训练使用四卡累积 1；有效 batch 相同，但这是训练随机轨迹的比较限制。

生成入口是 `tools/evaluate_ablation.py --steps 1|2|4 --execute`，评分入口是 `tools/score_ablation.py --execute`；均使用已激活运行环境的 Python，省略 execute 只预览。执行前检查 GPU 空闲，已有评测目录禁止覆盖。运行证据保存在 `runs/heldout-eval-v1/`，包括冻结协议、输入 hashes、硬件、完整配置、逐视频耗时、视频 hashes 和原始日志。

计时为同步 GPU 后的完整 generate 调用，包含新 prompt 文本编码、去噪、VAE 解码与 MP4 保存；模型加载和一个固定开发 prompt 的预热单独记录，不计入请求耗时。每个测试样本测一次，代表本次样本分布，不冒充多轮重复性能 benchmark。

| 指标 | 计算与解释 |
| --- | --- |
| 请求耗时 | 64 次的均值、中位数与 P95；包含视频落盘 |
| CLIP 文本匹配 | 固定 OpenAI CLIP ViT-B/32，每视频均匀采样 16 帧，图文特征归一化余弦相似度取均值；高通常表示匹配较好 |
| 清晰度诊断 | 所有解码帧灰度 Laplacian 方差均值；噪声也会抬高该值，不是独立画质评分 |
| 帧间变化 | 相邻 RGB 帧的平均绝对差，归一到 [0,1]；运动与闪烁都会增加该值，静止视频会降低，不存在简单的越低越好 |
| 输出完整性 | 每个 MP4 全部解码，核对 77 帧、尺寸和帧率 |

CLIP 文本最多 77 tokens，长 prompt 会截断并报告数量。质量统计以 prompt 为单位保留两次 seed，bootstrap 均值区间使用 2000 次重采样；指标只覆盖基础匹配和图像/时间变化诊断，不等同于完整 VBench、MUSIQ、FVD 或人类画质结论。

## 本轮结果（2026-12-14）

**192/192 个视频生成、全帧解码及 CLIP 评分完成，三个生成进程与评分进程均退出 0。** 所有模型均为第 4000 轮非 EMA student，硬件相同：单 H100 80GB。

| 模型 | 视频数 | 请求中位数 | P95 | 相对 4 步加速 | CLIP 前段文本匹配均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 步 | 64 | 3.541 s | 3.643 s | 1.513× | 0.3077 |
| 2 步 | 64 | 4.134 s | 4.209 s | 1.296× | 0.3215 |
| 4 步 | 64 | 5.359 s | 5.523 s | 1.000× | 0.3214 |

2 步在本轮 CLIP 前段匹配均值上与 4 步接近，同时请求中位数减少约 22.9%；1 步减少约 33.9%，但 CLIP 前段匹配均值更低。这是少步蒸馏模型之间的速度对照，不是底层 kernel 优化收益，也不证明 2 步整体画质等同于 4 步。

**32/32 条 prompt 都被 CLIP 截断到 77 tokens。** 因此只能将该分数理解为前段描述的匹配指标，不能用来判断完整长描述的遵循度。生成本身仍使用原 T5 设置，CLIP 截断只发生在评分阶段。没有测试集真实参考视频，因此未计算 FVD/参考 PSNR；也未冒充完整 VBench 或 MUSIQ 评测。

| 模型 | Laplacian 方差均值 | 帧间 RGB L1 均值 | 峰值 torch allocated | 模型加载时间 |
| --- | ---: | ---: | ---: | ---: |
| 1 步 | 470.12 | 0.03075 | 31.15 GiB | 52.84 s |
| 2 步 | 310.87 | 0.03658 | 31.15 GiB | 51.47 s |
| 4 步 | 600.48 | 0.03598 | 31.15 GiB | 53.85 s |

Laplacian 方差不是越高画质越好，纹理与噪声都会提高它；帧间差也不能区分合理运动和闪烁。模型加载时间不含 Python/框架导入，不能当作完整冷启动时间。每样本只生成一次，bootstrap 区间表示 prompt 样本变化，不代表跨机器或多次运行的性能稳定性。

CLIP 均值的 prompt bootstrap 95% 区间：

- 1 步：[0.2972, 0.3188]。
- 2 步：[0.3102, 0.3335]。
- 4 步：[0.3116, 0.3316]。

## 产物与复核

- [速度与文本匹配图](../runs/heldout-eval-v1/comparison.svg)
- [固定前四条 prompt 的中间帧对照](../runs/heldout-eval-v1/fixed-samples.jpg)：每行依次为 1/2/4 步，seed=2026，frame=38；未按结果筛选。
- [逐视频评分](../runs/heldout-eval-v1/scores.json) · [汇总统计](../runs/heldout-eval-v1/summary.json) · [冻结协议](../runs/heldout-eval-v1/protocol.json) · [来源与输入 hashes](../runs/heldout-eval-v1/manifest.json)
- 同一条 prompt/seed 的视频：[1 步](../runs/heldout-eval-v1/steps-1/p00-s2026.mp4) · [2 步](../runs/heldout-eval-v1/steps-2/p00-s2026.mp4) · [4 步](../runs/heldout-eval-v1/steps-4/p00-s2026.mp4)。全部视频分别在三个 steps 目录内。

模型、数据锁和源代码 hashes 在结果产生后复核一致。GPU 进入每组前检查空闲；额外监测从 1 步生成中段开始，已记录样本最多一个计算进程，未观察到并发干扰。未声称监测覆盖早期所有请求。

测试集已经使用，后续 10 步应沿用本协议、固定模型选择与超参数；不要根据这些结果调参后仍把同一集合称作未见测试集。


## 四模型与 inference agent 对照（v2，执行中）

新增 10 步第 4000 轮非 EMA student，与 1/2/4 步采用同一冻结测试集（32 prompts × 2 seeds）、77 帧、448×832、16 fps。重新测量每个模型的原始路径与已验收的 VAE activation/layout + DiT residual 融合路径；保留 v1 原始结果，不用旧耗时计算新加速比。

最终汇报分两张表：

- 效率：每个模型优化前/后请求中位数、P95、峰值 allocated 显存及 agent 加速比；加载和首次预热单列。计时包含 T5、DiT、VAE 与 MP4 写出，评分在计时之外。
- 质量：只评分优化后的 256 个视频，包含 MUSIQ-SPAQ 技术画质、CLIP 前 77 token 文本匹配，以及采样帧 CLIP 时间一致性。每段视频均匀抽取 16 帧；按 prompt 联合两 seeds 做 bootstrap。时间一致性会奖励静止画面，需结合运动幅度诊断理解，不能单独排序整体质量。

MUSIQ 采用 SPAQ 权重、长边缩放至 512、bilinear antialias=False，原始分数除以 100。这是借鉴 [VBench 的 imaging quality 定义](https://vchitect.github.io/VBench-project/assets/vbench/VBench_paper.pdf) 的采样评测，不是官方完整 VBench 分数。实现来自固定版本 [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch)。prompt-only 测试集没有真实参考视频，不报告缺少参考定义的 PSNR/FID/FVD。

协议与逐请求数据：`runs/heldout-eval-v2/`。入口：`tools/run_heldout_comparison.py --execute`，完成后执行 `tools/score_heldout_comparison.py --execute`。两者默认只展示计划；输出已存在时保护原始证据。当前未形成最终 v2 结果。

## Teacher 参考扩展（已排队）

用户已授权追加 50 步 teacher，使用此前已验证的 WanPipeline、CFG=3、flow shift=3，保留同一测试集、seeds、77 帧与 448×832。teacher 不启用融合。`tools/queue_teacher_evaluation.py` 等待 student 完成后，先 CPU 验证评分模型，再生成 teacher，并串行执行分布评分、优化视频质量评分、报告和加速保真度评分。实际已挂起的队列日志：`runs/heldout-eval-v2/teacher-queue.log`。

新增指标为 **teacher-reference frame FID** 与 **teacher-reference FVD-16**。每组 64 视频、每视频均匀 16 帧：FID 使用 pytorch-fid 0.3.0 的 Inception pool2048；FVD 使用固定 revision 的 I3D TorchScript Kinetics-400 特征。低分表示接近 teacher，不表示真实视频质量；小样本和相关帧限制需要随表披露。PSNR/SSIM 的参考仍为各模型未加速输出，仅评估 agent 加速保真度。旧 v2 协议保留，新扩展单独冻结在 `teacher-protocol.json`。
