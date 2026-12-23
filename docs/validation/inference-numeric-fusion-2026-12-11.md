# 推理加速：VAE 归一化、激活与布局融合

**单 H100 常驻模型的完整请求从 5.318 秒降到 4.456 秒，1.193×，耗时下降 16.21%。** 接近但没有严格达到 1.2×。四步、77 帧、448×832、CFG=1 和 student 权重均保持不变；计时包含新提示词文本编码、DiT、VAE 和 MP4 保存，不含模型加载、首次编译与计时后的质量检查。

用户允许微小数值差异，并要求画质对照。本轮采用新的数值质量协议，保留之前逐位一致版本及其基线。正常推理入口未默认开启候选。

## 测量结果

| 独立进程 | 9 次稳态请求中位数 |
| --- | ---: |
| 原始 baseline C | 5.285943 秒 |
| 最终融合组合 | 4.455705 秒 |
| 原始 baseline D | 5.367150 秒 |

两段基线合并中位数为 5.317615 秒，漂移 1.536%，通过预设 2% 门槛。分别相对两段基线约为 1.186×、1.205×，因此不能根据较慢的一段基线宣布稳定达到 1.2×。最终组合的比较共 33 次请求，每进程首次请求、9 次稳态和末尾重复请求；基线 C 与候选之间插入过解释性 profile 和组件诊断，均不纳入计时样本。三进程设备与 CPU affinity 一致，无外来 GPU 计算进程。

峰值 allocated 显存为 **31.149 → 29.516 GiB**，减少约 1.63 GiB。首次候选请求为 23.64 秒，包含编译与逐形状检查，不代表冷启动提速，也不计入上述稳态结果。训练侧的 1.3579× 与本轮推理结果独立，不能相乘。

## 核心设计

VAE 的主要浪费不只是计算归一化，而是反复物化大张量。原路径依次进行 FP32 归一化、缩放和 gamma 乘法、SiLU、缓存/填充，然后在卷积入口转换为 BF16。新路径在一个 Triton kernel 中完成归一化、乘加、SiLU 和 BF16 写回，避免中间 FP32 张量，并让后续缓存和填充处理更小的数据。

BF16 转换移到卷积之前，不改变卷积原有的输入精度。归一化仍使用 FP32 累加，保留 epsilon、gamma 与 scale；由于 reduction 顺序和 SiLU 实现不同，解码张量不再逐位一致。非支持输入回退原实现，替换可撤销，仅在显式实验入口挂载。

布局处理是本轮关键补充：上采样输出包含时间与通道交错存储的张量，不能假设逻辑 NCTHW 就是连续物理布局。融合核使用真实 channel/time stride 读取，覆盖残差块和解码输出层，最终每请求 **580 次融合、零回退**，11 次请求共 6,380 次，首次验证覆盖 13 种形状/stride。另保留已验收的 DiT 残差/布局融合，每请求 120 次，零回退。

代码分别见 [VAE 融合](../../src/ultrafast_wan/inference_vae_activation_layout.py)、[归一化支持](../../src/ultrafast_wan/inference_vae_rms.py)、[DiT 残差融合](../../src/ultrafast_wan/inference_residual.py)和[独立验证入口](../../rba/inference/bench_quality_activation_layout.py)。

## 画质对照

在候选生成前冻结以下开发检查门槛：latent 逐位一致；原始输出 PSNR ≥45 dB、最差帧 ≥40 dB、空间降采样 SSIM ≥0.995、帧间误差 RMSE ≤0.005，且输出有限。SSIM 的实现为先做 4×4 空间平均，再计算 7×7 窗口统计，不能与其他 SSIM 配置直接比较。

| 最终组合的最差观测 | 实测 |
| --- | ---: |
| 原始视频 PSNR | 57.897 dB |
| 最差帧 PSNR | 55.860 dB |
| 降采样 SSIM | 0.9999853 |
| 帧间误差 RMSE | 0.001724 |
| 单像素最大绝对误差，输出范围 [0,1] | 0.112793 |

补充诊断记录在 `quality-detail.json`：四组 MP4 解码 RGB 的配对 PSNR 为 **34.67–39.54 dB**，低于原始浮点张量的 PSNR；两个视频各自经过有损编码，不能把原始张量指标当成 MP4 指标。该项是候选生成后的描述性诊断，不是后来增加或放宽的验收门槛。原始张量中绝对误差超过 0.01 的元素比例最高约 0.152%，超过 0.05 的比例最高约 0.000508%。

所有请求通过冻结门槛，去噪 latent 与最初原始基线精确一致。平均误差很小，但局部最大差异并非零，不能称为无损。使用首次提示词及三个 smoke 提示词、seed=2026；重复计时不增加独立画质样本量。这是四个提示词的开发检查，不是正式 VBench 或 final-test，也没有多人盲评。

原始视频、未压缩输出、四组左右并排视频及首/中/末帧对照均位于 `runs/inference-target120-20261211/visual-layout/` 和各进程目录。并排视频左为 baseline、右为候选，展示版重新编码，指标计算使用重新编码前的原始浮点张量。抽帧检查未见明显结构、构图或色彩变化；完整动态观感仍应查看配对视频，不以自动指标代替人的判断。

## Agent 优化轨迹

1. 从已有 trace 发现 VAE 的复制、归一化和乘加开销，先做四种代表形状的组件筛选，再测完整请求。完整归一化融合获得 1.1133×。
2. 继续沿同一数据流融合 SiLU 和卷积前 BF16 转换，减少缓存、填充和类型转换的数据量，独立对照达到 1.1534×。
3. 采集真实完整 trace，发现每请求 60 次布局回退。补齐实际 stride 和输出层后达到最终 1.1934×，没有改步数或换权重。

以上是各版组合对原始 baseline 的直接实测，不能相乘。所有旧协议、源码 hash、候选结果和成本保留。没有安装新依赖、修改冻结 judge 或改动锁定 FastVideo 源码。

曾查阅 [SpecDiff](https://arxiv.org/abs/2509.13848) 与 [TeaCache 的 Wan 文档](https://github.com/ali-vilab/TeaCache/blob/main/TeaCache4Wan2.1/README.md)。前者公开实验针对 SD3/SD3.5/FLUX，后者的公开 Wan 配置也不是本仓库四步 DMD student，因此没有把论文加速比移植成本项目结果。本轮实测收益来自算子与内存布局优化，没有采用投机去噪或跨步缓存。

## 复现与证据

证据根目录为 `runs/inference-target120-20261211/`：

- `protocol.json`、`protocol-v2.json`、`protocol-v3.json`：不同实现的冻结协议，最终输出质量阈值一致。
- `manifest*.json`、`source-verification.json`：驱动、候选、配置和原始输出引用的 hashes；student 导出记录与最初验证一致。
- `analysis-v3.json`：最终性能、漂移、显存、质量和覆盖统计；明确 `target_1_2_pass=false`。
- 各进程 `results.json`、`completion.json`、`*-process.json`、`*-telemetry.json`：逐请求数据、确切命令、退出码、GPU UUID、CPU affinity、时钟、功耗与独占状态。
- `profile-activation/`：定位 60 次回退的完整 trace、原始输出哈希、布局清单与压缩校验；其中 profile 时间不用于计算加速比。

固定 FastVideo SHA 为 `a04639fa976d9f27ea0ff0c3febb9e7643ecbc37`，兼容补丁 SHA256 为 `054dd9099bf4e7973245ebe6f39b65ef89e09c3508d40593591362ff3f4d3c26`；固定非 EMA step-4000 student、flow shift=8、时间点 `[1000,750,500,250]`、FA3、batch=1、16 fps。

已有资产与原始 baseline 证据的本工作区，可显式执行以下入口；先省略 `--execute` 查看计划，重跑使用新的输出目录：

```bash
source scripts/activate_project.sh
"$UF_PYTHON" rba/inference/bench_quality_activation_layout.py \
  --config runs/student-teacher-comparison-20261206-r2/student-1.json \
  --output runs/inference-numeric-recheck \
  --variant vae-rms --rounds 3 \
  --reference runs/inference-opt-20261211/baseline/results.json \
  --raw-reference runs/inference-target120-20261211/raw-reference \
  --protocol runs/inference-target120-20261211/protocol-v3.json
```

实际 GPU 实验还通过本轮 supervisor 包裹，自动检查独占、设置 affinity、记录 telemetry、限时并只退出自己的进程组。新 checkout 需要先按同协议生成原始 baseline/raw-reference；仓库不追踪模型、原始视频、张量或运行日志。

## 归档与验收

最终完整 trace 位于 `profile-layout/trace.json.gz`，`trace-receipt.json` 保存原始 SHA256 并确认解压逐字节一致。`profile-layout-summary.json` 显示 580 次融合 kernel，`fallback-layouts.json` 为空；六次 profile 进程请求的原始输出、latent 和 MP4 RGB 哈希均与最终候选一致。该 trace 的 VAE 阶段约 1.495 秒，仅用作瓶颈解释，不混入前述端到端计时。

全部 13 个受控进程 exit 0，累计占卡 **0.642862 GPU·小时**，包含加载、三轮候选、组件筛选、数值检查和两份完整 trace；共 89 次完整请求，其中多数是重复计时，不是 89 个独立质量样本。Agent/API 费用未取得，不能据此声称总账单成本。所有冻结源码 hashes 复核一致，GPU 最终无计算进程，详见 `final-audit.json` 与 `final-gpu-status.json`。

`python3 tools/verify.py --plans` 通过：126 项离线测试、入口计划与静态检查通过。最终文档静态检查、`git diff --check`、新增公开文件隐私扫描通过；工作区设置及固定 CLI 入口保持不变。未提交或推送 Git。
