# 四步 Student 推理：瓶颈定位与局部融合验证

本轮以有限预算优化已导出的 student：先取得完整流水线 trace，再验证 VAE 的局部融合。四步去噪、分辨率、精度、提示词、seed 和视频保存行为保持不变。正常推理入口未开启实验候选。独立 B–C–B 通过：端到端请求中位数 **5.286 → 5.141 秒，1.028×，耗时下降 2.75%**。这是小幅但可复现的开发集收益。

## 瓶颈在哪里

单 H100 80GB，77 帧、448×832、16 fps，batch=1，seed=2026，CFG=1，flow shift=8。DiT 使用 BF16 和 FA3；T5 与 VAE 权重为 FP32，VAE 在 BF16 autocast 下解码。复用 `artifacts/models/wan-dmd2-step4000-student`，不重新导出或转换。

| 初始基线观察 | 实测 |
| --- | ---: |
| 模型加载，不含 Python/依赖导入 | 59.538 秒 |
| 进程开始到模型加载完成 | 184.482 秒 |
| 首次请求，包含生成与视频保存 | 7.804 秒 |
| 驻留后 3 个新提示词请求 | 5.317 / 5.468 / 5.321 秒 |
| 正常请求 allocator 峰值 | 31.149 GiB |

首次请求与驻留请求分别计时；哈希、视频解码验证在计时区间之外。驻留复用已由测试驱动实现，尚不等同部署了常驻推理服务。

另一次带同步标记的 profile 显示：

| 阶段 | 时间 | 启发 |
| --- | ---: | --- |
| Text encoder | 0.047 秒 | 新提示词编码很短，文本缓存不是本轮优先项 |
| 四步 DiT | 2.493 秒 | FA3 已启用；后续关注归一化、调制和 dtype 转换 |
| VAE 解码 | 2.106 秒 | 与 DiT 同量级，应优先检查重复转换和逐元素算子 |
| 视频保存 | 0.724 秒 | 必须留在端到端计时中 |

这些是 profiler 下的阶段观察，不能与无 profiler 请求时间直接相减推算净开销或加速比。完整 trace 的 VAE kernel 累计约 2.044 秒，其中两类乘法约 0.179 秒、FP32 copy 约 0.358 秒；DiT 中 240 次 FA3 kernel 累计约 0.829 秒。只统计 `cat=kernel`，不把 profiler 标记或 trace 导出当作计算。

三个模型已经常驻 GPU。同一请求需要依次取得文本条件、去噪 latent 和视频，简单并发启动三个模块不能消除这些依赖。此轮因此从阶段内部显存读写入手，未扩大为多请求流水线或整模型编译搜索。

## 候选设计与检查轨迹

VAE 的 `WanRMS_norm` 保留原来的 `F.normalize`，只把后续 scale、gamma 与 bias 三个逐元素运算合为一个 Triton kernel，减少中间张量读写和 launch。禁用乘加融合，保留原运算的中间 dtype 舍入。仅在推理、CUDA、连续布局及符合预期的参数类型下启用，其余走原实现；每种真实输入形状首次出现时与原实现逐位比较。

小形状测试最初缺少真实 autocast 上下文。完整推理门禁捕获了差异：输入虽为 BF16，`F.normalize` 在 autocast 下输出 FP32。首版按输入 dtype 舍入是不正确的。保存首个差异张量后，定位到这个原因，修复为遵循归一化输出 dtype；非 autocast 与 autocast 各 12 组组件检查均通过。失败版本、日志与局部张量均保留，没有放宽质量门槛。

GPU 分配在诊断阶段发生变化，所以初始设备的耗时只用于定位瓶颈。候选最终计时另行在同一新设备执行独立 B–C–B，每个进程首次请求后执行 3 轮 × 3 个提示词，并重复首次请求。所有 latent、原始解码张量和 MP4 解码 RGB 哈希必须与冻结的原始基线相同。预先冻结：至少 2% 请求耗时下降、两段基线中位数漂移不超过 2%；不足时停止追加计时。

## 独立复测结果

| 区段 | 稳态请求数 | 请求中位数 | 首次请求 | allocator 峰值 |
| --- | ---: | ---: | ---: | ---: |
| 基线 B1 | 9 | 5.270 秒 | 7.634 秒 | 31.149 GiB |
| 融合 C | 9 | 5.141 秒 | 14.996 秒 | 31.150 GiB |
| 基线 B2 | 9 | 5.296 秒 | 7.633 秒 | 31.149 GiB |

合并 18 次基线请求，中位数为 5.286480 秒；候选为 5.140890 秒。耗时下降 **2.754%**，加速比 **1.028320×**；基线中位数漂移 **0.510%**。三个独立进程使用同一 H100、相同 CPU affinity，无其他 GPU 计算进程介入。

每段另有首次请求与末尾重复请求，共 **33 次完整请求**，latent、原始解码张量、视频解码 RGB 三种检查全部与冻结基线精确一致。候选每次请求融合 543 次、回退 57 次，共验证 9 种真实形状。约 0.8 MiB 的峰值差异没有实际容量影响。

首次请求包含局部 kernel 编译与真实形状检查，约增加 7.36 秒，因此该优化适合驻留后的重复请求；本轮没有证明一次性启动即可获得总耗时收益。按当前每请求约 0.146 秒的收益粗估，需要约 51 次请求才能摊平这次观察到的额外首次成本，实际取决于编译缓存与形状。未启用文本缓存、跨请求 KV 缓存或近似去噪。

本轮保留这一显式启用的开发候选，停止扩展搜索。后续预算优先给 DiT 的调制/类型转换和 VAE 剩余布局转换；文本编码仅约 47 毫秒，暂不值得单独优化。现有 3 个 smoke 提示词不替代正式质量集、多分辨率和服务并发验证。

## 典型 trace 与预算

候选补充 profile 的 6 次请求也全部通过精确输出检查。VAE trace 中出现 **543 次 `_affine` kernel**，两类原本各 600 次的乘法都降为 57 次；阶段 kernel 总数 **12,432 → 11,346**，恰好少了 1,086 次 launch，与 543 组三算子合一相符。候选融合 kernel 累计约 67.4 毫秒。基线与候选 trace 来自不同分配的 H100，只用于解释结构变化；加速比仍只取同设备独立 B–C–B。

两份完整 trace 均已压缩并通过解压后 SHA256 一致性校验。此次只探索了一个优化方向及其 dtype 修复，没有整模型编译或第二轮热点搜索。所有受控子进程累计占卡窗口约 **0.535 GPU·小时**，包含导入、模型加载、失败诊断和 trace 导出，不代表 GPU kernel 的实际忙碌时间。

## 复现与证据

证据根目录：`runs/inference-opt-20261211/`，均为忽略的本地产物。

- `plan.json`、`confirmation-protocol.json`：预算、工作量、精确输出与性能门槛。
- `initial-manifest.json`、`affine-v2-confirm-manifest.json`：脚本、配置、资产验收 receipt 的 SHA256 绑定。
- `source-verification.json`：项目 HEAD、FastVideo 固定 SHA 与兼容补丁精确校验。
- `baseline/results.json`、`baseline/completion.json`：六次请求、重复确定性与分阶段数据。
- `baseline/trace.json.gz`、`baseline/trace-receipt.json`、`baseline/stage-kernels-reproduced.json`：完整 trace 与可复现 kernel 汇总。
- `*-process.json`、`*-telemetry.json`、`*.log`：原始命令、GPU UUID、CPU affinity、时钟、占用与进程退出记录。
- `affine-component-v2.json`、`affine-component-v3.json`、`affine-diagnosis.json`：组件验证和首个真实差异诊断。
- `candidate-profile/quality.json`、`candidate-profile/trace.json.gz`、`candidate-profile/stage-kernels.json`：候选精确输出与融合调用证据。
- `confirmation-analysis.json`：最终门禁、加速比、内存和累计占卡窗口。
- `confirm-b1/`、`confirm-c/`、`confirm-b2/`：本轮独立复测产物；只有实际完成的目录才构成结果。

FastVideo：`a04639fa976d9f27ea0ff0c3febb9e7643ecbc37`；兼容补丁 SHA256：`054dd9099bf4e7973245ebe6f39b65ef89e09c3508d40593591362ff3f4d3c26`。ResearchBoost-Agent 锁定版本：`223a085a297ca3ca058ad1cca56f034afe3bbac7`。本轮沿用其先 profile、冻结门槛、候选验证的流程；这不是官方 RBA judge 结果，也不是正式画质评测。

入口为 `rba/inference/profile_wan.py`、`bench_wan.py`，默认仅预览，显式 `--execute` 才执行。trace 汇总工具 `summarize_trace.py` 可从压缩 trace 重建阶段 kernel 排名。每段实验设置超时，并在其他 GPU 任务出现时仅停止自己的进程组。

## 收尾验证

`python3 tools/verify.py --plans` exit 0：126 项离线测试通过，所有入口计划可构造。`tools/check_repo.py` 静态语法、契约与文档链接检查通过。最终候选/计时驱动哈希与冻结 manifest 一致；新增公开文件未含工作区绝对路径、服务器名称或凭据。最终 NVML 检查没有计算进程遗留。未提交或推送 Git，未改变正常推理默认行为。
