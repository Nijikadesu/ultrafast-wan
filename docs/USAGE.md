# 复现指南

所有命令均在仓库根目录使用 Bash 执行。先预览命令，再为需要下载、写盘或使用 GPU 的操作添加 `--execute`。离线检查和完整训练的依赖不同。

## 1. 检查源码

```bash
python3 tools/verify.py --plans
python3 tools/upstreams.py list
python3 tools/run_heldout_comparison.py
```

第一条命令检查 Python、Shell、JSON、文档链接与实验配置，执行单元测试并预览各阶段。后两条列出上游版本和推理对照顺序。离线检查只需要 Python 3.8+、Bash 和 Git。

## 2. 准备 GPU 环境和教师权重

按[环境指南](ENVIRONMENT.md)准备 FastVideo、FA3 和 Python 3.12，再执行 `source scripts/activate_runtime.sh`。本项目的蒸馏协议使用 `native-conversion-v1`。按[转换锁](../configs/wan_conversion.lock.json)准备下列输入，目录相对仓库根目录。

| 本地位置 | 内容 |
| --- | --- |
| `artifacts/models/Wan2.1-T2V-1.3B/` | 锁中列出的原生 Transformer、VAE、UMT5 权重及原始 `LICENSE.txt` |
| `artifacts/conversion-source/wan-reference-configs/` | [参考清单](../configs/wan_teacher_assets.json)中的配置和 tokenizer 文件，保留上游相对目录，跳过权重及其索引 |
| `artifacts/conversion-source/` | 固定版本的 `convert_wan_to_diffusers.py` 和 `wan_t5.py`，文件名与 SHA-256 见转换锁 |

```bash
python tools/convert_wan_assets.py --execute
python tools/validate_wan_conversion.py --execute
```

转换器在 CPU 上逐组件写出 `artifacts/models/Wan2.1-T2V-1.3B-Diffusers/`。验证器检查张量、键映射与 UMT5 后生成本地 `configs/wan_converted_assets.json`。保留这份清单供后续校验。直接下载的 Diffusers 快照使用另一套文件清单，详见[来源](SOURCES.md)。

## 3. 准备数据并验证训练链路

```bash
python tools/prepare_formal_data.py fetch --execute
python tools/prepare_formal_data.py build --execute
bash scripts/day1/preprocess_text.sh --execute
bash scripts/preprocess_formal_text.sh --execute
```

前两条获取固定版本的公开文本并分层划分。后两条在单卡上分别编码短程样例和完整数据。检查[各划分的文件与摘要](DATA.md)后，在四张 H100 上运行[短程验证](DAY1.md)。[集群入口](CLUSTER.md)可串联通信检查、训练、恢复、导出和一次推理。

## 4. 训练、导出和评测

1. 按[四步训练](TRAINING.md)用本次验证回执绑定数据、权重和预算，运行四步蒸馏。
2. 按[步数对照](STEP_ABLATION.md)独立训练其余三个学生，导出第 4,000 轮非 EMA 权重。
3. 按[评测协议](EXPERIMENTS.md)准备本地评分模型，运行原始路径和融合路径。默认目录 `runs/heldout-eval-v2/` 用于存放生成结果与汇总表。

已发布的[训练性能数据](TRAINING_ACCELERATION.md)与[推理性能数据](HELDOUT_EVALUATION_V2.md)是汇总值。重新测量需要对应的模型、提示词和 GPU。
