# Wan 原生权重转 Diffusers：native-conversion-v1

## 范围与来源

本次按用户授权，将已下载的 ModelScope 原生 `Wan-AI/Wan2.1-T2V-1.3B` 转换为独立 Diffusers 目录。保留原生权重，不下载替代权重，不升级共享 runtime，不使用 GPU，不运行训练或视频生成。

- 输入：`artifacts/models/Wan2.1-T2V-1.3B/`，ModelScope revision `020b9e59db399efa534e408fb295b14a75700daf`；三个权重重新核对 SHA256。
- 输出：`artifacts/models/Wan2.1-T2V-1.3B-Diffusers-Converted/`。
- 官方 [Diffusers 转换脚本](https://github.com/huggingface/diffusers/blob/0f252be0ed42006c125ef4429156cb13ae6c1d60/scripts/convert_wan_to_diffusers.py)：固定 `v0.35.1` 对应提交；只复用 transformer/VAE 映射函数，不执行上游下载或 CLI。
- UMT5 映射依据 [Wan 官方实现](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules/t5.py)，保留每层独立 relative position bias 和 gated GELU 的两个投影顺序。
- 配置、scheduler、tokenizer 复用已验证的官方 Diffusers revision `0fad780a534b6463e45facd96134c9f345acfa5b` 子集。转换前重新校验这些文件的原始内容哈希。
- 源码来源、SHA256 和本地位置固定在 [转换锁](../../configs/wan_conversion.lock.json)。上游原文件位于 ignored 的 `artifacts/conversion-source/`，不修改上游 checkout。

精度策略为 `preserve-native`：transformer/VAE FP32，UMT5 BF16。UMT5 不包含原始 FP32 检查点中可能存在的额外精度，转换资产不等于此前锁定的官方 Diffusers 快照。该资产变体有自己的清单与 receipt；正式比较必须记录变体，不能把不同来源的 embeddings 混用。

## 实现与重现

使用 [转换工具](../../tools/convert_wan_assets.py) 和 [验收工具](../../tools/validate_wan_conversion.py)，两者均默认 dry-run。在项目根目录的 Bash 中执行：

```bash
source scripts/activate_project.sh
"$UF_PYTHON" tools/convert_wan_assets.py
"$UF_PYTHON" -u tools/convert_wan_assets.py --execute > runs/wan-conversion/convert-r2.log 2>&1
"$UF_PYTHON" -u tools/validate_wan_conversion.py --execute > runs/wan-conversion/validate.log 2>&1
```

复现前需按转换锁获取两份官方源码到声明的 `local_path`，并具备已验证的原生权重及配置/tokenizer 子集。脚本只消费本地文件；源码哈希不符时拒绝运行。既有输出目录不会被转换器覆盖，验收工具不会覆盖已封存的清单/receipt。不要对当前已完成目录重复执行转换。

使用 CPU、内存映射与约 512 MiB 分片；单个超过分片目标的 tensor（例如 embedding）保持完整。严格加载 state dict 检查所有参数名与形状；每片保存后重新打开，逐 tensor 验证 dtype 与精确值相等。UMT5 的共享 token embedding 只序列化一次，加载时恢复绑定。

当前控制节点的内存 cgroup 上限为 8 GiB。首次受限 shell 因 Diffusers 间接导入 FlashInfer 写已有 workspace JIT 日志而失败；该次尚未写出权重。清除本次创建的空输出目录后，经工具自动审批使用原有共享缓存重跑，未修改缓存位置或共享软件版本。原始日志保留在 `runs/wan-conversion/convert.log`，重跑日志为 `convert-r2.log`。

## 验收证据

组件验收已通过：transformer 825 tensor、VAE 194 tensor、UMT5 242 tensor，均通过严格加载和保存后的逐 tensor 精确一致性检查。三个组件的 `from_pretrained` 重载均无 missing/unexpected/mismatched keys，无 meta 参数。UMT5 的三条文本输出形状为 `[3, 8, 4096]` 且全为有限值；24 个真实 block 的 FP32 对照最大绝对误差为 0。最终文件哈希与完整 receipt 以 `runs/wan-conversion/validation.json` 为准。

- `transformer.json`、`vae.json`、`text_encoder.json`：严格 state dict 加载、tensor 数量/精度、保存后逐 tensor 一致性。
- `reload-*.json`：三个组件独立 `from_pretrained` 离线重载，无 missing/unexpected/mismatched keys，无 meta 参数。
- 文本编码器重载检查：中英文及空串 tokenizer 对照、短文本 CPU 前向和有限值检查。这不是八条 smoke prompts 的正式 Parquet 预处理。
- `umt5-numerical.json`：24 个真实 UMT5 block，原生与转换实现的 CPU FP32 对照，seed 2026+block，masked/unmasked batch，预设 `rtol=1e-4, atol=1e-4`。
- `validation.json`：最终结果、版本、执行节点、源码与工具哈希、输出文件数/字节数。
- `offline-checks.log`：83 项离线测试与六个默认计划通过。

输出 teacher 门禁独立核对转换清单、全部实际文件/尺寸和必需的 `converted_verified` receipt；默认官方快照门禁保持原有语义。后续执行日志额外保存转换锁、清单和 receipt 的 SHA256。

## 剩余门禁

CPU 资产验收不等于 FastVideo GPU 全模型执行通过。后续依次执行单卡真实 UMT5 预处理、四卡预检与通信检查、20→40 保存/恢复、student 导出与四步视频生成。没有训练、生成质量或性能结果。

文本验收首轮的计算检查通过，但 Transformers 返回空 set 使 JSON 报告序列化失败；修复为排序列表后仅重跑文本检查，未重跑已通过的 transformer/VAE。后续实际命令：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' "$UF_PYTHON" -u tools/validate_wan_conversion.py --check text_encoder --execute > runs/wan-conversion/validate-text-r2.log 2>&1
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' "$UF_PYTHON" -u tools/validate_wan_conversion.py --check umt5 --execute > runs/wan-conversion/validate-umt5.log 2>&1
"$UF_PYTHON" -u tools/validate_wan_conversion.py --seal-only --execute > runs/wan-conversion/seal.log 2>&1
```

最终封存通过：46 个资产文件、17,567,096,954 bytes，另附 `.ultrafast-wan-assets.json`。清单为 `configs/wan_converted_assets.json`，最终结果为 `runs/wan-conversion/validation.json`。本机 `configs/local.env` 已选择该目录；`models.lock.json` 新增独立变体记录，未替换原始锁定快照。workspace 固定入口与 HOME 保持不变；本次 workspace 检查提示代理隧道监听缺失，离线转换不依赖该隧道。

最终集成：实际转换目录的项目资产门禁通过（`runs/wan-conversion/asset-gate.json`）；本机 preprocess/smoke dry-run 使用转换目录（`preprocess-plan.log`、`smoke-plan.log`）。静态检查 FastVideo 的 VAE loader 以 `*.safetensors` 合并权重，文本 loader 读取 `model.safetensors.index.json`，UMT5 使用 `shared.weight`，与输出分片布局一致；这仍不等于实际 FastVideo GPU 加载通过。最终离线回归见 `runs/wan-conversion/final-checks.log`。

## 后续目录归一（2026-11-30）

用户要求删除旧占位目录，将 `Wan2.1-T2V-1.3B-Diffusers-Converted` 重命名为 `Wan2.1-T2V-1.3B-Diffusers`，已执行。新路径为 `artifacts/models/Wan2.1-T2V-1.3B-Diffusers/`。46 个资产的 inode、大小、mtime 与原 receipt 均未改变，未重新转换。历史日志与清单内的执行工具 SHA 保留原值；当前转换工具只更新参考文件和输出位置。原占位目录的 11 个参考文件保存在 `artifacts/conversion-source/wan-reference-configs/`，原 Hugging Face 完整快照的可选下载位置改为 `artifacts/models/Wan2.1-T2V-1.3B-Diffusers-Upstream/`。

本机配置和模型锁已同步；Day 1 根据模型锁识别转换资产，仍要求原转换清单及完整 receipt。迁移证据：`runs/wan-conversion/path-migration.json`。验证命令：`PYTHONDONTWRITEBYTECODE=1 python3 tools/verify.py --plans`；日志：`runs/wan-conversion/rename-checks.log`。

目录调整后验收：84 项离线测试、六个入口 dry-run、静态检查及 `git diff --check` 通过；新路径的真实资产元数据门禁通过，保存的参考文件哈希与官方清单一致。未执行 GPU 或重新转换。
