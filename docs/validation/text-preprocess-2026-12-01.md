# 单卡真实文本预处理验收 — 2026-12-01

用户授权先完成单卡验证，四卡稍后安排。本次在 H100 GPU node 的一张 H100 上，通过实际 FastVideo UMT5 loader/encoder 处理八条 smoke prompts；没有运行训练、RBA 或质量/速度 benchmark。

## 输入与执行

使用标准 teacher 目录下的 native-conversion-v1，转换来源和精度见 [转换验收](wan-conversion-2026-11-30.md)。本机模型路径由 ignored local.env 选择；没有重新下载或转换。原生 UMT5 权重为 BF16，locked normal Wan 配置采用 FP32 encoder 计算；数据实际存储 dtype 为 float32。

```bash
source ${WORKSPACE_ROOT}/activate.sh
cd ${PROJECT_ROOT}
source scripts/activate_runtime.sh
bash scripts/day1/preprocess_text.sh --execute
```

已实际 exit0。输入为八条独立手写 smoke prompts，text_max_length512；stdout/stderr 和退出码在 ignored 的 runs/text-preprocess-20261201/。启动前保存项目 HEAD、未提交转换 diff、入口/转换清单/prompts 的哈希，未覆盖此前会话的转换工作。

## 产物与内容验收

一个文件：artifacts/data/text_smoke/combined_parquet_dataset/worker_0/data_chunk_0.parquet。

- 文件大小：2,654,847 bytes。
- SHA256：6944c78b56b570ef3ee752226a263bbabdcdd852a7f561f9740c96475e20f1ad。
- 8/8 captions 与输入逐条对应，IDs 唯一；不同文本的 embedding payload 不重复。
- 每条 shape[512,4096]、float32，payload 字节数符合 shape/dtype。
- 全部有限且非零；有效非零 token 行20–24，后续为零 padding。

实际 Parquet schema 是 id、caption、text_embedding_bytes/shape/dtype，没有独立的 tokenizer-mask 列。

## 真实训练 reader 验收

使用 [check_text_smoke.py](../../tools/check_text_smoke.py)，执行实际 build_parquet_t2v_train_dataloader → LatentsParquetMapStyleDataset → StatefulDataLoader → passthrough，next(iter(loader)) 成功读到一批。

```bash
# 默认只展示计划；执行时选新的结果文件，避免覆盖证据。
"$UF_PYTHON" tools/check_text_smoke.py \
  --data-root "$PROJECT_ROOT/artifacts/data/text_smoke" \
  --outputJSON "$PROJECT_ROOT/runs/a-new-run/reader.json" --execute
```

本次真实 batch：[1,512,4096]、torch.float32，embedding 与实际解码的原始行逐位相等；caption/ID 对应。mask 为[1,512]、sum512，来自 stored length，而不是原 tokenizer 的20–24有效token计数。

审核仅将 world/rank 适配为 CPU1/0，关闭 pin_memory，用已扫描路径/行数替代会写 pickle 的 metadata discovery，并绕过无关 GPU package initializers；所有适配在 JSON 中记录。实际 row reader、dtype decoder、dataset、sampler、collator 和 loader 代码没有改动，CUDA 初始化被禁止，数据目录前后未改变。此项不证明四卡 sampler/cache barrier 或训练正确性。

源码追踪确认：当前 pinned dense Wan 的 train/inference 都对同样零补至512的 context 做无 mask cross-attention。Transformer 不消费 encoder_attention_mask，context_lens=None；推理 kwargs 过滤也不传该mask。因此没有根据 mask_sum512 擅自裁剪数据或改变 attention 数学；这是一项源代码范围结论，不代替训练与视频质量验收。

## 原始证据和限制

runs/text-preprocess-20261201/ 下保存 inputs.json、project-before.diff、preprocess-r1.log、exit、parquet-content.json、trainer-reader-audit-r1.json/.log、执行脚本、mask-contract.json 和汇总 manifest.json。运行脚本与公开 reader 工具字节相同，报告保留 script SHA256。

预处理正常退出前出现上游未显式 destroy_process_group 的 NCCL 清理警告；实际退出码0，产物验收通过。未修改上游源码来隐藏该警告。后续四卡通信仍需独立验证。

当前数据仅八条 smoke prompts。正式训练需建立独立 train/dev/final split、数据来源/许可和 embeddings 版本；本次结果不代表收敛、质量或加速收益。后续先完成普通 teacher 全视频单卡功能检查，再按实际四卡分配推进训练 smoke。
