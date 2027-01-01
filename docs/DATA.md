# 提示词来源、划分与文本编码

训练和留出评测使用 [Self Forcing 的过滤扩写文本](https://huggingface.co/gdhe17/Self-Forcing/tree/f48227f5ec5bf61819d498ca2ae85d6480a892be)。固定文件 `vidprom_filtered_extended.txt` 共 248,221 行、145,875,068 字节。[来源锁](../configs/prompt_source.lock.json)记录下载地址与 SHA-256，[划分锁](../configs/formal_data.lock.json)记录各划分的数量和内容摘要。

## 抽样规则

[抽样程序](../tools/prepare_formal_data.py)使用种子 20261201。文本经过 NFKC 规范化和空白清理，按规范化内容去重，保留 20 至 220 词的英文提示词，并过滤链接和命令行参数样式的内容。候选集共 247,718 条。

按关键词将提示词分为人物、动物、植物、景观天气、建筑室内、交通、物体食物、幻想及其他八类。每类选 630 条。在主体类别内按长度、运动和镜头标签轮转抽样，按独立哈希顺序分配至训练、开发和留出集。对选中提示词和短程样例检查连续三词片段的 Jaccard 相似度，阈值为 0.8。关键词标签用于控制样本覆盖面。

| 划分 | 总数 | 每类 | 短 / 中 / 长 | 有 / 无运动标签 | 有 / 无镜头标签 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 5,000 | 625 | 2,012 / 2,023 / 965 | 2,492 / 2,508 | 2,617 / 2,383 |
| dev | 8 | 1 | 3 / 3 / 2 | 6 / 2 | 6 / 2 |
| final-test | 32 | 4 | 11 / 13 / 8 | 16 / 16 | 15 / 17 |

训练回调使用开发集和种子 1000。留出集用于固定权重后的独立评测，每条提示词各用种子 2026 和 2027 生成一次。

## 生成本地数据

```bash
python3 tools/prepare_formal_data.py fetch --execute
python3 tools/prepare_formal_data.py build --execute
bash scripts/preprocess_formal_text.sh --execute
```

前两条命令获取文本及其来源说明，并在 `data/protocol/formal-v1/` 生成划分文件和 `manifest.json`。核对各划分的有效载荷摘要。清单还包含抽样程序指纹，训练协议应绑定本次实际生成的清单。

编码阶段需要[运行环境与教师权重](USAGE.md)。单卡 UMT5 为每条提示词生成一个 FP32 的 `[512, 4096]` 张量。每 64 条写入一个 Parquet 分片，最后一个分片保留余数。仅训练集的原始张量约占 39.06 GiB。三个划分分别存放在 `artifacts/data/formal-v1/` 下，按划分生成 `embeddings-receipt.json`。训练只读取 `train/`。

## 数据许可

[固定版本的来源说明](https://huggingface.co/gdhe17/Self-Forcing/blob/f48227f5ec5bf61819d498ca2ae85d6480a892be/README.md)标注 CC BY-NC-SA 4.0，[原始 VidProM 数据卡](https://huggingface.co/datasets/WenhaoWang/VidProM)标注 CC BY-NC 4.0。完整语料、选定文本与嵌入保留在本地。
