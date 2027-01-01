# 四步 DMD2 训练

[基础配置](../configs/train/formal_dmd2.json)覆盖固定版本的 FastVideo Wan DMD2 配方。学生、教师和 critic 从同一份经过校验的权重初始化，教师冻结。学生的去噪时间步为 `[1000, 750, 500, 250]`，flow shift 为 8。

| 参数 | 配置 |
| --- | --- |
| 并行 | 4 张 H100，每卡批量 1，梯度累积 1，有效批量 4 |
| 输入 | 预计算的 FP32 文本嵌入，每条 512 × 4,096 |
| 训练 | 种子 1000，4,000 轮外层迭代，每轮更新 critic，每 5 轮更新学生 |
| 验证 | 使用开发集，四步，CFG 1 |
| 推理权重 | 第 4,000 轮的非 EMA 学生参数 |

## 运行前核验

先执行[权重转换](USAGE.md)、[文本编码](DATA.md)和[短程验证](DAY1.md)。`bash scripts/train_distill.sh` 默认只显示计划及缺失的输入。[训练控制器](../src/ultrafast_wan/training.py)在执行前核验以下信息。

- `--preflight` 对应四卡环境检查的 JSON 输出，要求 FA3 和变长注意力检查通过。
- `--nccl-report` 对应[通信检查](NCCL.md)结果。四个进程与当前设备分配必须一致。
- `--data-receipt` 默认指向 `artifacts/data/formal-v1/train/embeddings-receipt.json`，绑定模型清单、训练数据和文本分片。
- `--smoke-report` 绑定 20 轮训练、恢复至总计 40 轮、导出和独立推理的验证结果。

## 短程验证回执

控制器分别保存命令回执、日志和产物。核对完成后，将本次的实测信息整理为本地 `acceptance.json`。文件引用含项目内路径 `path` 和文件内容的 `sha256`。校验规则见 `validate_smoke`。

| 字段 | 内容 |
| --- | --- |
| `schema_version`、`check`、`passed` | 版本 1，检查类型 `dmd2_training_to_inference`，实际验收结果 |
| `world_size`、`start_step`、`resumed_total_step` | 4、20、40 |
| `checkpoint.path` | 第 40 轮检查点目录，含完成标记、元数据、DCP 分片与四份随机数状态 |
| `commands` | `train`、`resume`、`export`、`infer` 四条命令的成功回执文件引用 |
| `export` | 导出目录 `path`、校验状态 `verified`、覆盖模型索引和 Transformer 权重的 `files` 引用列表 |
| `video` | 视频文件引用、`passed` 及解码得到的 `num_frames`、`height`、`width`、`fps` |
| `cost` | `status` 为 `measured`，实测 `wall_seconds` 与 `gpu_hours` 均为正数 |

## 协议与训练入口

复制[协议模板](../configs/formal_training_protocol.example.json)至 `runs/protocols/base.json`。使用本地生成的 `overlay`、`dataset_manifest`、`data_receipt` 与 `budget.basis` 的路径和 SHA-256。`budget.basis` 应指向同一份验收回执。按实测开销填写 `max_wall_hours`、`max_gpu_hours`，将预算状态设为 `estimated_from_smoke`。核对完各项后将顶层 `status` 设为 `ready`。仓库自带协议维持 `draft`，以便在缺少本地证据时只预览。

以下示例使用[集群入口](CLUSTER.md)生成的检查结果和自行核验的 `acceptance.json`。先确认预览中的路径，再追加 `--execute`。

```bash
bash scripts/train_distill.sh --protocol runs/protocols/base.json \
  --run-dir runs/formal/base \
  --preflight runs/cluster/smoke-a/preflight/report.json \
  --nccl-report runs/cluster/smoke-a/nccl/report.json \
  --smoke-report runs/cluster/smoke-a/acceptance.json
```

控制器使用墙钟上限和 GPU 小时上限除以 4 后的较小值。恢复时使用同一个训练目录和协议，追加 `--resume-from` 指向其中的完整检查点。`--steps` 为累计目标轮数，已用时从预算中扣除。训练完成后按[模型导出](STEP_ABLATION.md)准备留出评测。
