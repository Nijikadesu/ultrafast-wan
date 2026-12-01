# 正式 DMD2 训练入口

本页描述已准备的入口和未来执行门禁，不是训练成功记录。本轮只执行依赖无关检查与默认 dry-run；正式训练、四卡 GPU/NCCL 检查和 20→40 smoke 均不能由此页自动启动。

## 默认预览与独立协议

从项目根目录运行：

    bash scripts/train_distill.sh
    bash scripts/train_distill.sh --run-dir runs/formal/base-v1 --steps 4000
    bash scripts/train_distill.sh --run-dir runs/formal/base-v1 \
      --resume-from runs/formal/base-v1/checkpoint-200 --steps 4000

以上不执行依赖进程、不导入 Torch、不查询 GPU、不下载或安装，也不创建 run。UF_EXECUTE=1 不能激活此控制器，只有显式 --execute 可以。命令会列出缺失 gate、现有 protocol/data receipt 状态和 pending budget。默认 REQUIRES_RUN_ID 目录故意不能 execute。

configs/train/formal_dmd2.json 是纯上游 schema overlay；实际执行前用锁定 dmd2_t2v_fa3.yaml 合并，保存独立 runtime JSON。上游与兼容补丁必须严格通过 source_checks。需要 PyYAML 的合并只在 execute 后由 UF_PYTHON 运行。

configs/formal_training_protocol.example.json 是占位示例，不能作为验收证据。实际入口默认读取 configs/formal_training_protocol.json；overall configs/protocol.json 的质量/judge draft 可以继续保持 draft。独立训练协议要求：

- schema_version=1、scope=formal-training、protocol_version 非空、执行时 status=ready。
- dataset_version、asset_variant=native-conversion-v1。
- overlay、dataset_manifest、data_receipt 均为 path/sha256 对象，执行时读取实际文件验证。
- training.seed、max_outer_iterations、generator_update_interval=5。
- budget.status 本轮为 pending；未来只接受 estimated_from_smoke，包含 max_wall_hours、max_gpu_hours 及 basis 的真实 smoke report path/sha256。

4000 是待成本验证的 outer-iteration 目标；每5次才更新一次 generator，从0执行4000次对应800次 generator 更新，不保证收敛或36小时可完成。--steps 指包括恢复前迭代的总目标，不能超过协议上限。控制器把 wall-time 上限与 GPU-hours/4 的较小值作为整个run的累计预算；恢复前减去既有全部attempt（含失败/中断）的wall_seconds，只将剩余额度用于子进程超时。成本回执仍为running或没有有效时长时拒绝恢复，须先审计，而不把历史耗时当0。回执分别记录 wall seconds 与四卡分配时间的 GPU-hours 上界，不能冒充 GPU utilization 或实际账单。

## 数据与资产门禁

默认 embedding receipt：

    artifacts/data/formal-v1/train/embeddings-receipt.json

receipt 必须满足 schema_version=1/status=passed/split=train、原始 base variant、FP32[512,4096]，并绑定以下真实内容：

- model_manifest 指向 configs/wan_converted_assets.json，含实际 sha256。
- dataset_manifest 指向冻结的 data/protocol/formal-v1/manifest.json，版本与训练协议相同。
- prompts 含 train.txt 的 path/sha256/count；与 manifest.splits.train.count 相同，且 path/sha256 必须逐项绑定 manifest.splits.train.prompts；实际行数也核验，不得使用8条 smoke fixture。
- parquet_files 每项包含 project-relative path、size、sha256、rows。实际 shard 集合和总行数必须完全相符；未列出的 Parquet 会被拒绝。
- validation 包含 reader-audit.json 的 path/sha256、status=passed、cpu_adapter=true；控制器实际读取audit核row_count、dtype_counts、真实batch及shape/dtype/逐位一致性、data_root_unchanged和Parquet inventory，不只信外层passed。
- manifest.splits.dev.validation_json 是 path/sha256 对象，指向标准 data/caption validation JSON；其条目数与 dev.count 一致，caption顺序与冻结dev.txt逐行相同。训练不把 final-test embeddings 加入 data_root。

模型必须是 models.lock 中的原始 native-conversion-v1 本地转换资产，完整 completion receipt 与文件尺寸先过门禁，随后重新计算所有模型文件 SHA256。teacher/student/critic 的 init_from 都在合并时强制指向这个同一原始 base；teacher frozen，student/critic 全参训练，不用 FastWan warm start 或 LoRA。

require_existing_parquet_cache 保持上游 false。当前 CPU reader audit 的只读扫描不创建真实 map_style_cache；不能宣称该缓存已验。未来首次四卡正式数据短验证需让上游 rank0 建立 metadata cache 并完成 barrier，记录实际 reader/sampler 验收；本轮不另写未经验证的 cache writer。缓存不替代 Parquet 全量 hash 门禁。

## 四卡与 smoke 证据

未来执行示例（本轮不得执行）：

    bash scripts/train_distill.sh --run-dir runs/formal/base-v1 \
      --preflight runs/ACTUAL_4GPU_PREFLIGHT/report.json \
      --nccl-report runs/ACTUAL_NCCL/report.json \
      --smoke-report runs/day1-smoke/acceptance.json --execute

preflight 必须是当前环境工具的 mode=executed/passed=true/errors=[]，probe 包含4张H100、FA3/native/varlen 前反向通过。NCCL 是独立报告，不得用单卡 preflight 替代：

- schema_version=1、check=nccl_collectives、status=passed、passed=true、gpu_checked=true、expected_gpus=world_size=4、backend=nccl、collectives_passed=true。
- observed_devices 的4个 UUID、ranks 的4个 device_uuid 与启动前 nvidia-smi 当前分配集合一致。
- ranks 恰为 rank/local_rank 0–3；每 rank 的 all_reduce/all_gather/broadcast/barrier/passed/process_group_destroyed 都为 true。
- 当前4个设备均为至少70GiB的H100；CUDA_VISIBLE_DEVICES 只接受确切物理 index 或完整 UUID。现有 environment preflight 本身不含 UUID；设备身份绑定来自 NCCL/current query，不能声称 preflight 具备它未记录的 UUID。

smoke acceptance.json 必须由未来真实运行证据生成，不能复制以下字段后填 true 冒充完成。严格 schema：

    {
      "schema_version": 1,
      "check": "dmd2_training_to_inference",
      "passed": true,
      "world_size": 4,
      "start_step": 20,
      "resumed_total_step": 40,
      "checkpoint": {"path": "runs/day1-smoke/checkpoint-40"},
      "commands": {
        "train":  {"path": "ACTUAL_DAY1_RECEIPT.json", "sha256": "ACTUAL_SHA256"},
        "resume": {"path": "ACTUAL_DAY1_RECEIPT.json", "sha256": "ACTUAL_SHA256"},
        "export": {"path": "ACTUAL_DAY1_RECEIPT.json", "sha256": "ACTUAL_SHA256"},
        "infer":  {"path": "ACTUAL_DAY1_RECEIPT.json", "sha256": "ACTUAL_SHA256"}
      },
      "export": {
        "path": "artifacts/models/day1-student",
        "verified": true,
        "files": [{"path": "ACTUAL_EXPORTED_FILE", "sha256": "ACTUAL_SHA256"}]
      },
      "video": {
        "path": "ACTUAL_SMOKE_VIDEO.mp4", "sha256": "ACTUAL_SHA256",
        "passed": true, "num_frames": 77, "height": 448, "width": 832, "fps": 16
      },
      "cost": {"status": "measured", "wall_seconds": 1, "gpu_hours": 1}
    }

数值1仅说明 JSON 数字类型，不是可采用的测量值；不要生成该示例为 passed 文件。export.files 须覆盖实际 model_index.json 和全部 transformer safetensors。四个 commands 引用真实 Day1 status=succeeded/returncode=0 的回执；train/resume 必须四 rank，resume 必须加载原 checkpoint-20，export 必须 --role student --verify。infer 必须独立 generate 进程，且其 input_sha256 绑定 WanDMDPipeline/4步/CFG1/shift8/77×448×832/16fps 的实际 config。checkpoint-20/40 均要 .complete 精确标记、metadata、四 rank RNG 与非空 DCP shards；40元数据必须符合原始三角色 baseline。cost 必须是实际测量；budget.basis 的 hash 绑定同一个报告。

## 配置、恢复与证据保存

正式配置保持：4GPU HSDP shard4/SP1/TP1；77×448×832、latent20；batch1/rank、accumulation1；simulate 四步 DMD2；teacher score CFG4.5；FA3 dense eager、full gradient checkpointing、FP32 master parameters。上游通常以 BF16 autocast 计算；实际 parameter/optimizer dtype、显存与耗时仍要四卡测量。

相对上游 recipe 明确变更：text_only、本地模型/Parquet/dev 输入、loader workers0、checkpoint/validation 每200 outer iterations、retain3、validation CFG1、strict completion gate、tracking disabled。这些属于冻结 baseline 配置，不能在 candidate 结果可见后静默修改。

所有写路径和输入路径须在 project 内且不能经过 symlink。run 必须独立位于 runs/formal/<ID>；新 run 拒绝已有内容，恢复只接受同 run 的 checkpoint。初始 manifest 绑定协议、overlay、data receipt、原始模型 manifest/receipt、上游 recipe/base SHA/patch SHA。恢复时身份必须一致；允许更换当前四卡分配，但新的 GPU/NCCL 报告仍须通过并单独留证。恢复会还原完整 DCP optimizer/dataloader/callback/RNG 状态，不重置学习率。重试同一个checkpoint和总目标会生成新的UTC配置/attempt，保留旧失败配置；若目标checkpoint目录已存在（包括不完整产物），先停下审查，不自动覆盖。

run 保存每次唯一runtime/<UTC>/完整配置、manifest.json、attempts/<UTC>/receipt.json、inputs/中绑定的小文件快照、merge.log、train.log 和最新 status.json；不复制模型或Parquet大文件。launcher及依赖的本项目门禁代码也记录hash，恢复时拒绝漂移。成功不仅要求进程 exit0，还要求目标完整 checkpoint；失败、timeout 和中断也保留回执，杀死本次 torchrun 进程组，不能遗留后台 worker。并发 launcher 通过内核文件锁拒绝相同 run。无隐式下载、安装或外部 tracking 消息。

本入口不执行 RBA、评测或发布。smoke通过不能证明质量；正式 checkpoint 的选择和 dev/final-test 仍遵循 EXPERIMENTS，单次日志耗时不自动成为正式性能结果。

## 已核验的末步保存与 CPU schema 证据

锁定 trainer.py:361–367 在正常循环结束后调用 on_train_end，再调用 checkpoint_manager.save_final(last_step)。checkpoint.py:455–457 在 save_steps>0 且本步尚未保存时直接 save(step)，不要求 step 是周期的倍数。正式入口拒绝非正 checkpoint cadence；例如 --steps 123 仍应生成 checkpoint-123。异常提前退出不保证目标checkpoint，控制器仍明确失败并保留最近完整DCP。

准备阶段已用 UF_PYTHON 的真实 load_run_config 和实际 TrainingConfig/DataConfig/WanT2V480PConfig 解析 recipe+formal overlay；未实例化模型、启动torchrun或CUDA/process group。reader式namespace bootstrap跳过无关GPU package initializers；局部registry仅把已识别的本地WanPipeline绑定实际Wan配置类，未声称验收整个自动发现入口。证据在 runs/formal-preparation-20261201/real-config-loader-report.json、formal-merged-cpu-schema.json 和 real-config-loader-r2.log；该解析通过不能替代四卡实际反传/保存/恢复。

## Callback seed 与冻结评测 seed 的边界

锁定 ValidationCallback.__init__ 没有独立 seed/evaluation_seeds 参数。validation.py:295–300 在训练开始时读取 training.data.seed；当前正式训练 seed=1000。validation.py:1364 将其写入 sampling_param.seed，:1406 传入回调的 generator。不要将未知 seed 字段放入 callbacks.validation 的 **pipeline_kwargs 后假定生效；这不会改变回调的 self.seed。

当前 WanDMDPipeline 包含 InputValidationStage；input_validation.py:32–42、:60 每次 forward 会以 seed+i 重新建立 CPU generators，而不是继续使用传入的回调 generator。LatentPreparationStage:98、:136–140 消费该 generator，Wan DMD 转移噪声也使用 batch.generator[0]（wan/stages/dmd.py:162–164）。因此当前单视频 callback 每个 checkpoint 使用训练 seed1000 的固定噪声路径，没有按 step 递增；回调保存 validation_rng 状态不能解释为其使用了冻结的评测 seeds。

冻结 manifest 的 evaluation_seeds=[2026,2027] 属于独立正式评测协议。当前每200步的 callback 视频仅用于开发诊断，不作为该双seed协议的 checkpoint 正式选点/配对质量结果。不要为了评测改动 training.data.seed；正式选点与最后质量比较需要后续独立评测入口逐 prompt/seed 显式注入并验证2026和2027，关联 checkpoint、采样配置与产物。该入口尚未由本训练 launcher 验收。
