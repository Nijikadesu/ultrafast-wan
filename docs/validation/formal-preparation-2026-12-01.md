# 正式训练前准备验收 — 2026-12-01

用户授权完成不依赖四卡的准备，并明确不启动正式训练。节点H100 GPU node为单张H100 80GB；共享项目${PROJECT_ROOT}。此记录分开报告真实文本编码、CPU软件验证和待四卡门禁。

## 数据来源、冻结与重建

使用Self Forcing固定revision f48227f5ec5bf61819d498ca2ae85d6480a892be公开扩写文本，实测248221行、145875068 bytes，SHA256 7896742f468bc8aef9e4547424d1ce0a951acdb2a82233790155401a99bf5aa5；该revision README明确CC-BY-NC-SA-4.0，原始VidProM prompts为CC-BY-NC-4.0。源码license不覆盖数据；完整文本不入Git。

seed20261201，8类主体各625train/1dev/4final，最终5000/8/32。层内按length/motion/camera覆盖轮转，规范化与词面3-shingle Jaccard≥0.8检查，选中数据与smoke隔离；不声称严格语义均匀。详情与实际分布见[DATA](../DATA.md)，源锁[在此](../../configs/prompt_source.lock.json)，数据hash/receipt锁[在此](../../configs/formal_data.lock.json)。

从固定源独立重建，train/dev/final-test txt、jsonl和两个validation JSON共8个payload逐字节一致。metadata含执行代码指纹，因此跨维护版本以payload hashes为复现判据；新运行单独绑定自己的manifest。初次直连失败、代理隧道缺失失败、恢复既定隧道后成功，三次日志均保留，没有更改全局代理或重新登录HF。

## 真实单卡UMT5与reader

实际运行bash scripts/preprocess_formal_text.sh --execute，调用锁定FastVideo v1 text_only，三个split分别编码；normal Wan UMT5 FP32计算，FP32[512,4096]保存，samples_per_file/flush_frequency64，无视频/ODE数据。三个encode、三个reader audit和总任务全部exit0。

| Split | Rows | Parquet files | Bytes | 非零context行数 |
| --- | --- | --- | --- | --- |
| train | 5000 | 79 | 10359085616 | 27–306 |
| dev | 8 | 1 | 18111049 | 99–219 |
| final-test | 32 | 1 | 69383848 | 91–260 |

全部5040条caption/ID、字节数/dtype/shape、finite/nonzero、payload唯一性和零padding检查通过；每个split实际trainer factory→Dataset→StatefulDataLoader→collator读1batch，并与源行逐位相等。每条未达到512个非零context行。总计10446580513 bytes，最后GPU0MiB/0%。这不是训练、质量或性能结果。

reader使用CPU world1/rank0、只读metadata发现、pin_memory关闭和无关GPU package initializers隔离；未执行真实4rank sampler/cache同步。采用流式行审计，只保留索引/hash/轻量报告，不持有5000个tensor。脚本新增--expected-rows，默认8仍兼容，旧smoke数据真实回归passed。

## 正式配置、启动器与NCCL工具

[Formal launcher](../TRAINING.md)已实现：原始同一1.3B base初始化teacher/student/critic、dense四步DMD2、4GPU HSDP shard4、77×448×832、student CFG1/shift8，配置/数据/模型/源码/hash/四卡报告/smoke/预算/完整DCP恢复/独立run日志与累计wall/GPU-hour门禁。默认dry-run；4000 outer为目标，interval5对应从零最多800次generator更新。正式protocol仍draft、budget pending，不能正式execute。

17项CPU单测覆盖真实失败门禁；实际锁定load_run_config及TrainingConfig/DataConfig/WanT2V480PConfig解析passed。CPU加载绕过无关family eager discovery，并将本地WanPipeline注册到真实WanConfig；未初始化CUDA/PG或实例化模型。训练内callback使用固定seed1000，仅作开发诊断；独立正式质量seeds2026/2027的评测runner尚待后续。

[NCCL工具](../NCCL.md)已提供4唯一完整H100/UUID绑定、多个SUM数值/allgather/broadcast/barrier、collective/launcher timeout、清理与原始报告。10项CPU单测通过，实际单卡拒绝exit2且gpu_execution_attempted=false，无torchrun或rank输出。真实四卡通信仍未执行。

收尾审查补充写入前路径containment、实际converted teacher绑定、源码/模型receipt记录和下载后README失败重试验收；本次实际输入路径与teacher已逐项核对。原执行代码快照和hash保留，硬化没有改变tensor计算；维护后payload重建对照另存。

## 证据与验收命令

- runs/formal-data-prep-20261201/：下载失败/成功、抽样、原执行源码快照、embedding-inputs、旧smoke reader回归、重建对照。
- runs/formal-embeddings-20261201/：完整command/原日志/inputs、三个reader报告、总manifest。
- artifacts/data/formal-v1/{train,dev,final-test}/：真实Parquet及各embeddings-receipt。
- runs/formal-preparation-20261201/：17项launcher tests、actual CPU loader、merge配置与SHA。
- runs/nccl-preparation-20261130T171834Z-12115/：10项tests、真实单卡拒绝；目录ID为UTC，本记录日期为北京时间。

最终提交前运行tools/verify.py --plans（118项tests、11个默认计划）、tools/check_repo.py、git diff --check以及check_workspace/固定CLI路径检查；最终原始日志保存在runs/formal-data-prep-20261201/repository-final.log等。本机Python3.14有2项需pinned checkout的检查跳过，服务器必须实际执行这些项。

## 剩余门槛

同节点四H100分配→四卡preflight/NCCL→20→恢复至40 outer smoke→完整student导出/四步视频→正式数据真实分布式短验证（包括rank0 metadata cache及barrier）→按实测成本冻结预算。当前训练、RBA、final-test视频、正式质量/速度评测与push/发布均未执行。环境、原生及转换权重沿用，未重装或重下载模型。

最终结果：服务器118项tests全过（无skip）、11个默认计划通过、真实formal train数据门禁通过、维护后8个payload重建一致、whitespace/workspace/固定CLI检查通过；final-verification.exit=0。本机118项中2项因未复制pinned checkout而skip，其他通过。整体protocol仍draft/budget pending；完整准备验收不代表已执行训练。
