# 四 rank NCCL 准备与验收

此入口是单节点四张完整 H100 的独立通信检查。默认 dry-run 不查询 GPU、不导入 Torch、不创建 run 目录；显式 --execute 才检查实际分配并启动 torchrun。本次准备任务不执行真实四 rank 或训练，真实通信状态仍 pending。

先查看计划：

    source ${WORKSPACE_ROOT}/activate.sh --keep-proxy
    cd ${PROJECT_ROOT}
    source scripts/activate_project.sh
    bash scripts/check_nccl.sh --run-dir runs/nccl-<unique-run-id>

四卡分配和执行授权就绪后，追加 --execute。单卡会在 inventory 门禁拒绝，保存 failed report/controller.log，绝不启动 torchrun 或导入 Torch。UF_EXECUTE=1 不能代替显式参数。已有输出目录拒绝复用。

## 检查范围

- nvidia-smi 记录 physical index、UUID、型号、容量、PCI bus。要求四张唯一完整 H100，每卡至少75GiB，拒绝MIG、重复、单卡或其他型号。
- CUDA_VISIBLE_DEVICES 的整数按 nvidia-smi physical index 解释，亦支持唯一GPU UUID前缀；完整UUID最明确。子进程可见顺序固定为核验过的完整UUID列表。
- nvidia-smi topo -m 原文必须包含四张选中设备的标签。这是拓扑记录，不是互联带宽或训练扩展效率测试。
- 单节点 torchrun 固定四rank、零自动重启。LOCAL_RANK绑定设备后，核实际Torch UUID、型号、容量、visible count；记录rank/localrank/world size与runtime/NCCL版本。
- FP32 all-reduce SUM测试1、1024、1048576个元素，rank输入分别为1/2/3/4，所有元素须精确为10，rtol=atol=0。另查rank编码int64 all-gather、rank0广播256个FP32元素及barrier。
- 默认collective/process-group timeout120秒、torchrun总wall-clock timeout300秒。--timeout-seconds与--launcher-timeout-seconds可显式调整并留证；launcher必须大于collective。只在子进程设置NCCL blocking wait/async error handling，不修改NCCL链路、算法或系统配置。
- rank finally销毁进程组；launcher超时/中断向本次torchrun进程组TERM，必要时KILL，torchrun负责worker关闭。异常非0退出。缺rank结果、错误UUID、数值或清理失败都不能产生PASS。

## 持久化契约

默认新目录 runs/nccl-<UTCtimestamp>/，--run-dir可指定project/runs下全新目录。目录已有即拒绝，成功和失败记录都保留。

- report.json：聚合状态、时间、精确argv、脚本SHA、config hashes、observed_devices、ranks、topology、runtime_versions。
- controller.log、torchrun.log：门禁与launcher/worker原始输出。inventory拒绝时没有torchrun.log。
- inventory.json、nvidia-smi-topo-m.txt：通过四卡inventory后保存。
- rank-0.json至rank-3.json：各rank实际UUID/容量、runtime版本与每项collective结果。失败traceback同目录保存。
- NCCL日志在本run内nccl.<host>.<pid>.log。不会打印环境变量全集或凭证。

依赖者必须要求 schema_version=1、check=nccl_collectives、status=passed、passed=true、gpu_checked=true、expected_gpus=world_size=4、backend=nccl、collectives_passed=true；四rank的passed与每项collective为true、UUID唯一且与当前分配一致。planned/failed/interrupted都不能充当通过证明。gpu_execution_attempted区分是否真正启动过GPU workers。

该报告独立于环境preflight，不验证FA3、模型资产、FSDP显存、训练反向、optimizer、checkpoint恢复或质量。正式训练同时需要当前分配的环境preflight、此NCCL报告与smoke闭环证据。换节点或设备后重新验收。

## 离线检查

    python3 -m unittest discover -s tests -p test_nccl.py -v
    bash -n scripts/check_nccl.sh

单测只验证计划、路径、可见性、拒绝、报告和命令契约，不导入Torch、不启动torchrun，不构成真实NCCL验收。


## 准备阶段实际证据（2026-12-01，Asia/Shanghai）

- CPU02系统Python3.8.10的10项依赖无关NCCL单测通过；控制器/测试Python3.8 AST、wrapper Bash语法与默认dry-run通过。默认计划没有GPU查询、Torch导入、进程启动或run目录写入。
- 在GPU01先以只读nvidia-smi确认实际只有一张GPU，再执行单卡拒绝测试。预期exit2，report为failed、observed_devices长度1、gpu_checked=false、gpu_execution_attempted=false，没有torchrun.log或rank结果，因此没有通信或训练执行。
- 拒绝证据目录：runs/nccl-preparation-20261130T171834Z-12115/。single-refusal-check.json为refusal_gate_passed；single-refusal-launch.log保留调用输出；single-gpu-rejected/report.json和controller.log保存受控失败。UTC目录时间对应本地2026-12-01，不是四卡PASS。
- check_workspace、固定CLI优先级与应用状态/TMPDIR路径containment检查通过；没有更改工作区配置、Conda base、HOME、共享库或代理状态。

真实四rank设备绑定、NCCL数值、topology capture和超时/清理的实际运行仍pending；单测中的超时为mock，不宣称已在真实GPU故障下验证。
