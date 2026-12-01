# 单节点四 H100 集群启动

资源配置：**1 node、4张完整H100 80GB、1个启动进程**。CPU/内存至少沿用已验收单卡容器的8CPU/128GiB；四卡实际峰值仍需本次smoke测量。共享/data和已有runtime、权重、smoke数据必须可见。

将以下内容作为集群的启动命令（Bash）：

```bash
bash -lc '
source ${WORKSPACE_ROOT}/activate.sh --keep-proxy
cd ${PROJECT_ROOT}
source scripts/activate_runtime.sh
exec bash scripts/cluster/run_four_gpu_smoke.sh --execute
'
```

入口本身也包含相同初始化，可直接使用绝对路径：

```bash
bash ${PROJECT_ROOT}/scripts/cluster/run_four_gpu_smoke.sh --execute
```

**不要在外层加torchrun/mpirun，也不要启动4份Bash入口。** 工具内部负责NCCL/训练的4rank；最终推理是第一张已分配GPU上的独立进程。保留调度器CUDA_VISIBLE_DEVICES，不硬编码0,1,2,3。不需要nohup，前台进程交给集群管理。

默认省略--execute只打印计划。仅验卡与环境可添加--checks-only --execute。可用--run-id my-quad-smoke-001固定日志目录；使用新ID，已有产物受到覆盖保护。

执行顺序：workspace/runtime激活→NCCL数值/设备绑定→四卡FA3/native环境检查→8条smoke数据训练20个outer→完整恢复至累计40→严格导出student→独立四步视频。任一步失败立即停止，保留原日志。40是累计目标，不是再跑40轮。

默认证据在runs/cluster/quad-smoke-<UTC>-<PID>/：cluster.log、manifest.json、status.json、logs/、nccl/report.json、preflight/report.json、train-smoke/checkpoint-20与checkpoint-40、inference/。导出模型在artifacts/models/<run-id>-student/。初始化失败前的错误由集群stdout/stderr保存。

成功状态只代表命令链完成。仍需查看loss/梯度/状态恢复和视频内容，生成真实smoke验收与实测成本报告；不会自动填正式训练ready或启动4000轮。正式5000条数据、预算冻结与长跑入口见[TRAINING](TRAINING.md)，真实四卡结果以实际运行证据为准。

本入口已做Bash语法、默认计划/--checks-only及参数拒绝检查；未在准备节点执行真实四卡任务。
