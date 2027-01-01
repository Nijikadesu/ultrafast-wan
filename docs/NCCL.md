# 四卡 NCCL 通信检查

[通信检查程序](../tools/check_nccl.py)验证单机四卡训练所需的设备映射和集合通信。进入[运行环境](ENVIRONMENT.md)后，先用一条命令查看计划，再在四张设备可用时执行第二条。

```bash
bash scripts/check_nccl.sh --run-dir runs/nccl-check
bash scripts/check_nccl.sh --run-dir runs/nccl-check --execute
```

## 检查条件

1. 读取可见设备列表，要求四张互不重复的完整 H100，每张至少 75 GiB，排除 MIG。可见设备按物理编号或可唯一识别的 GPU 标识选择。
2. 记录设备拓扑。启动四个本地进程，核对每个进程实际使用的 CUDA 设备与分配结果。
3. 分别对 1、1,024、1,048,576 个 FP32 元素进行求和。各进程依次输入 1、2、3、4，所有输出元素均应等于 10。
4. 检查整数 all-gather、从 rank 0 广播的 256 个 FP32 元素以及 barrier，最后销毁进程组。

## 输出

`runs/nccl-check/report.json` 汇总结果，各进程的回执记录设备和数值检查。后续[训练](TRAINING.md)核对当前分配与该回执中的设备集合。更换分配后请使用新目录重新检查。原始拓扑文件和设备标识保留在本地。
