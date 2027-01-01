# 系统结构

项目通过 Python 控制器和 Bash 入口调用固定版本的 FastVideo。模型与数据加载前先校验文件摘要，训练和推理使用独立配置。

```mermaid
flowchart TD
    W[Wan2.1 原始权重] --> V[格式转换与逐张量验证]
    P[固定提示词数据] --> S[去重与分层抽样]
    S --> T[训练集 5000]
    S --> D[开发集 8]
    S --> H[留出集 32]
    T --> U[UMT5 文本嵌入]
    U --> M[DMD2 训练]
    V --> M
    D --> M
    M --> C[第 4000 轮学生权重]
    C --> B[原始推理]
    C --> F[VAE 与 DiT 融合推理]
    H --> B
    H --> F
    V --> R[50 步教师推理]
    H --> R
    B --> Q[配对耗时与保真度]
    F --> Q
    F --> A[画质与文本匹配]
    F --> X[教师参考分布距离]
    R --> X
```

## 模型与优化

[四步训练配置](../configs/train/formal_dmd2.json)从相同的 Wan 权重初始化冻结教师、学生和 critic。训练采用模拟 rollout，每轮更新 critic，每五轮更新一次学生。不同步数的学生分别从基础权重开始训练，详见[步数对照](STEP_ABLATION.md)。

[训练优化](TRAINING_ACCELERATION.md)将 CPU EMA 更新移到后台线程，并在部分反向重计算中复用 FA3 输出。[推理优化](../rba/inference/README.md)合并 VAE 的归一化、缩放和激活操作，并融合 DiT 门控残差及布局转换。计时和数值检查分别运行。

## 代码布局

| 目录 | 用途 |
| --- | --- |
| [configs](../configs/) | 模型与依赖版本、几何参数、训练和推理配置 |
| [src/ultrafast_wan](../src/ultrafast_wan/) | 输入校验、训练控制器、EMA、激活检查点及推理算子 |
| [scripts](../scripts/) | 运行环境、单卡及多卡命令入口 |
| [tools](../tools/) | 转换、数据准备、导出、评测和离线检查 |
| [rba](../rba/) | 训练和推理的性能分析与数值检查 |
| [tests](../tests/) | CPU 单元测试与本地模拟输入 |

`third_party/` 保存上游检出，`artifacts/` 保存权重和中间数据，`runs/` 保存日志、配置、计时与生成结果。这些目录只在本地创建。
