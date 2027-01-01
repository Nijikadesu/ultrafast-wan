# 来源与方法

上游软件的完整提交标识记录在[源码锁](../configs/upstreams.lock.json)中，模型权重和数据各有独立的校验清单。

## 模型、训练与算子

- [Wan2.1](https://github.com/Wan-Video/Wan2.1) 和 [Wan2.1-T2V-1.3B 模型卡](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)提供模型结构和基础权重。[转换锁](../configs/wan_conversion.lock.json)列出原始文件、参考配置、官方转换脚本与 UMT5 实现的版本。
- [DMD2](https://github.com/tianweiy/DMD2) 提供分布匹配蒸馏方法。[FastVideo 的 Wan DMD2 配方](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/examples/train/configs/distribution_matching/wan/dmd2_t2v_fa3.yaml)提供训练、恢复、导出和推理实现。
- [FlashAttention](https://github.com/Dao-AILab/flash-attention/tree/6de69f35f73de320fb4340a408755a6a14fb1f06) 提供 Hopper 后端。[兼容补丁](../patches/README.md)处理 FA3 变长接口的 dropout 参数。
- [Faster-SelfForcing 的选择性激活检查点实现](https://github.com/AI4AI-for-Anything/Faster-SelfForcing/blob/c9df0f55c66c083f2381443cea22ad80d86a7d4b/wan/modules/sac.py)是[保留注意力输出](../src/ultrafast_wan/attention_checkpoint_wan.py)的设计参考。项目在 FastVideo 的双向 Wan 模型上为 FA3 注册选择策略。
- [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/223a085a297ca3ca058ad1cca56f034afe3bbac7) 提供性能分析工具与验证方法。具体用途见 [RBA 使用披露](../rba/README.md)。

## 提示词与评测

- [Self Forcing 的公开文本](https://huggingface.co/gdhe17/Self-Forcing/tree/f48227f5ec5bf61819d498ca2ae85d6480a892be)来自过滤与扩写后的提示词集合。原始提示词来源见 [VidProM](https://huggingface.co/datasets/WenhaoWang/VidProM)，项目抽样方法见[数据划分](DATA.md)。
- [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) 用于图文及帧间特征相似度。[IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) 提供 MUSIQ-SPAQ。画质维度参考 [VBench](https://github.com/Vchitect/VBench)，本项目使用固定的 32 条留出提示词。
- [pytorch-fid](https://github.com/mseitzer/pytorch-fid) 提供 Inception 特征。视频特征使用 Kinetics-400 I3D。教师输出作为参考分布，详见[评测结果](HELDOUT_EVALUATION_V2.md)。
