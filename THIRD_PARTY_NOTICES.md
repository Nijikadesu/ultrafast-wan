# Third-party software, models and data

The repository's [MIT license](LICENSE) applies to original project code and documentation. Files carrying a separate SPDX license identifier retain that license. Upstream code, models and data retain their own terms. Refer to the [source lock](configs/upstreams.lock.json) and [attribution notes](docs/SOURCES.md) for revisions.

| Component | Use |
| --- | --- |
| [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [Diffusers](https://github.com/huggingface/diffusers) | Model architecture, pretrained weights, reference configuration and format conversion |
| [DMD2](https://github.com/tianweiy/DMD2) and [FastVideo](https://github.com/hao-ai-lab/FastVideo) | Distillation method, Wan training recipe, export and inference |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | Attention kernels |
| [Faster-SelfForcing](https://github.com/AI4AI-for-Anything/Faster-SelfForcing) | Selective activation checkpointing design reference |
| [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) | Profiling tools and validation workflow, described in the [usage disclosure](rba/README.md) |
| [Self Forcing](https://huggingface.co/gdhe17/Self-Forcing/tree/f48227f5ec5bf61819d498ca2ae85d6480a892be) and [VidProM](https://huggingface.co/datasets/WenhaoWang/VidProM) | Prompt sources, with CC BY-NC-SA 4.0 and CC BY-NC 4.0 terms respectively |
| [CLIP](https://github.com/openai/CLIP), [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch), [VBench](https://github.com/Vchitect/VBench) and [pytorch-fid](https://github.com/mseitzer/pytorch-fid) | Evaluation models, implementations and metric references |

External dependencies are fetched separately. Preserve the upstream notices and review the applicable model and dataset terms before redistributing any artifacts.
