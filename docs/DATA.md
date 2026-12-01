# 正式数据与文本预处理

## 数据选择与来源

本项目使用 Self Forcing 公开的 filtered-and-expanded VidProS/VidProM prompt release。其论文 Appendix A 描述约1M VidProS经筛选后约250k，再由Qwen2.5-7B扩写；公开文件沿用vidprom命名。我们实测固定文件248,221行、145,875,068 bytes，从中选5,000训练、8开发、32最终测试。该规模是四H100/一周预算下的子集，不是论文原训练规模，也不复现其因果训练或14B real-score teacher。

- [Self Forcing论文](https://self-forcing.github.io/static/self_forcing.pdf)，Appendix A，第16页。
- [固定版本公开文件和README](https://huggingface.co/gdhe17/Self-Forcing/tree/f48227f5ec5bf61819d498ca2ae85d6480a892be)。
- [原始VidProM数据卡](https://huggingface.co/datasets/WenhaoWang/VidProM)。
- 固定revision：f48227f5ec5bf61819d498ca2ae85d6480a892be。
- 文件SHA256：7896742f468bc8aef9e4547424d1ce0a951acdb2a82233790155401a99bf5aa5。

FastVideo公开Wan Sparse-Distill文档使用600k synthetic latents和更大集群；这里采用已锁定的dense/text-only DMD2，不下载该大视频/latent数据集。仅共享模型族或数据来源不能称同规模复现。

## 许可与公开范围

上述固定Self Forcing revision的README为CC-BY-NC-SA-4.0；原始VidProM prompts为CC-BY-NC-4.0。本项目数据按上游非商业、归因、相同方式共享要求管理；代码license不覆盖prompts。课程研究使用和公开代码分开，完整源文本、划分和embeddings留在ignored目录。Git保存来源锁、抽样器、清单hash、分布和复现命令；公开数据/权重前仍需核对相应许可和单独发布授权。

## 确定性抽样与隔离

来源锁为[源数据锁](../configs/prompt_source.lock.json)，seed20261201。规则：NFKC与空白清理、规范化内容哈希去重，保留20–220词、英文字符占比至少95%的文本，排除URL/CLI参数样式。源文件有475条超词数、28条字符/URL/CLI排除，合计247,718条候选。

8类粗粒度主体：人、动物、植物、景观天气、建筑室内、交通、物体食物、幻想/其他。主体以关键词与开头位置加权；最后一类包含未匹配文本。每类选630条，类内对词数分箱（<80、80–139、140–220）×运动标签×镜头标签的非空格轮转，候选按seeded SHA排序。配额不足报错，不静默填充。再按独立seeded hash分出每类625训练、1dev、4final。

所有选中数据与已有smoke逐条做3-word-shingle Jaccard检查，阈值0.8，倒排索引精确计算词面重合；规范化跨split交集为0。该方法是**启发式覆盖抽样**，不保证严格语义均匀，也不保证语义近重复全部排除。记录源行号、原始/规范化hash、主体与标签，支持逐条追溯。

| 划分 | 条数 | 每主体 | 词数短/中/长 | 运动标签有/无 | 镜头标签有/无 |
| --- | --- | --- | --- | --- | --- |
| train | 5000 | 625 | 2012/2023/965 | 2492/2508 | 2617/2383 |
| dev | 8 | 1 | 3/3/2 | 6/2 | 6/2 |
| final-test | 32 | 4 | 11/13/8 | 16/16 | 15/17 |

独立质量评测seeds预设2026/2027，相应runner仍待后续评测阶段实现。训练内callback实际沿用training seed1000，仅作固定噪声开发诊断，不能写成2026/2027正式对照。Dev用于开发与选点，final-test在最终权重/配置冻结后评测，不回流调参；此处只编码文本，未生成或查看final-test模型输出。冻结文件在data/protocol/formal-v1/manifest.json；每个split有txt、带源行号jsonl及hash。数据冻结不等于整体RBA judge或正式训练预算已冻结。

## 使用与产物

每个服务器Bash shell先进入已有工作区：

```bash
source ${WORKSPACE_ROOT}/activate.sh
cd ${PROJECT_ROOT}
source scripts/activate_runtime.sh
# 默认只有计划；首次获取和冻结使用显式execute。
python3 tools/prepare_formal_data.py fetch
python3 tools/prepare_formal_data.py fetch --execute
python3 tools/prepare_formal_data.py build --execute
bash scripts/preprocess_formal_text.sh
bash scripts/preprocess_formal_text.sh --execute
```

已有冻结输出不得重建覆盖；修改数据须新版本/新目录并更新受影响协议。下载只取146MB文本和固定README，不取视频。使用工作区现有代理时需保持既定SSH反向隧道，内部wrapper不会覆盖手动代理选择；无需重装环境或重登HF。

正式preprocess使用真实固定FastVideo单GPU UMT5，沿用normal Wan FP32 encoder计算、保存FP32[512,4096]；text_only，无视频/VAE编码或ODE轨迹。每64条一shard，flush64，train/dev/final-test物理目录独立，训练只接train目录。5000条未压缩tensor payload约39.06GiB；压缩大小和运行耗时以验收结果实测为准。

输出为artifacts/data/formal-v1/{train,dev,final-test}/，每个split完成后才生成embeddings-receipt.json。实际CPU审计流式检查全部行，并通过真实trainer factory/Dataset/DataLoader/collator读取一批；为CPU隔离的world/rank、metadata发现、pin memory及package初始化适配继续记录，不据此声称四卡sampler/barrier通过。原始reader工具增加--expected-rows，默认8条smoke兼容不变。

原始执行证据在runs/formal-data-prep-20261201/及runs/formal-embeddings-20261201/；最终状态见[STATUS](STATUS.md)。正式训练接续见[TRAINING](TRAINING.md)，NCCL工具见[NCCL](NCCL.md)。

## 跨checkout复现的判据

跨checkout核验固定源文件和各split的txt/jsonl/validation JSON内容hash。数据manifest还包含实际执行代码的指纹；下载/路径门禁维护后，新的manifest元信息hash可能变化，而prompt payload应保持字节一致。新运行应绑定自己生成的manifest与receipt，不能改写已有运行的冻结证据。当前服务器保留执行时源码快照与inputs，维护后另做payload重建对照，明确元信息指纹与数据内容的区别。

## 本轮实际编码结果

| Split | 行数 | Shards | Parquet bytes | 非零context行数范围 |
| --- | --- | --- | --- | --- |
| train | 5000 | 79 | 10,359,085,616 | 27–306 |
| dev | 8 | 1 | 18,111,049 | 99–219 |
| final-test | 32 | 1 | 69,383,848 | 91–260 |

共5040行/81shards/10,446,580,513 bytes，全部真实编码与全行审计passed，各split真实CPU reader批次逐位对照passed，总任务exit0。没有最终视频质量输出或训练；四卡sampler、metadata-cache barrier和预算仍待后续。证据见[正式准备验收](validation/formal-preparation-2026-12-01.md)。
