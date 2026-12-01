# 任务看板与文件所有权

状态：`todo` 未开始；`in_progress` 已认领；`review` 已交付待集成；`done` 有验收证据；`blocked` 记录具体依赖。当前授权包括单卡环境安装/调试；四卡训练、RBA 和正式 benchmark 仍按后续任务边界执行。

## 历史 G0/scaffold

| ID | Owner | 状态 | 范围/文件集合 | 验收证据或依赖 |
| --- | --- | --- | --- | --- |
| M0-COORD | 项目协调者 | done | AGENTS、README、源码锁、协议/manifest、Git | 目录/main、身份、规范已准备；初始化提交由 Git 记录查询 |
| M0-ENV | 环境准备者 | done | 环境工具、install/preflight、ENVIRONMENT、测试 | 13 项环境测试通过；未安装/下载/GPU |
| M0-DAY1 | 训练入口准备者 | done | 四个 wrapper、smoke/infer 配置、prompts、DAY1 | 7 项测试通过；20→恢复40→导出→推理入口准备，真实闭环未执行 |
| M0-DOCS | 文档准备者 | done | Roadmap、实验、报告/blog、架构、流程、验收、来源 | 文档检查通过；维护权已交还协调者 |
| M0-INTEGRATE | 项目协调者 | done | 接口、Python3.8/旧Git/无make兼容、远端复验 | 24 tests 与六个默认计划通过；见 validation/scaffold-2026-11-30.md |

不修改他人独占文件。本次已授权在 SSH 目标目录创建项目、写入文件和初始化本地 Git；GitHub 等托管服务的 push、对外消息和发布不在当前范围内。当前角色名为协作沿用，模型范围仅 Wan1.3B。

## 当前 CPU 准备与后续 milestone

| ID | 建议 owner | 状态 | 单项产物与验收 | 依赖/停止条件 |
| --- | --- | --- | --- | --- |
| D1-ENV-CPU | 项目协调者 | done | 完整依赖、9 基础 imports、精确版本/locked origin、189 包一致性、版本快照、workspace 检查通过 | validation/environment-2026-11-30.md；CPU 实测，不替代 GPU gate |
| D1-ASSETS-CONFIG | 项目协调者 | done | teacher revision/hash 清单、11 配置/tokenizer 文件核验、8 prompts 离线 tokenize | partial receipt；完整19文件/28.93GB权重待后续准备 |
| RBA-SOURCE | 项目协调者 | done | 固定官方 RBA SHA，88 Python/34 Bash 静态检查 | 仅源码准备；未安装任务依赖/运行 agent；Wan adapter 待实现 |
| D1-ENV-SINGLE | 项目协调者 | done | 单H100 native 前向参考、FA2/FA3 前反向与masked数值、4入口help、新shell预检通过 | validation/gpu-environment-2026-11-30.md；不替代四卡/完整模型门禁 |
| D1-ENV | 环境执行者 | todo | 四卡 preflight/容量/互联、完整 teacher 与预处理资产准备 | G1-4GPU+ASSETS；CPU和单卡已过，默认四卡协议未改 |
| D1-USAGE | 项目协调者 | done | 当前架构/使用手册、默认路径与执行边界、修正旧状态 | docs/USAGE.md；文档静态/相对链接及 Bash 示例检查通过；未执行模型任务 |
| D1-ENV-COMPAT | 项目协调者 | done | workspace JIT CC/CXX 默认、FA3 零dropout兼容补丁与精确source门禁 | 77 tests；原始base SHA + patch SHA留证，未改系统或重编CUDA |
| D1-SMOKE | 训练执行者 | todo | 真实 DMD2 反传、保存/恢复、student 导出和视频推理 | D1-ENV；G2；当天不闭环则暂停搜索 |
| P-FREEZE | 协调者/评测执行者 | todo | 正式数据来源/许可、去重、dev8/final32×2、阈值/预算/seed 冻结 | 候选结果可见前完成；smoke 不混入正式划分 |
| T-BASE | 训练执行者 | todo | 原始 recipe baseline、稳定训练成本和自有 checkpoint | D1-SMOKE、P-FREEZE；先测后估预算 |
| T-RBA | 训练优化者 | todo | ≥6 seeds 校准、candidate 配对、官方 judge、真实训练回归 | T-BASE；冻结 judge；成本上限 |
| I-BASE | 推理执行者 | todo | 固定自有 checkpoint 的单卡性能/质量 baseline | T-BASE、P-FREEZE；同负载 |
| I-RBA | 推理优化者 | todo | 独立 frozen inference judge、候选、端到端验证 | I-BASE；阈值不可用结果反调 |
| I-PIPE | 推理执行者 | todo | 半天内 profile 与最有价值的 pipeline 改动 | I-BASE；无瓶颈证据不新增 infra |
| E-FINAL | 独立评测执行者 | todo | 配置冻结后 final-test、六项主要图表和成本汇总 | G3/G4 结果或明确负结果；G5 |
| W-REPORT | 作者 | todo | 课程技术报告、blog、README 证据一致性审核 | E-FINAL；任何未测项明确标记 |
| R-RELEASE | 协调者 | todo | 清理、许可、复现检查、可审查发布包 | G6；push/上传/发布需对应授权 |

## 每次交接的必需记录

```text
Task ID / owner → 接收者 / 日期（Asia/Shanghai）
目标与授权 milestone：
独占文件与实际修改：
依赖、协议与源码 revision：
运行过的命令（注明 static / dry-run / GPU）：
证据：manifest/log/artifact paths，退出码与验收结论
成本：measured / estimated
未解决事项与下一动作：
接收确认与所有权释放：
```

## Backlog，v0.1 不承诺

第二模型/第二分辨率、因果转换、VSA 联合训练、FP8 训练、单请求多卡并行、大型 serving 平台、公开榜单全量评价。只有主交付完成且剩余预算明确时，另设任务和协议；不能让 backlog 侵占报告/复现时间。

## ModelScope 原生权重下载

- D1-ASSETS-MS / Codex / done：按用户指定的 `Wan-AI/Wan2.1-T2V-1.3B` 下载原生权重到 `artifacts/models/Wan2.1-T2V-1.3B/`；22 文件 / 17,573,830,997 bytes 大小与官方 SHA256 全部通过，下载 exit 0；证据位于 `runs/modelscope-wan-download/receipt.json`、`manifest.json` 和 `download-clean.log`。不替代现有 Diffusers teacher 门禁。

- D1-ASSETS-CONVERT / Codex / done：`tools/convert_wan_assets.py`、转换锁/清单、teacher 门禁与相关测试、状态文档；复用官方 Diffusers 映射，将 ModelScope 原生权重离线转为独立 Diffusers 资产，验证来源、参数和重载。

  验收：46 文件 / 17,567,096,954 bytes，三个组件离线重载、全部保存 tensor 一致性、UMT5 短文本前向及 24 block 数值对照通过；独立清单/receipt 和本机入口已配置。证据：`docs/validation/wan-conversion-2026-11-30.md`、`runs/wan-conversion/validation.json`；83 offline tests。未运行 GPU 预处理或训练。

## 转换产物目录归一

| ID | Owner | 状态 | 范围/文件集合 | 验收证据 |
| --- | --- | --- | --- | --- |
| D1-CONVERSION-PATH | 项目协调者 | done | 按用户要求删除占位、重命名转换产物；模型锁、local.env、转换工具、Day 1 门禁及文档同步 | runs/wan-conversion/path-migration.json；46 个文件身份与 receipt 未变；离线检查见 rename-checks.log |

## 单卡文本预处理（2026-12-01）

- D1-TEXT-GPU / 项目协调者 / done：按用户当前授权执行八条 smoke prompts 的真实 UMT5 GPU 预处理，核验 Parquet 内容与训练 reader；保留转换改动和原始日志。证据目录 `runs/text-preprocess-20261201/`，不启动四卡训练或 RBA。

- D1-TEACHER-GPU / 项目协调者 / done：单 H100 原始 teacher 全模型50步视频功能检查；沿用 locked normal Wan1.3B preset，证据 `runs/teacher-sanity-20261201/`。不作为正式质量或性能 benchmark。

## Formal preparation milestone — 2026-12-01

User authorized formal data/splits, single-GPU embeddings, formal launch preparation and NCCL scripts; no formal training.

| Task | Owner | Exclusive files | Acceptance | State |
| --- | --- | --- | --- | --- |
| PREP-DATA | /root | formal data/embedding tools and lock; data protocol payloads | pinned provenance, deterministic nonoverlapping 5000/8/32 splits, actual embeddings and reader audit | validated; runs/formal-embeddings-20261201/manifest.json |
| PREP-TRAIN | wan_distillation | training.py, train_distill.sh, formal config, test_training.py, TRAINING.md | default dry-run, strict execute gates, upstream schema load; no training | validated preparation; 17 tests + actual CPU loader |
| PREP-NCCL | systems_eval | check_nccl.py/.sh, test_nccl.py, NCCL.md | numerical/timeout/identity reporting; dry-run and single-GPU rejection, no four-rank launch | validated preparation; real 4rank pending |
| PREP-DOCS | /root | AGENTS, roadmap/status/acceptance/protocol/index/usage | reflect actual prepared/executed/pending gates and dataset license | validated; 118 server tests, 11 plans, real data gate and rebuilt payload hashes passed |
| PREP-CLUSTER | /root | scripts/cluster/run_four_gpu_smoke.sh, CLUSTER and navigation/check tooling | default plan has no side effects, syntax/IDs/entry interfaces reviewed; user-submitted 1node/4GPU/1controller | prepared; real four-GPU execution pending |

## Local main privacy cleanup

| ID | Owner | Status | Scope | Evidence |
| --- | --- | --- | --- | --- |
| LOCAL-MAIN-CLEAN | Project maintainer | done | Portable activation/launcher, sanitized docs, ignored generated conversion manifest, clean root main, dependency lock index | `runs/privacy-cleanup/`; offline regression and clean-history audit |
