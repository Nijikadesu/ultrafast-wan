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

| ID | Owner | Status | Scope | Evidence |
| --- | --- | --- | --- | --- |
| DMD-POSTMORTEM | Project maintainer | done | Diagnose post-training tracker failure; inspect checkpoint metadata/shard bounds and final video decodes | docs/validation/dmd-run-postmortem-2026-12-01.md; private audit under runs/dmd-postmortem |

## Student export and same-GPU inference comparison (2026-12-06)

| ID | Owner | Status | Scope | Evidence |
| --- | --- | --- | --- | --- |
| STUDENT-4000-VERIFY | Project maintainer | done | Preserve interrupted export; complete student extraction, independent full CPU reload/DCP equality, then H100 student/teacher inference comparison | docs/validation/student-export-comparison-2026-12-06.md; runs/student-export-4000/; runs/student-teacher-comparison-20261206-r2/ |

## Training RBA investigation (2026-12-06)

| ID | Owner | Status | Scope | Evidence |
| --- | --- | --- | --- | --- |
| TRAIN-RBA-WAN | Project maintainer | single-GPU development complete; formal gates pending | RBA usage, real Trainer profile, EMA component checks and 3×15-iteration B–C–B screen complete; observed 9.80% lower event-excluded time; whole-training repeatability and four-rank acceptance pending | rba/training/; docs/validation/training-rba-2026-12-06.md; runs/rba-training-20261206/ |
| TRAIN-RBA-LOOP | Project maintainer | in_progress | Owner-authorized iterative single-H100 infra optimization; preserve v1 evidence; test async EMA and profile-led candidates, reject semantic changes | src/ultrafast_wan/{async_ema,deferred_grad_clip,partial_checkpoint_wan,attention_checkpoint_wan,fsdp_residency,compiled_residual,copy_stream_ema}.py; rba/training/loop_*; tests/test_rba_development.py; docs/validation/training-rba-loop-2026-12-06.md; runs/rba-loop-20261206/ |
| TRAIN-RBA-RESUME-1210 | Project maintainer | completed (single-GPU scope) | Exact five-step diagnostics; 125-iteration B–C–B accepted 1.3579×; both phase traces archived with roundtrip hashes; full-training/four-rank pending | runs/rba-loop-20261210/; docs/STATUS.md; docs/validation/training-rba-loop-2026-12-10.md |

| TRAIN-RBA-SNAPSHOT-1211 | Project maintainer | completed; not adopted | Full-shape and ten-step original-state checks passed; screen difference 0.0946% below 2%; paired traces archived; incumbent unchanged | src/ultrafast_wan/snapshot_reuse_ema.py; docs/validation/training-rba-loop-2026-12-11.md; runs/rba-loop-20261211/ |

## Training acceleration design summary (2026-12-11)

| ID | Owner | Status | Scope | Evidence |
| --- | --- | --- | --- | --- |
| TRAIN-ACCEL-SUMMARY | Project maintainer | completed | Human-readable effective-design summary, core insights, measured gains and representative agent trajectory; documentation only | docs/TRAINING_ACCELERATION.md; docs/INDEX.md; docs/STATUS.md; repository static/link and diff checks |

## Inference bottleneck optimization (2026-12-11)

| ID | Owner | Status | Scope | Evidence |
| --- | --- | --- | --- | --- |
| INFER-PROFILE-1211 | Project maintainer | completed | Profile-led VAE affine fusion: independent B–C–B 1.0283×, 33 exact requests; baseline/candidate traces archived; explicit opt-in only | rba/inference/; src/ultrafast_wan/inference_vae_affine.py; [evidence](validation/inference-optimization-2026-12-11.md) |
| INFER-RESIDUAL-1211 | Project maintainer | completed | DiT residual/layout fusion: incremental 1.0400×, cumulative inference 1.0658×; 44 exact requests, zero residual fallback | src/ultrafast_wan/inference_residual.py; rba/inference/bench_wan.py; [evidence](validation/inference-residual-2026-12-11.md) |

## 推理 1.2× 目标（2026-12-11）

- INF-NUMERIC-VAE：done，当前 agent 完成 `inference_vae_rms.py`、独立质量驱动及本轮证据。用户接受微小数值误差并要求画质对照；固定四步工作量，先组件筛选，再独立完整请求计时。协议：`runs/inference-target120-20261211/protocol.json` 及独立 v2/v3。最终 1.1934×，目标 1.2× 未严格达到；完整 trace 确认每请求 580 次融合、零回退，四组画质对照落盘。126 项离线测试通过，13 个受控进程结束，占卡 0.642862 GPU·小时；见 [报告](validation/inference-numeric-fusion-2026-12-11.md)。所有版本保留，原 exact baseline/judge 保持冻结。

## 课程步数消融入口（2026-12-11）

- STEP-ABLATION-2GPU：done，当前 agent 完成 `step_ablation.py`、串行 Bash 入口、离线测试及使用文档。1/2/10 步独立原始初始化，两卡 batch1×累积2，每组4000轮，保存完整状态。131 项离线测试、三组真实 recipe CPU 合并与冻结数据检查通过；开发未启动训练，实际两卡与恢复待验收。见 [启动说明](STEP_ABLATION.md)。

- [x] STEP-ABLATION-ALIGN：对照实际旧启动器、历史四步 runtime 与旧入口 prepare-only，三组均仅 8 个预期字段差异；补齐运行环境。证据：`runs/step-ablation-script-validation/launcher-alignment.json`。仅 CPU 校验，未启动训练。

- [x] STEP-ABLATION-4GPU：准备四卡 2→10 步串行入口及 rank-aware checkpoint 校验；显式关闭隐式 W&B tracker，保留原上游锁。验收记录：`runs/step-ablation-4gpu-validation/`；未运行四卡训练。

- [x] STEP-ABLATION-RECOVERY-V2：复盘 2 步完成后 W&B 收尾失败；修正配置归一化遗漏，显式 trackers=[none]；添加实际解析/构建/finish 回归测试及只训练剩余 10 步的新四卡入口。旧 checkpoint 保留，证据 `runs/step-ablation-recovery-20261213/`；未执行训练。

- [x] STEP-ABLATION-CKPT-CLEANUP-1214：按用户明确授权删除 8 个冗余/损坏 checkpoint，共 263,481,089,132 bytes；保留 1/2/4 步的 checkpoint-4000 与 10 步的 checkpoint-400。四份保留 checkpoint 的 DCP 分片索引范围核验通过，删除前后文件清单/大小/修改时间一致。持有各 run 的启动锁执行清理，元数据归档不含模型权重；清单与日志见 `runs/checkpoint-cleanup-20261214T040909Z/`。10 步 `--resume` 将选择 checkpoint-400；未启动训练。

- [x] HELDOUT-124：冻结 32 prompts × seeds 2026/2027，导出并评测 1/2/4 步非 EMA student；统一单 H100 时间、CLIP 与基础视频指标。协议及证据：`runs/heldout-eval-v1/`。

## HELDOUT-12410（完成，证据：runs/heldout-eval-v2/completion.json）

核验并导出 10 步 checkpoint-4000；同卡重测 1/2/4/10 步 baseline 与 inference-agent 融合版本，质量仅评分优化视频。保留 v1 证据，新增 v2 协议，不修改测试集或模型。

### HELDOUT-FIDELITY（已排队）

新增独立 fidelity-v1 协议，使用各模型未加速 MP4 为参考，对优化后同 prompt/seed 视频计算 16 帧 RGB PSNR 与 Gaussian SSIM。仅衡量加速保真度，主报告完成后 CPU 串行执行，不干扰推理计时；协议与队列日志在 runs/heldout-eval-v2/。FID/FVD 尚未启动，缺少真实视频参考集。

### HELDOUT-TEACHER（已排队，2026-12-15）

用户授权使用 50 步 teacher 作为参考。固定 teacher-reference-v1 协议与评分模型 revision/hash；新增 teacher 64 视频生成、FID pool2048 / I3D FVD-16 与 CPU 预检脚本。旧评分/报告等待器已停止，统一队列等待 student 完成后顺序执行 teacher、分布评分、MUSIQ/CLIP、报告、PSNR/SSIM。teacher 尚未执行，不声明指标通过。证据在 runs/heldout-eval-v2/teacher-queue.log 与 teacher-protocol.json。

## EVAL-FIGURES（完成，2026-12-17）

使用已生成 teacher 与优化 student 视频制作 64 组横向模型/纵向时间对照；每类首条 seed2026 作为正文 8 图。补充固定中央 crop 的 agent 对照、效率与质量图、PPTX。CPU 抽帧，保持冻结评分与视频不变，产物在 ignored artifacts/presentation/heldout-v2。

配图验收：64 张时序对照、8 张正文图、160 张原尺寸抽帧、2 张固定局部对照、3 组 PNG/SVG/PDF 图表、13 页 PPTX 与正文图片 ZIP 已生成；PNG 解码、所有 manifest 哈希、PPT 页数与形状边界检查通过。证据：runs/heldout-eval-v2/figures-validation.json。报告已嵌入推荐图；未改模型、测试集或评分结果。

## EVAL-FIGURES-MINIMAL（完成）

按用户要求重新排版全部 64 个已测 prompt/seed，只保留 teacher/student 步数列标、第 0/25/51/76 帧行标与底部完整 prompt。从已校验图集逐像素复用帧图，不改变视频或评分；导出全量 PNG、ZIP 和 64 页图片型 PPT。

极简版验收：全部 64 张 PNG 与 64 页 PPT 已生成，全量图片 ZIP/离线索引齐备；1280 个帧图块保存后逐像素一致，完整 prompt 未截断，来源与产物哈希落盘。证据：runs/heldout-eval-v2/minimal-figures-validation.json。依赖免费静态检查与 git diff --check 通过；报告已切换极简图。

## EVAL-RAW-FRAMES（完成，2026-12-17）

按用户要求导出全部已测 case 的独立原尺寸 PNG，不拼图、不加标注；覆盖 teacher 50 步及优化 student 1/2/4/10 步。工具：`tools/export_evaluation_frames.py`；产物与校验记录保持 ignored。

验收：1280 张 832×448 独立 PNG，32 prompts × 2 seeds × 5 models × 4 frames；源视频 SHA256、PNG 与解码 RGB 逐像素一致、ZIP CRC 校验通过。下载包：`artifacts/presentation/raw-evaluation-frames.zip`；证据：`runs/heldout-eval-v2/raw-frames-validation.json`。CPU 导出，未修改视频、模型或评分。

## SOURCE-PUBLISH（2026-12-23）

整理训练/推理优化、步数消融、评测与抽帧工具、配置、测试和配套文档，按用户授权提交并推送 main。扫描未发现真实工作区绝对路径、服务器名或常见密钥模式；产物、数据、权重与第三方源码未纳入索引。`python3 tools/verify.py`：134 tests，1 skipped，其余通过；静态检查与 diff whitespace 检查通过。未重新运行 GPU 实验。
