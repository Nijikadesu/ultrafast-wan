# Blog 与公开项目计划

读者是希望在有限 GPU 上蒸馏并部署视频生成模型的工程师。文章的价值来自可复现配方、同条件测量和踩坑记录。不得在尚未测量时把仓库名 `ultrafast-wan` 当成已经达到 ultra-fast 的证据。

## 暂定标题与叙述

未完成实验时使用：**四张 H100、一周：复现 Wan1.3B 少步蒸馏与推理加速**。

有可靠结果后，可改成“从 X 秒到 Y 秒：……”并在首屏写清 H100 型号、分辨率、帧数、步数、冷/热启动以及质量代价。没有可比结果时不用 SOTA、实时、无损、零成本或 N 倍加速作标题。

文章按以下顺序组织：

1. **读者能复现什么**：一张主结果表、一段真实生成视频、最短可执行命令；注明自己的训练 checkpoint 与公开 base。
2. **固定问题和预算**：单人一周、4×H100、448×832、77 frames、16 FPS；解释单请求延迟与四 worker 吞吐差别。
3. **先完成四步 DMD2**：用简洁图解释 teacher/student/critic 和 CFG 蒸馏，给 recipe 来源、自己的配置与成本。不要重写整篇论文推导。
4. **训练 RBA 的尝试**：冻结 judge、可修改空间、成功/失败候选与真实训练验证，公开成本。
5. **推理 RBA 与瓶颈迁移**：同 checkpoint 的同输入计时、attention/compile 等消融、profile 中最值得修的阶段。
6. **半天 pipeline 工作**：只写实际完成和测量的改动，避免将计划功能列为既有功能。
7. **失败和限制**：运动退化、数值不一致、编译不回本、agent 未获益等，配固定样例。
8. **复现与下一步**：源码锁、checkpoint、协议、报告和原始证据索引。未实现方向列为未来工作。

## 首屏材料

- 一组同 prompts/seed 的 teacher、自己的 student 和最终版本对照；标记种子相同不代表蒸馏前后像素应相同。
- 一张质量—延迟图与完整测量口径；kernel speedup、DiT speedup、端到端 speedup 分开。
- 一条 smoke 命令和一条完整实验命令，实际在目标环境复现后才标记为 tested。
- 清晰的模型来源和 checkpoint 许可；不把代码开源许可自动套到权重或数据上。

## 仓库公开规范

README 应包含项目状态、已验证能力、硬件/环境、quickstart、训练与推理入口、报告/blog、质量限制及来源。当前 README 的维护归主协调者；本文件只定义内容要求。

代码必须保留上游 copyright、license 和引用。自己的新增代码可选许可，但不能覆盖上游条件。权重按原模型与训练数据的约束单独处理。发布前执行凭据扫描和大文件检查；不要提交环境、缓存、GPU dumps、私有路径、token、真实数据或模型文件。

提供 requirements/锁文件、源码 revision、配置和小体积脱敏 manifest。大视频、权重和完整日志应放在经授权的合适存储，仓库仅保留可访问索引。不能为宣传伪造结果或删除反例。

## 传播与认可的可控目标

优先让别人能安装、能复现、能理解为什么快。将兼容性修复或独立可复用改动整理为上游贡献候选；创建 PR、发帖或发送消息需要对应授权。星标、阅读量和认可度不作为可保证验收指标。

实际发布顺序为：冻结结果 → 证据复核 → 课程报告与 README → blog → 模型/代码发布。当前里程碑停在本地 scaffold；push、上传与公开发布尚未执行。

## Dataset attribution and preparation boundary

Use [DATA](DATA.md) to explain the practical 5000-prompt balanced subset and separate data license. Preparation checks, embeddings and a teacher sanity video are setup evidence. Ultra-fast claims require the future student plus measured speed/quality comparisons; no new speedup is claimed from data preparation or launcher checks.
