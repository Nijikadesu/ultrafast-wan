# 当前服务器部署

共享项目路径：`${PROJECT_ROOT}`。`CPU control node` 为已有控制节点；当前用户已授权在 `H100 GPU node` 的单张 H100 上安装环境与初步调试。服务器父目录 AGENTS.md/WORKSPACE.md 仍具有约束力。CPU 准备和当前 H100 GPU node 的单 H100 验收均已通过。完整依赖、native 归一化前向、FA2/FA3 前反向与 masked 数值、四入口 help 均留证；四卡可用性、容量与互联仍待验证。

控制节点先前记录的 system Python 为 3.8.10、Git 为 2.25.1，未发现 make；不要把这些旧记录直接当作 GPU 节点的软件快照。项目提供标准库验证入口：

```bash
cd ${PROJECT_ROOT}
source scripts/activate_project.sh
python3 tools/verify.py --plans
git status --short
```

共享文件系统的目录显示 owner UID 11366，SSH 进程为 root。旧 Git 的 safe.directory backport 不接受现代 GIT_CONFIG_COUNT/GIT_CONFIG_GLOBAL 方式。当前部署在忽略的 `configs/local-git/git/config` 中保留一个项目局部叠层，包含原工作区 gitconfig 并只增加项目、锁定源码及所需 submodule 的精确信任路径。`scripts/git-bin/git` 仅在 Git 子进程中使用该 XDG 配置，不改 HOME、不改共享 gitconfig、不改变其他工具的 XDG 设置；作者与凭证仍来自原工作区。

新控制节点如遇同类问题，可在核对原工作区配置后显式准备局部叠层：

```bash
# 默认只展示计划；在项目配置准备获授权后再加 --execute。
python3 tools/prepare_git.py --include "$WORKSPACE_ROOT/.workspace-env/gitconfig"
source scripts/activate_project.sh
```

初始化阶段出现的 macOS tar 元数据已清理，后续传输使用无扩展属性的归档，并由接收端忽略归档中的 owner 信息。不要将 macOS AppleDouble 文件或本机 Git 叠层提交。

## 当前环境配置流程

- 使用现有系统 `/opt/conda/bin/conda` 管理环境，不移动或复制 manager，不把项目依赖装进 base。
- Runtime prefix 为 `$TOOLS_ROOT/conda-envs/ultrafast-wan`；独立 `ultrafast-wan-build` prefix 放 CUDA 12.6.85/GCC 12 等编译工具。
- Runtime 创建后使用 `source scripts/activate_runtime.sh`；它会加载 manager hook 和 workspace 激活，但不创建环境、配置 CUDA compiler 或证明包已可用。源码编译用 `scripts/with_cuda_toolchain.sh`，仅为子命令配置 compiler，默认 `MAX_JOBS=4`/`NVCC_THREADS=1`，不设置 `LD_LIBRARY_PATH`。
- glibc 2.31 需先从锁定源码构建 native `fastvideo-kernel` wheel：`bash scripts/day1/build_kernel.sh` 默认仅计划，实际构建显式加 `--execute`。完整依赖安装用 `install_env.sh --kernel-wheel` 保留该产物。
- 不重命名/重标记不兼容 wheel；metadata 校验、native `.so` 存在、ABI/import 检查和 GPU 正确性是分开的门禁。FA3 plan 包含 pinned FA2 2.8.1；Torch 2.12 配套 FA2 须源码编译并设置 `FLASH_ATTN_CUDA_ARCHS=90`/`FLASH_ATTENTION_FORCE_BUILD=TRUE`。FastVideo no-pad/等长 packed 路径仍使用 FA2，不是全部路径都切到 FA3。
- 当前单卡 preflight 使用 `--expected-gpus 1`；保留默认四卡 gate，不能启动四卡 smoke 或宣称完成四卡训练。

流程与命令见 [ENVIRONMENT.md](ENVIRONMENT.md)，后续四卡闭环见 [DAY1.md](DAY1.md)。CPU 安装门禁已通过，详见 [环境验收记录](validation/environment-2026-11-30.md)。teacher 只准备了固定 revision 的配置/tokenizer，完整权重尚未获取，四卡训练、RBA 和 benchmark 均未运行。源码和环境共享于两节点，复用共享 prefix 和 wheels，不重复安装或编译。单卡门禁已有新 shell 实测，完整模型与四卡仍须单独验收；详见 [GPU 记录](validation/gpu-environment-2026-11-30.md)。
