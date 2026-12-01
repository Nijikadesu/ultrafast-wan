# Agent collaboration contract

Read the parent workspace AGENTS.md and `docs/STATUS.md` before changing this project. On the server every shell must use Bash and source `${WORKSPACE_ROOT}/activate.sh --keep-proxy`. Keep the real HOME and existing workspace settings unchanged.

From this project, `source scripts/activate_project.sh` performs that workspace initialization and adds exact project/dependency Git trust paths only to the current shell environment. Use it before Git operations on the AFS server; do not change the global safe.directory list. Day 1 wrappers perform the same initialization automatically.

## Current authorization

The user now authorizes formal prompt acquisition and deterministic train/dev/final-test splitting, single-H100 text-embedding preprocessing and validation, formal training config/launcher preparation, and four-rank NCCL check-script preparation. Finish these CPU/single-GPU preparations, update roadmap and acceptance evidence, and do not launch formal training. Four-GPU allocation, real four-rank checks and smoke remain pending; do not run four-GPU training or RBA in this milestone.

Reuse the completed workspace environment and native-conversion-v1 assets. No redownload/reconversion of teacher weights or environment rebuild is needed. Keep code/data/cache/logs within the workspace; the system Conda manager remains in place, named environments stay under the workspace environment root, and native pip cache retains its documented exception. Preserve real HOME, root activate.sh, credentials and shared CLI versions. Keep full datasets and embeddings ignored; record exact upstream data revision/license and hashes separately from the code license. Entry points stay dry-run by default with explicit --execute required. Push and publication remain separate tasks.

## Project scope

Reproduce four-step bidirectional Wan2.1 T2V 1.3B DMD2 from the original pretrained weights; optimize training and inference as separate RBA tasks; evaluate end-to-end latency, quality, memory, and throughput. Pipeline optimization is a bounded profiling-led activity in the inference chapter. No new distillation algorithm, causal architecture conversion, VSA joint training, FP8 training, or single-request multi-GPU parallelism is required for v0.1.

## Collaboration

- Own one task and one file set at a time; record the task and acceptance evidence in `docs/TASKS.md` and `docs/STATUS.md`.
- Preserve other agents' changes. Make narrow patches; do not run destructive resets or broad formatting.
- Do not modify the frozen RBA judge, evaluation prompt split, or baseline after candidate results are visible. Record protocol changes as a new version and rerun comparisons.
- The FastVideo baseline is its immutable upstream SHA plus the checksum-pinned compatibility patch declared in `configs/upstreams.lock.json`. Apply it with `tools/apply_source_patches.py --execute`; strict checks allow only the exact full diff, not unrelated tracked/untracked changes. Record both SHAs.
- Separate an upstream capability, a planned experiment, static validation, GPU execution, and a measured result. Never invent benchmark numbers or label an unrun test as passing.
- Each result must link configuration, source revisions, weights, seed, hardware, raw logs, and the exact command.
- Keep generated files, environments, credentials, weights, datasets, and caches out of Git. Use the configured Nijikadesu Git identity on the server.
- Read `docs/WORKFLOW.md`, `docs/ACCEPTANCE.md`, and `docs/EXPERIMENTS.md` before executing experiments.

## Checks

Run dependency-free repository checks after edits. Run GPU/environment checks only in their intended environment. A dry-run verifies command construction, not training correctness. Document commands actually run and remaining gates.
