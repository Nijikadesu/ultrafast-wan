# Day 1: close the training-to-inference loop

This is a prepared training-to-inference workflow; the GPU environment stage has
passed on one H100 at `H100 GPU node`. Native normalization, FA2/FA3 fixed-length
and masked-varlen forward/backward, reference numerics and the four CLI help
checks passed; see the [GPU environment record](validation/gpu-environment-2026-11-30.md).
A separate native-conversion-v1 Diffusers artifact has passed CPU conversion,
reload and UMT5 numerical checks; see [conversion validation](validation/wan-conversion-2026-11-30.md).
The local environment selects this artifact at `artifacts/models/Wan2.1-T2V-1.3B-Diffusers/`.
The former placeholder was deleted; reference configurations are retained under `artifacts/conversion-source/wan-reference-configs/`.
Eight real GPU embeddings, their actual reader audit, and one normal teacher video now pass. Four-GPU training/checkpoint, exported student generation, RBA and benchmarks remain pending. The environment gate is separate from the Day 1 model loop.

The Day 1 acceptance gate is: text preprocessing → 20 outer DMD2 iterations → complete DCP checkpoint → resume full training state to 40 total iterations → verified student export → a fresh process generating an MP4 with the four-step DMD sampler. This smoke run and eight hand-written prompts verify plumbing; they cannot demonstrate convergence, generation quality or a speedup.

## Frozen smoke protocol

| Setting | Value |
| --- | --- |
| Initialization | Original local `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`; student and critic trainable, teacher frozen |
| Upstream | FastVideo commit from `configs/upstreams.lock.json` |
| Algorithm | Bidirectional dense DMD2, simulated rollout, full parameter training |
| Training devices | 4 GPUs; HSDP shard dimension 4; SP=1, TP=1 |
| Training sample | 77 frames × 448 pixels high × 832 pixels wide; 20 latent frames |
| Train seed / local batch / accumulation | 1000 / 1 per data-parallel rank / 1 |
| Outer iterations | 20 by default; generator update every fifth iteration |
| Student schedule | `[1000, 750, 500, 250]`, four-step SDE generation |
| Teacher score CFG | 4.5 in the pinned DMD2 recipe; distinct from student inference CFG |
| Student inference | CFG-free (`guidance_scale=1.0`), flow shift 8, 16fps, seed 2026 |
| Attention / training compile | Dense attention, FA3 selected; no-pad/equal-length packed paths retain FA2; training compile off |
| Inference compile | Off for the initial correctness loop |

The primary protocol is 77 frames, matching the current four-GPU DMD2 training recipe. The public three-step FastWan checkpoint has a different training protocol. Do not copy its three-step time schedule. A 61-frame fallback requires changing training `num_frames` to 61 and `num_latent_t` to 16, with the same change to every compared inference workload; that is a separately versioned experiment.

`data/prompts/smoke_train.txt` contains eight project-authored prompts. `smoke_validation.json` contains two different project-authored captions, and the inference script uses the first validation scene. These files are only smoke fixtures, not a formal training/evaluation split. The formal split and evaluation seeds belong to `docs/EXPERIMENTS.md` and must be frozen before measured experiments.

## Preview commands

Run these from the project root in Bash:

```bash
bash scripts/day1/preprocess_text.sh
bash scripts/day1/smoke_distill.sh
bash scripts/day1/smoke_distill.sh --resume-from runs/day1-smoke/checkpoint-20 --steps 40
bash scripts/day1/export_student.sh
bash scripts/day1/infer_student.sh
```

Every command defaults to dry-run. It prints the exact delegated commands without importing PyTorch, creating a runtime config, querying a GPU, starting RBA, installing dependencies or downloading weights. `UF_EXECUTE=1` does not activate this controller: only the explicit `--execute` argument does.

Wrappers call `uf_init` from `scripts/lib/common.sh`, which sources the existing server workspace activation with `--keep-proxy` when present and then loads `configs/local.env` when present. They keep the real HOME unchanged. The wrapper uses system `python3` for the standard-library controller; dependency-bearing subprocesses use `UF_PYTHON` from the prepared project environment.

## Completed environment stage and repeat checks

Use the existing `/opt/conda` manager with the runtime prefix under
`$TOOLS_ROOT/conda-envs/ultrafast-wan`. The separate `ultrafast-wan-build`
prefix supplies CUDA 12.6.85/GCC 12. After the runtime exists, activate it with
`source scripts/activate_runtime.sh`; this does not create or validate it.

The glibc 2.31 native kernel and FA2/FA3 wheels have already been built and
installed; reuse the reviewed artifacts rather than repeating the source builds.
CPU preflight-r2 passed nine base imports, kernel 0.3.5 / FA2 2.8.1 / FA3 3.0.1
version metadata and the locked editable FastVideo origin. The latest uv check
passed on **189 compatible packages**, including the same-version HTTPX SOCKS
extra. `cv2`'s missing `libGL` was fixed by conda-forge `libgl` in the runtime
prefix through `/opt/conda`, without global-library or `LD_LIBRARY_PATH` changes.

```bash
bash scripts/day1/preflight.sh --cpu --attention fa3 --execute
```

This mode does no CUDA/device query or attention execution. The FA3 build has
the bounded BF16/head128 profile; some packed/no-pad paths retain FA2. CPU
package metadata does not prove either GPU path. Build reproduction and the
existing-proxy HTTPX/SOCKS dependency are documented in
[ENVIRONMENT.md](ENVIRONMENT.md).

To repeat the passed single-card environment gate:

```bash
bash scripts/day1/preflight.sh --attention fa3 --expected-gpus 1 --execute
```

The recorded pass establishes only the checked single-card environment and small
attention operations. It must not trigger `smoke_distill.sh`, change the default
four-GPU requirement, or count as the Day 1 training/checkpoint/video gate.

## Required assets before future execution

The controller checks the exact locked `UF_FASTVIDEO_DIR` commit/origin and its declared compatibility-patch state. Apply the checksum-pinned source patch with `python3 tools/apply_source_patches.py --repo FastVideo --execute` after checkout. Only the exact locked full Git diff is accepted; unrelated edits or untracked files fail. Candidate optimizations need a separate traced workflow. See [patch provenance](../patches/README.md).

The model must already exist locally at `UF_MODEL_PATH` with `model_index.json`, `transformer/`, `vae/`, `text_encoder/` and `tokenizer/`. All subprocesses receive `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`; a missing asset should fail instead of triggering a download. Upstream package imports, model completeness and GPU compatibility remain execution gates.

### Original pinned snapshot (alternative to the validated conversion)

The local `configs/local.env` currently selects the converted teacher. The commands below
are the original HF snapshot route; add `--target artifacts/models/Wan2.1-T2V-1.3B-Diffusers-Upstream`
when using that route so it cannot target the converted directory. The original smoke
protocol below predates this asset variant; record `native-conversion-v1` explicitly
when using the converted BF16 UMT5 assets.

### Prepare the pinned teacher in a separate CPU step

The audited manifest is
[`configs/wan_teacher_assets.json`](../configs/wan_teacher_assets.json), revision
`0fad780a534b6463e45facd96134c9f345acfa5b`. Preview the complete or configuration-only
selection before any download:

```bash
bash scripts/day1/prepare_model.sh --target artifacts/models/Wan2.1-T2V-1.3B-Diffusers-Upstream
bash scripts/day1/prepare_model.sh --target artifacts/models/Wan2.1-T2V-1.3B-Diffusers-Upstream --configs-only
```

For the CPU configuration/tokenizer step, use the existing workspace proxy in
the same shell; HTTPX's same-version SOCKS extra is already installed:

```bash
source scripts/activate_runtime.sh
activate_proxy
bash scripts/day1/prepare_model.sh --target artifacts/models/Wan2.1-T2V-1.3B-Diffusers-Upstream --configs-only --execute
```

The recorded run verified 11 files / **21,553,575 bytes** and wrote a
`partial_downloaded_verified` receipt with `partial=true` and
`full_asset_hashes_verified=false`. Configuration files and component directories
can therefore exist without the weights. The complete 19-file set is
**28,928,887,859 bytes** and has not been fully downloaded; no model was loaded.

Full acquisition is a later, separately authorized asset step:

```bash
# Future full-weight preparation only:
bash scripts/day1/prepare_model.sh --target artifacts/models/Wan2.1-T2V-1.3B-Diffusers-Upstream --execute
```

Teacher readiness must check all 19 actual manifest files and their byte sizes.
For managed assets, it must also check the complete `verified_files` record and
a receipt with `downloaded_verified`, `partial=false`,
`full_asset_hashes_verified=true`, and repo/revision/manifest SHA256 matching the
pinned manifest. Bad JSON, unfinished/failed receipts, identity mismatches or
missing/incorrectly sized files must stop before a GPU subprocess. These are
small metadata and file-size checks, without rehashing 29 GB at launch. A missing
receipt does not exempt a teacher from its actual-file checks; a copied teacher
receipt in an exported student is not proof of student training.

CPU token IDs/masks from the tokenizer are not UMT5 embeddings. Computing those
embeddings requires the UMT5 weights and encoder execution. The official
`preprocess_text.sh` encoding/Parquet stage remains unrun, as do the later DMD2
training and export/inference steps.

| Environment variable | Default location |
| --- | --- |
| `UF_FASTVIDEO_DIR` | `third_party/FastVideo` |
| `UF_MODEL_PATH` | `artifacts/models/Wan2.1-T2V-1.3B-Diffusers` |
| `UF_TEXT_DATA` | `artifacts/data/text_smoke` |
| `UF_RUN_DIR` | `runs/day1-smoke` |
| `UF_EXPORT_DIR` | `artifacts/models/day1-student` |

Paths are resolved against the project root. Environment-local paths are machine settings in ignored `configs/local.env`, not committed server assumptions.

All writable destinations must resolve inside the project, including existing symlinks. `UF_FASTVIDEO_DIR` must resolve to the project's exact `third_party/FastVideo` slot. `WANDB_DIR` is forced to the run's `wandb/` directory so tracking cannot dirty the upstream checkout. `UF_ATTENTION_BACKEND=fa3` is the default and maps to `FLASH_ATTN`, with FA4 disabled; execution asserts that FastVideo resolved its selected FA3 path rather than silently replacing that path with FA2. No-pad/equal-length packed routes still use FA2, so this assertion is not proof of all-FA3 execution. `UF_ATTENTION_BACKEND=sdpa` is an explicit fallback mapped to `TORCH_SDPA`; record it as a different environment protocol.

## Later four-GPU execution sequence

After the four-GPU milestone is authorized, local model assets are ready and the
default four-H100 preflight passes:

```bash
bash scripts/day1/preprocess_text.sh --execute
bash scripts/day1/smoke_distill.sh --execute
bash scripts/day1/smoke_distill.sh --resume-from runs/day1-smoke/checkpoint-20 --steps 40 --execute
bash scripts/day1/export_student.sh --checkpoint runs/day1-smoke/checkpoint-40 --execute
bash scripts/day1/infer_student.sh --execute
```

1. **Preprocessing** delegates to the official `fastvideo/pipelines/preprocess/v1_preprocess.py` with `--preprocess_task text_only`, launched through `UF_PYTHON -m torch.distributed.run` with one process. This is the same entry point used by the upstream text-only shell helper. One GPU is enough for the eight-prompt smoke fixture; all four GPUs are reserved for the training step. There is no video encoding or ODE trajectory generation. Existing preprocessing output is refused instead of appended to or deleted.
2. **Training** reads upstream `dmd2_t2v_fa3.yaml` and recursively overlays `configs/train/day1_smoke.json`. A helper running inside `UF_PYTHON` uses upstream PyYAML to parse the recipe and writes the merged configuration as JSON, valid YAML 1.2, under `UF_RUN_DIR/runtime/train.json`. It injects the local model paths, `preprocessed_data_type:text_only`, the actual Parquet output and the valid project-authored validation JSON. The standard-library controller itself has no YAML dependency. The teacher, critic and student all start from the original local weights; this does not warm-start from FastWan.
3. **Export** delegates to `python -m fastvideo.train.entrypoint.dcp_to_diffusers --checkpoint … --output-dir … --role student --verify`. The upstream converter resolves the latest checkpoint in `UF_RUN_DIR` by default; `--checkpoint <specific-directory>` selects an explicit checkpoint. `--verify` strictly reloads the exported transformer. Existing export destinations are refused. This selects the student role; it does not claim to select EMA weights.
4. **Inference** starts a separate process using `python -m fastvideo.entrypoints.cli.main generate --config …`. The typed config explicitly sets `generator.pipeline.components.override_pipeline_cls_name` to `WanDMDPipeline`, the four DMD times and flow shift 8. The override avoids mutating the exported `model_index.json`, which inherits the original model manifest. Using ordinary Wan inference with `num_inference_steps=4` would not establish this sampler contract. The output gate checks that an MP4 was written; visual inspection of its content and motion is still required.

The second smoke invocation uses `--resume-from` to load a complete four-rank training checkpoint, including optimizer, dataloader, callback and RNG state. `--steps 40` means a total target of 40, so a checkpoint at 20 runs 20 more iterations. It refuses incomplete sources and targets that do not exceed the source step, and verifies complete `checkpoint-40` files on success. It preserves the first merged config and writes `runtime/train-resume20-to40.json` with a separate command receipt. The pinned entry point supports dotted YAML overrides, so the actual delegated argument is `--training.checkpoint.resume_from_checkpoint`; the older `--resume-from-checkpoint` spelling is not declared by this revision and is not used. Existing smoke checkpoints remain protected unless a resume source is explicitly supplied.

The smoke training controller accepts `--steps` only in 1–100 to avoid accidentally turning this entry point into a full training job. For example, `bash scripts/day1/smoke_distill.sh --steps 40` previews a longer smoke run. Full experiments require their own configuration and acceptance record. The outer-iteration count is distinct from the generator-update count.

The pinned trainer iterates from `start_step + 1` through `max_steps`, inclusive: a fresh 20-iteration smoke runs steps 1–20 and updates the generator at 5, 10, 15 and 20. At step 20 it calls the checkpoint manager before validation; it also calls `save_final(last_step)` when training ends. The entry point maps `training_state_checkpointing_steps:20` to the manager's `save_steps:20`. Successful execution should therefore produce `checkpoint-20`, not stop at 19. The controller checks for its `metadata.json`, `dcp/.metadata`, `.complete` and all four rank RNG snapshots before reporting that training produced a complete checkpoint. The callback constructor explicitly accepts `run_at_start`, `num_frames` and `use_validation_media_conditioning` in this pinned revision.

Executed subprocesses stream logs to the terminal and `UF_RUN_DIR/logs/`. Their JSON receipts record the exact argv, working directory, locked upstream revision, relevant non-secret environment settings and input config hashes. A successful process exit, a successful strict export reload, an existing MP4 and visually acceptable output are separate evidence items.

## Stop conditions and remaining gates

- Stop on a missing local asset, undeclared source changes or wrong upstream revision, failed import, nonfinite training state, failed checkpoint export/reload or missing output video. Preserve the raw logs before changing anything.
- Do not add VSA joint training, causal conversion, FP8 training or single-request multi-GPU inference to resolve a Day 1 issue. First verify the locked dense recipe and the model/sampler contract.
- Validate both a critic-only iteration and a generator-update iteration. Small FA2/FA3 attention forward/backward and reference numerics have passed. Full DMD2 model backward/optimizer updates, DCP resharding, checkpoint export inference and video quality remain untested.
- Do not treat decreasing DMD/critic loss on these fixtures as proof of model quality. Formal quality evaluation and latency measurement start after this loop succeeds.

## Upstream interfaces inspected

All links below use the locked FastVideo revision, not a floating branch:

- [Four-GPU FA3 DMD2 training recipe](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/examples/train/configs/distribution_matching/wan/dmd2_t2v_fa3.yaml)
- [Official text-only helper and exact preprocessing flags](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/scripts/preprocess/preprocess_train_text_only_dmd.sh)
- [DCP export and strict reload](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/train/entrypoint/dcp_to_diffusers.py)
- [Inclusive trainer loop and final save](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/train/trainer.py), [checkpoint publication](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/train/utils/checkpoint.py), [checkpoint option mapping](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/train/entrypoint/train.py) and [validation callback arguments](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/train/callbacks/validation.py)
- [Typed inference schema](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/api/schema.py), [schema-to-runtime mapping](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/api/compat.py) and [CLI module entry point](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/entrypoints/cli/main.py)

Static validation can establish command construction and non-mutation in dry-run. It cannot establish that the prepared environment is installed, that four H100s fit the workload, or that the trained model converges.

## Historical scaffold validation actually run

On 2026-11-30, the local scaffold passed:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p test_day1.py -v
```

The seven standard-library tests checked all four non-mutating dry-run subcommands, four-GPU/sampler configuration construction, external output rejection, symlink escape rejection, the fixed upstream checkout slot, resume command construction and rejection of an incomplete resume before any dependency process runs. Each of the four shell wrappers also passed `bash -n` and a default dry-run with `UF_EXECUTE=1`, which did not activate execution. Python AST and JSON parsing checks passed. Those scaffold checks performed no package installation, model download, GPU probe, training step, export reload or generation. Current installation/debug evidence belongs in STATUS and its linked run records.

## Current transition (2026-12-01)

The historical sections above describe the original preparation plan. Real 8-prompt preprocessing and a normal 50-step teacher video have since passed. Formal prompt splits, isolated single-GPU embeddings and dedicated launch tools are tracked in [DATA](DATA.md), [TRAINING](TRAINING.md) and [STATUS](STATUS.md). Do not redownload/reconvert teacher assets or overwrite existing smoke outputs. Four-rank communication and 20→40 training/resume/export/student-video remain pending actual four-GPU allocation. No formal training is authorized in the current preparation milestone.
