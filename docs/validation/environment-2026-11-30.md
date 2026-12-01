# Environment CPU preparation — 2026-11-30

## Result and scope

The CPU installation/readiness gate passed on `CPU control node`, using the same
shared runtime prepared for the queued H100. Full FastVideo dependencies and
three source-built wheels are installed; **189 Python distributions** pass uv's
consistency check. This is an installation and CPU validation record, not a model
speed/quality result or a GPU readiness claim.

No full teacher weights, training dataset, training job, RBA agent run, benchmark,
push or publication was performed. Only the pinned teacher config/tokenizer
subset was downloaded. Actual text embeddings still require the later model and
GPU workflow.

## Environment and sources

| Component | Observed value |
| --- | --- |
| Existing Conda manager | `/opt/conda/bin/conda`; base unchanged |
| Runtime / build | Central workspace `tools/conda-envs/ultrafast-wan` / `ultrafast-wan-build` |
| Runtime Python / Torch / CUDA build | 3.12.16 / 2.12.0+cu126 / 12.6 |
| Build toolkit / compiler / CMake | CUDA 12.6.85 / GCC 12.4 / 4.5.1 |
| Target host ABI | Linux x86_64, glibc 2.31 |
| FastVideo | `a04639fa976d9f27ea0ff0c3febb9e7643ecbc37`, editable source at `third_party/FastVideo` |
| FlashAttention | `6de69f35f73de320fb4340a408755a6a14fb1f06` |
| RBA | `223a085a297ca3ca058ad1cca56f034afe3bbac7`; source/static preparation only |

The sanitized [observed environment](../../configs/environment.observed.json)
contains all installed Python versions and the two project Conda environments.
It is not a portable binary lock; use the documented source, CUDA index and wheel
build manifests. Private full snapshots/freezes remain in ignored run output.

## Native artifacts

| Artifact under `artifacts/wheels/` | SHA256 |
| --- | --- |
| `kernel-sm90-r3/fastvideo_kernel-0.3.5-cp312-cp312-linux_x86_64.whl` | `25d867fd50c50b8fdd44910577064d5538ccd1cd282bf90f38171a9536fecdf3` |
| `fa2-sm90-r3/flash_attn-2.8.1-cp312-cp312-linux_x86_64.whl` | `38f8d2e38cf07b0eed0c69d7f45abd88d8f21aa2c47f3919a2c3c2d16a302604` |
| `fa3-sm90-bf16-hdim128/flash_attn_3-3.0.1-cp310-abi3-linux_x86_64.whl` | `b365ad4debbf9ec8e05422b9f99f94bd942e809f86259d367d62e8142742ad69` |

The native kernel targets sm90a with optional VSA/Ulysses A2A/QAT builds disabled.
FA3 targets H100/BF16/head128 and preserves backward, varlen and split support.
This profile does not cover every dtype/head size. FA2 remains required for
upstream no-pad/equal-length packed paths. The locked UMT5 encoder uses its own
einsum/softmax; Wan VAE uses Torch SDPA. Neither stage is covered by a claim of
all-FA3 execution. Actual CUDA loading and numerical correctness remain pending.

## Commands and raw evidence

All paths below are relative to the project; run logs are ignored by Git.
Every remote shell used Bash and sourced the existing root `activate.sh` first.
Runtime commands also used `source scripts/activate_runtime.sh`.

| Action actually run | Evidence under `runs/environment-20261130/` | Result |
| --- | --- | --- |
| Complete dependency install with three reviewed wheels | `install-remaining-local.log`, `install-remaining-local.exit` | exit 0 |
| `bash scripts/day1/preflight.sh --cpu --execute` | `cpu-preflight-r2.json` | passed=true, gpu_checked=false |
| `uv pip check --python "$UF_PYTHON"` | `uv-pip-check-snapshot.log` | 189 compatible, exit 0 |
| Freeze and metadata snapshot | `ignored-runtime-freeze.txt`, `installed-packages.json`, `snapshot-summary.json` | captured |
| `check_workspace` and CLI resolution | `workspace-check-snapshot.log`, `runtime-cli-paths-snapshot.log` | exit 0; fixed launchers preserved |
| `bash scripts/day1/prepare_model.sh --configs-only --execute` after existing `activate_proxy` | `model-configs-preparation-r2.log`; model-local `.ultrafast-wan-assets.json` | 11 files verified; partial only |
| `python3 tools/verify.py --plans` on local and server | `repository-cpu-final.log` (server) | static checks, 66 tests and six default plans pass |
| Actual partial-teacher rejection | `partial-teacher-gate.json` | expected missing-weight error before any GPU call |
| Offline AutoTokenizer smoke | `cpu-tokenizer-smoke.py`, `.json`, `.log` | 8 smoke prompts + English/Chinese/empty/truncation (12 cases) pass; no model weights/embeddings |

CPU preflight imports torch, numpy, transformers, diffusers, datasets, pyarrow,
av, cv2 and yaml; it also checks exact native/FA2/FA3 metadata and the locked
editable origin. It does not import/run CUDA extensions or query a GPU.

Teacher identity is `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` at
`0fad780a534b6463e45facd96134c9f345acfa5b`. The asset manifest SHA256 is
`f2fe96148ad0c3e95b3820d2882f4bc94316ceb9d30fa25fb51ae759ee94886b`.
The selected subset is **11 files / 21,553,575 bytes**, checked against official
Git blob SHA1 or LFS SHA256. The complete runtime needs **19 files /
28,928,887,859 bytes**. The receipt remains `partial_downloaded_verified` and
`full_asset_hashes_verified=false`; no model is declared usable from this subset.
Day 1 checks all pinned files and sizes before GPU dispatch, then validates any
completion receipt's full verified-file proof. It does not rehash 29 GB each run.

## Issues resolved within project scope

- Host glibc 2.31 cannot load the published native-kernel wheel requiring 2.34.
  Built the locked source with the separate workspace CUDA/GCC environment;
  did not retag the wheel or replace host glibc.
- Conda toolkit headers are in `targets/x86_64-linux/include`; both legacy and
  current CMake finders receive scoped include settings. No system symlink or
  global `LD_LIBRARY_PATH` change was made.
- OpenCV import initially failed for missing `libGL.so.1`. Installed conda-forge
  `libgl` into the runtime prefix with the existing manager. The solve also
  updated that prefix's CA certificates/OpenSSL; base was unchanged. Plain
  `import cv2` then passed without library-path workarounds.
- The existing SOCKS proxy required HTTPX's `socksio` extra. Added the extra at
  the already installed HTTPX version, then reused `activate_proxy`; no endpoint,
  login, HOME or shared proxy configuration was changed.
- Slow package downloads were staged in workspace download directories. Mirror
  transport was accepted only after full-byte comparison with official PyPI
  hashes; Torch/NVIDIA wheels used official sources. Native pip/uv were not
  patched or replaced. On AFS, bounded concurrency and `--no-compile` for staged
  pip installs reduced small-file overhead. Failed attempts/logs were retained.

## Pending H100 gates

Earlier H100 BF16 matmul and Torch SDPA forward/backward checks passed with
finite outputs/gradients, before the full attention install. They are historical
basic Torch evidence, not validation of the installed native/attention stack.

When a single H100 is available, run the documented FA3 and FA2 single-card
preflights, including the actual native norm vs Torch reference and FA3 masked
varlen forward/backward. Preserve raw JSON/logs. Do not launch the four-GPU smoke
or change its protocol from the CPU preparation milestone. Full teacher weights,
text embeddings, model loading and training/export/video checks are later gates.
RBA source static checks cover 88 Python and 34 shell scripts; its bundled DMD2
example uses a different SD1.5 environment, so it was not installed over Wan.
