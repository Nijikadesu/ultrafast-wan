# Environment preparation and native-kernel build

Single-H100 environment validation has passed on `H100 GPU node`, reusing the
shared runtime from CPU preparation. Fresh-shell FA3 and FA2 preflights returned
`passed=true`, exit0; native normalization forward and three attention
output/gradient reference cases passed. The four offline CLI entry checks passed.
The same 189-package set remains compatible. See the [GPU record](validation/gpu-environment-2026-11-30.md)
for hardware, source patch, tolerances and exact executed scope.

The complete native-conversion-v1 teacher is now available. Eight real GPU text
embeddings, their reader audit and one normal teacher video have passed; see
[model validation](validation/teacher-video-2026-12-01.md). Four-GPU training,
exported student generation, RBA and formal benchmarks remain pending. Historical
CPU evidence remains separate from the new model results.

Day 1 action wrappers default to dry-run. They use Bash and the existing workspace
activation through `scripts/lib/common.sh`; only explicit `--execute` enables a
particular action. A command being listed here does not authorize four-GPU jobs.

## Manager, runtime and build prefixes

The workspace is `${WORKSPACE_ROOT}`; its central tools directory is
`${WORKSPACE_ROOT}/.workspace-env/tools`.

| Setting | Purpose / default |
| --- | --- |
| `/opt/conda/bin/conda` | Existing system Conda manager; do not install project packages into base |
| `UF_CONDA_EXE` | Manager used by `activate_runtime.sh`; defaults to `/opt/conda/bin/conda` |
| `UF_ENV_NAME` | `ultrafast-wan` |
| `UF_ENV_PREFIX` | `$TOOLS_ROOT/conda-envs/ultrafast-wan` — Python 3.12 runtime |
| `UF_PYTHON` | `$UF_ENV_PREFIX/bin/python` |
| `UF_BUILD_PREFIX` | `$TOOLS_ROOT/conda-envs/ultrafast-wan-build` — separate build toolchain |
| Build toolchain | CUDA 12.6.85, GCC/G++ 12, CMake and Ninja |
| `UF_FASTVIDEO_DIR` | `$PROJECT_ROOT/third_party/FastVideo` — locked editable source |

Using the system manager is compatible with placing every new environment under
the workspace tools directory. Do not move/copy `/opt/conda`, run `conda init`,
modify Conda base, or create project environments in HOME. The installer rejects
base/root names, prefixes outside the central named-environment directory,
symlinked environment paths, alternate runtime interpreters/checkouts, and an
existing prefix without Conda metadata.

From the project root, initialize the workspace first:

```bash
source scripts/activate_project.sh
```

After the runtime prefix exists, activate it with:

```bash
source scripts/activate_runtime.sh
```

The runtime helper loads the existing manager's shell hook, activates the exact
managed prefix, and re-applies workspace initialization so fixed workspace
launchers retain their intended precedence. It does not create/repair the
environment or select the CUDA compiler. Activation is not an import/CUDA test.

Keep real `HOME`, existing `CONDA_ENVS_PATH`, pip/Hugging Face cache and login
settings. In particular preserve the workspace's existing `/root/.cache/pip`
exception. Install subprocesses set `CONDA_REGISTER_ENVS=false`; `PIP_TARGET`,
`PIP_PREFIX` and `PYTHONUSERBASE` redirects stop installation rather than writing
to an unintended prefix. Do not log environment dumps, tokens or credentials.
Unset uv/Torch-extension/CUDA/Triton caches may default under
`$WORKSPACE_ROOT/.workspace-env/cache`; existing settings are preserved.
Project activation also scopes FlashAttention, Torch extensions, Inductor and
Triton caches there. `MPLCONFIGDIR` keeps Matplotlib configuration/cache in
`$WORKSPACE_ENV/cache/matplotlib`. `XDG_CACHE_HOME` also defaults to that cache root for libraries
such as cuda-core; explicit existing settings are preserved. On Linux, FlashInfer reads `FLASHINFER_WORKSPACE_BASE`, so it
is defaulted to `$WORKSPACE_ENV` (the library appends `.cache/flashinfer`).
Setting `FLASHINFER_CACHE_DIR` alone would not relocate that Linux cache.
CUTLASS DSL uses `CUTE_DSL_CACHE_DIR`, defaulted to
`$WORKSPACE_ENV/cache/cute-dsl`; TVM-FFI uses `TVM_FFI_CACHE_DIR`, defaulted to
`$WORKSPACE_ENV/cache/tvm-ffi`. These defaults are also applied by the Python
runtime controller before probes; real HOME remains unchanged.

## Inspect source and plans

```bash
bash scripts/day1/install_env.sh
bash scripts/day1/preflight.sh
bash scripts/day1/build_kernel.sh
```

These are plans only. `UF_EXECUTE=1` does not bypass the controller's explicit
`--execute` requirement. After fetching the locked source, a CPU-only check is:

```bash
bash scripts/day1/preflight.sh --static
```

It checks the independent checkout, exact declared-patch state, official origin, exact HEAD,
dependency pins and CUDA guidance without importing runtime packages or probing
a GPU. Missing source fails instead of being downloaded implicitly. Archive the
actual checkout and package versions; the source lock is not a fully resolved
binary/transitive dependency lock.

## Required source compatibility patch and host JIT compiler

The FastVideo base SHA remains immutable. The source lock additionally pins
`patches/fastvideo-fa3-varlen-dropout.patch` and its SHA256. The locked wrapper
passed `dropout_p` to FA3, whose varlen interface does not accept it. For FA3,
this patch omits the zero-dropout argument and rejects nonzero dropout;
FA2/FA4 arguments and attention math are unchanged. This is a compatibility
repair, not a speed optimization. See [patch provenance](../patches/README.md).

After fetching the source and before strict source/runtime checks:

```bash
# Plan only, no source mutation:
python3 tools/apply_source_patches.py --repo FastVideo
# Explicit, checksum-verified application (idempotent for the exact state):
python3 tools/apply_source_patches.py --repo FastVideo --execute
```

Strict checks compare the complete actual Git diff byte-for-byte with the locked
patch, while still checking the original HEAD/origin. Missing patches, unrelated
changes and untracked files fail; this does not permit arbitrary dirty checkouts.
Every new baseline source record includes both the upstream SHA and patch SHA.

The new GPU container has no system C compiler. Triton builds a small CUDA driver
helper during import, even when the attention wheels are already compiled.
Project activation and the Python controller now default `CC`/`CXX` to the
existing executable GCC/G++ in `UF_BUILD_PREFIX`, preserving explicit values.
This changes neither global PATH nor CUDA_HOME/LD_LIBRARY_PATH; full CUDA source
builds still use `with_cuda_toolchain.sh`. No system compiler install is needed.

## Prepare runtime Torch and the build toolchain

First prepare Python 3.12 and the exact Torch dependency required by the pinned
FastVideo source in the runtime prefix. The pinned source currently specifies
`torch==2.12.0` and lists `cu126`/`cu130`; this installation route selects `cu126`
to match the CUDA 12.6 build toolchain, subject to the driver/runtime checks.
Do not infer compatibility from the CUDA version displayed by `nvidia-smi` alone.
Runtime Torch must be installed and importable before building its extension.

### Bootstrap commands from an empty project environment

These are installation commands, not dry-runs. They use the existing system
manager after loading the root workspace settings. The named environments must
resolve under `$TOOLS_ROOT/conda-envs`; preserve that existing workspace setup
rather than creating another manager or changing HOME. For an existing prefix,
inspect its state instead of blindly repeating `conda create`.

```bash
source ${WORKSPACE_ROOT}/activate.sh --keep-proxy
/opt/conda/bin/conda create -n ultrafast-wan python=3.12 pip --yes
/opt/conda/bin/conda create -n ultrafast-wan-build --override-channels \
  -c nvidia/label/cuda-12.6.3 -c conda-forge \
  'cuda-toolkit=12.6' 'gcc_linux-64=12' 'gxx_linux-64=12' \
  make ninja cmake --yes
```

From the project root, initialize the project variables and bootstrap uv/Torch
in the runtime interpreter, not Conda base or the build environment:

```bash
source scripts/activate_project.sh
"$UF_PYTHON" -m pip install --no-user --disable-pip-version-check uv
"$UF_PYTHON" -m uv pip install --python "$UF_PYTHON" \
  --index https://download.pytorch.org/whl/cu126 \
  --default-index https://pypi.org/simple 'torch==2.12.0'
```

If a reviewed network workaround needs direct access to the Torch download
host, apply `NO_PROXY` to that invocation only, preserving its existing value:

```bash
NO_PROXY="${NO_PROXY:+$NO_PROXY,}download.pytorch.org" \
  "$UF_PYTHON" -m uv pip install --python "$UF_PYTHON" \
  --index https://download.pytorch.org/whl/cu126 \
  --default-index https://pypi.org/simple 'torch==2.12.0'
```

This is an optional alternative to the preceding uv command, not an additional
required install. Do not persist it in workspace configuration, shell startup
files or global proxy settings. Both named prefixes, CUDA Torch, the native
kernel and attention artifacts, and the full engine dependency installation have
now been prepared. The bootstrap commands remain here for reproduction; do not
rebuild or recreate the completed environment when a new compatible H100 container is allocated.
Retain the final dependency snapshot and build records. CPU imports and package
metadata do not establish GPU linkage/numerical readiness.

Prepare compiler tools separately in `ultrafast-wan-build`; do not replace the
system CUDA/GCC or the runtime's Python. Use the toolchain wrapper to scope
compiler selection to one child command:

```bash
bash scripts/with_cuda_toolchain.sh nvcc --version
```

Conda places CUDA headers under `targets/x86_64-linux/include`, while some
Torch/CMake helpers still search the prefix `include` directory. The build
wrapper scopes `CUDA_INC_PATH`/`CPATH` to that target directory; the kernel helper
also supplies `-DCUDA_TOOLKIT_INCLUDE` to the legacy CMake finder. No headers or
system symlinks are replaced.

Check the actual compiler paths/versions before use. The wrapper sets
`CUDA_HOME`, `CUDACXX`, `CC`, `CXX`, `CUDAHOSTCXX` and build-tool PATH for its child;
it defaults to `MAX_JOBS=4`/`NVCC_THREADS=1`, preserves explicit overrides, and
does not set `LD_LIBRARY_PATH` or alter the parent shell. It is an execution
wrapper, not a dry-run controller: its command argument determines what runs.
`activate_runtime.sh` does not select compilers. The native-kernel helper has its
own bounded build settings; other source builds use the wrapper. Do not overwrite
global compiler symlinks or shared workspace files.

## glibc 2.31: build a native kernel wheel

The target node has glibc 2.31. The full installer requires a source-built native
`fastvideo-kernel` wheel on identified glibc versions below 2.34. A binary built
for a newer glibc cannot be repaired by changing its filename, wheel tags or
package metadata. Do not replace the host's glibc to bypass this gate.

Use the project's separate build entry point after runtime Torch, the build
prefix and the locked kernel CUTLASS submodule are ready:

```bash
# Plan only:
bash scripts/day1/build_kernel.sh
# Actual build, within the authorized installation milestone:
bash scripts/day1/build_kernel.sh --execute
```

`tools/build_kernel.py` uses the runtime Python and its Torch, with CUDA/GCC from
`UF_BUILD_PREFIX`. It verifies the locked FastVideo checkout and the kernel
CUTLASS gitlink, builds the source at `third_party/FastVideo/fastvideo-kernel`,
and defaults to `artifacts/wheels/kernel-sm90`. It targets `sm90a`/H100 and uses
bounded build concurrency. Optional TK/VSA, Ulysses device A2A and attention-QAT
kernels are disabled for this dense single-node scope; the wheel is not evidence
that those optional features work.

The helper requires a native `.so` in the resulting wheel and writes
`build-manifest.json` with source/toolchain/flags and wheel SHA256. Its successful
status is `built_not_gpu_validated`. An output directory already containing a
wheel is refused; preserve it and use `--output` with a new in-project directory.
Build prerequisites may install packaging/build helpers in the runtime prefix;
no model weights are fetched by this helper.

## Install using the built wheel, then attention packages

Replace the placeholder below with the actual reviewed build artifact:

```bash
export UF_NATIVE_KERNEL_WHEEL="/absolute/path/to/the-built-fastvideo-kernel.whl"
# Plan only; FA3 installation also includes the pinned FA2 namespace.
bash scripts/day1/install_env.sh --torch-backend cu126 --attention fa3 --kernel-wheel "$UF_NATIVE_KERNEL_WHEEL"
# Actual source-build/install action after prerequisites and wheel review:
source scripts/activate_runtime.sh
FLASH_ATTN_CUDA_ARCHS=90 FLASH_ATTENTION_FORCE_BUILD=TRUE \
  bash scripts/with_cuda_toolchain.sh \
  bash scripts/day1/install_env.sh --torch-backend cu126 --attention fa3 --kernel-wheel "$UF_NATIVE_KERNEL_WHEEL" --execute
```

To build reusable attention wheels separately, the bounded entry point is:

```bash
# Plan only. Build one component first with --component fa3 or fa2.
bash scripts/day1/build_attention.sh --component all
# Explicit source builds; choose jobs for the actual container CPU/RAM quota.
bash scripts/day1/build_attention.sh --component all --jobs 4 --execute
```

The helper verifies the exact source/package versions and writes separate
build manifests, logs and hashes under `artifacts/wheels/attention-sm90/components`.
It requires the runtime Torch and build prerequisites to exist, installs no
prerequisites, and never runs GPU tests. FA2 uses the official source archive
with its SHA256; FA3 uses the locked Hopper checkout. Only these explicit
rebuild commands disable pip's build cache to prevent reuse of a different
architecture/profile wheel. Existing cache settings and native pip are unchanged.

The FA3 profile targets **H100, BF16, head dimension 128**. It preserves backward,
varlen and split support, while disabling FP16/FP8, other head dimensions, SM80,
paged/append KV, local attention, softcap and packed GQA. This is the Wan profile,
not a general-purpose FlashAttention wheel. Preserve the manifest with the wheel.
In the locked Wan path, the [UMT5 text encoder](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/models/encoders/t5.py#L119)
uses its own einsum/softmax attention, and the
[Wan VAE](https://github.com/hao-ai-lab/FastVideo/blob/a04639fa976d9f27ea0ff0c3febb9e7643ecbc37/fastvideo/models/wan/vae.py#L539)
uses Torch SDPA. This FA3 profile applies to the Wan transformer attention;
text encoding and decode retain separate implementations and timing scopes.
This is source inspection, not a measured stage speedup.

Once both attention artifacts are built and reviewed, reuse them without
rebuilding the attention source:

```bash
source scripts/activate_runtime.sh
bash scripts/day1/install_env.sh --torch-backend cu126 --attention fa3 \
  --kernel-wheel "$UF_NATIVE_KERNEL_WHEEL" \
  --fa2-wheel /absolute/path/to/flash_attn-2.8.1-built-wheel.whl \
  --fa3-wheel /absolute/path/to/flash_attn_3-3.0.1-built-wheel.whl --execute
```

The installer still verifies the locked FA3/CUTLASS source, and validates each
wheel's metadata against its exact expected package name/version. The public
FA3 version is read from the locked `hopper/__init__.py`, not inferred from a
filename. Artifact metadata remains separate from linkage/GPU correctness.

The final dependency installer runs uv from the locked FastVideo checkout,
including that checkout's declared prerelease policy. A raw uv command run from
a different working directory may resolve a different dependency set. Preserve
the final environment snapshot for reproduction.

On execution, the installer verifies the wheel's `Name` and `Version` against the
pinned `fastvideo-kernel` dependency and passes the artifact as a direct resolver
input alongside editable FastVideo. Later full dependency installation must
retain that input so the resolver does not silently replace it with the
incompatible published binary.

**Metadata matching is not ABI validation.** Retain the wheel's build provenance,
check extension linkage/required library versions, import it with the actual
runtime Python/Torch, and execute the relevant GPU path. Record Python tags,
Torch ABI, CUDA/compiler versions and linked C++ runtime. Do not label a wheel
compatible solely because the installer accepted its metadata.

The main training setting is **FA3 with eager execution**, but not every attention
path becomes FA3. FastVideo's no-pad/equal-length packed paths still use FA2 and
require its `flash_attn` namespace; the standalone FA3 `flash_attn_interface`
alone is insufficient. The installer therefore includes pinned `flash-attn==2.8.1`
for `--attention fa3`, then builds the locked FA3 `hopper` source with its required
CUTLASS revision. There is no upstream FA2 wheel for this Torch 2.12 combination;
use a source build with `FLASH_ATTN_CUDA_ARCHS=90` and
`FLASH_ATTENTION_FORCE_BUILD=TRUE`, the CUDA 12.6/GCC 12 toolchain and bounded jobs.
Keep both namespaces available and record the implementation actually used by
each tested path. Installation does not prove either backend's GPU correctness.

SDPA is an explicit fallback, selected with `--attention sdpa`; it does not satisfy
the FA3 gate or remove the full dependency installer's native-wheel requirement
on this host. If used, record it as a distinct environment protocol. Do not
silently fall back from FA3 to FA2/SDPA and still report an FA3 pass.

## Historical CPU preparation while the H100 queued

During CPU preparation, `H100 GPU node` was queued and the user restarted
`CPU control node`. Both nodes use the same workspace prefixes. Full engine
installation is complete; the latest uv check passed on 189 compatible packages
after the same-version HTTPX SOCKS extra was added. The CPU preflight and
dependency-check entry points are:

```bash
source scripts/activate_runtime.sh
# Plan only:
bash scripts/day1/preflight.sh --cpu
# Actual CPU-only import/metadata/origin checks:
bash scripts/day1/preflight.sh --cpu --attention fa3 --execute
"$UF_PYTHON" -m uv pip check --python "$UF_PYTHON"
```

The CPU mode imports only CPU-capable base libraries, checks the exact package
pins and verifies that `find_spec("fastvideo").origin` resolves to the locked
editable source from the project working directory. Its result is explicitly
`mode=cpu-executed`, `scope=cpu-readiness-only`, `gpu_checked=false`.
GPU-linked imports, native GPU kernels and attention forward/backward are
reported as deferred. It performs no CUDA availability/device query and is not
the GPU gate. `--cpu` cannot be combined with `--static` or the install action.

The recorded **CPU preflight-r2 passed**, including `torch`, `numpy`,
`transformers`, `diffusers`, `datasets`, `pyarrow`, `av`, `cv2` and `yaml` imports.
It verified kernel 0.3.5, FA2 2.8.1 and FA3 3.0.1 via installed distribution
metadata and checked the locked editable FastVideo origin. GPU-linked imports,
kernel execution and attention forward/backward remain deferred.

The earlier missing `libGL` dependency for `cv2` was repaired with conda-forge
`libgl` in the **runtime prefix**, using the existing system `/opt/conda` manager.
No global library, `LD_LIBRARY_PATH` or system package modification was used.
Keep this runtime dependency in the environment record; installing OpenCV's
Python package alone was insufficient on this CPU node.

| Preflight mode | Checks | GPU work |
| --- | --- | --- |
| `--static` | Locked source and dependency declarations | None |
| `--cpu --execute` | Base imports, installed versions and editable origin | None |
| `--execute --expected-gpus 1` | Full single-H100 imports/native/attention numerical checks | Required |

## CPU teacher configuration/tokenizer preparation

The asset plan is based on
[`configs/wan_teacher_assets.json`](../configs/wan_teacher_assets.json):
`Wan-AI/Wan2.1-T2V-1.3B-Diffusers` at revision
`0fad780a534b6463e45facd96134c9f345acfa5b`, Apache-2.0. The complete manifest has
19 files / 28,928,887,859 bytes. This is the full snapshot's logical file size,
not measured network traffic or a GPU-memory requirement.

Use the existing workspace proxy within the requesting shell. The public
download uses `token=False`; keep the endpoint, login and proxy configuration
unchanged and never print tokens or signed download URLs:

```bash
source scripts/activate_runtime.sh
activate_proxy
# Plans only: no HF import, download or directory writes.
bash scripts/day1/prepare_model.sh
bash scripts/day1/prepare_model.sh --configs-only
# CPU configuration/tokenizer preparation:
bash scripts/day1/prepare_model.sh --configs-only --execute
```

The existing proxy requires HTTPX's SOCKS support for the HF client. That extra
has now been added at the **same installed HTTPX version**, including `socksio`,
in the runtime prefix. A reproduction command preserves that version:

```bash
UF_HTTPX_VERSION=$("$UF_PYTHON" -c 'from importlib.metadata import version; print(version("httpx"))')
"$UF_PYTHON" -m uv pip install --python "$UF_PYTHON" "httpx[socks]==$UF_HTTPX_VERSION"
```

This is a runtime dependency repair, not a change to shared proxy settings or
an instruction to reinstall an already repaired environment.

The recorded `--configs-only --execute` run verified **11 files / 21,553,575
bytes**: JSON configuration/index files and tokenizer assets, with no transformer,
UMT5 or VAE weight shards. Its `.ultrafast-wan-assets.json` receipt is
`status=partial_downloaded_verified`, `partial=true`,
`full_asset_hashes_verified=false`; no model was loaded or GPU checked.

Full teacher preparation is a later weight-acquisition step, not part of the
completed configuration-only run:

```bash
# Future full-weight preparation only, after that step is authorized:
bash scripts/day1/prepare_model.sh --execute
```

The tool binds receipt identity to the manifest/revision, refuses unrelated or
unlisted pre-existing targets, verifies file sizes and hashes, and retains
failures for same-revision review. Keep the partial receipt; a future full run
must finish the same pinned assets.

Before Day 1 model execution, readiness must include **all 19 actual files with
their manifest sizes**, not just a receipt or component directories. Managed
assets also need `downloaded_verified`, `partial=false`,
`full_asset_hashes_verified=true`, the complete `verified_files` record and
matching repo/revision/manifest SHA256. The launch gate checks this small proof
and actual file sizes without rehashing 29 GB. A missing receipt does not make
missing teacher files acceptable. Configuration-only assets cannot run Day 1.

A local CPU tokenizer check can produce token IDs and masks from these assets.
It does **not** produce T5 embeddings: those require the UMT5 weight shards and
encoder execution. It also does not complete `preprocess_text.sh`, which runs
the official text encoder path and writes training Parquet data. That
preprocessing and the training-to-inference loop remain unrun.

## H100 preflight after allocation; four-GPU gate later

After installation/import/linkage checks have completed, the current authorized
single-H100 check is:

```bash
source scripts/activate_runtime.sh
bash scripts/day1/preflight.sh --attention fa3 --expected-gpus 1 --execute
```

This checks runtime Python/package versions, CUDA, the selected attention API and
small BF16 forward/backward operations with finite gradients. It directly loads
`fastvideo_kernel._C.fastvideo_kernel_ops` from the project environment and compares
its BF16 RMSNorm/LayerNorm forward results against Torch references at
`rtol=1e-2`, `atol=1e-2`; this check establishes no native backward claim.
For FA3, require
`flash_attn_interface` and FastVideo's selected `fa_version == "3"` for its tested
FA3 path; this does not establish that no-pad/packed paths also run FA3. Preserve JSON
and raw error logs, including failed attempts. This single-card command has
now passed on the recorded H100; it still does not test a complete model.

The default remains four visible H100s. A later four-GPU milestone must run the
default preflight and the actual distributed smoke separately. A single-GPU
pass does not establish NCCL collectives/topology, four-card memory fit, DCP
save/restore, student export, video generation, convergence or a speedup. No
model weights, four-GPU training or RBA are part of this environment check.

## Evidence to retain

Record node/date, allocated and visible GPU count/model/memory, driver, OS/glibc,
manager/runtime/build prefixes, Python/Torch/CUDA build, nvcc/GCC/G++/CMake/Ninja,
FA2/FA3 and other package versions, source/submodule revisions, dirty diff,
compiler settings, wheel SHA256/build manifest/linkage, exact commands, raw logs,
exit codes, time/cost and the scope of each passed/failed gate. Keep secrets out
of public evidence. A package snapshot or test result from the control node is
not automatically evidence for the GPU node.

## Dependency-free local checks

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_environment.py' -v
bash -n scripts/activate_runtime.sh scripts/day1/install_env.sh scripts/day1/preflight.sh scripts/day1/build_kernel.sh
```

These checks do not install dependencies or certify the server environment.
