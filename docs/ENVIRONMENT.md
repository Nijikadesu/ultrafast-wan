# GPU runtime setup

The GPU path targets Linux x86-64, Python 3.12, CUDA 12.6 and Hopper H100 GPUs. See [runtime versions](../configs/runtime_versions.json), [upstream commits](../configs/upstreams.lock.json) and the [FastVideo compatibility patch](../patches/README.md). Offline checks use the standard library and need none of these packages.

## Workspace and sources

Use a writable workspace outside the home directory and Conda installation. The example assumes the checkout is an immediate child of this workspace. The training scripts expect a dedicated tools directory beneath it. Configure paths in Bash before running the wrappers.

```bash
export WORKSPACE_ROOT="$(cd .. && pwd -P)"
export TOOLS_ROOT="$WORKSPACE_ROOT/tools"
export WORKSPACE_ENV="$WORKSPACE_ROOT/.workspace-env"
source scripts/activate_project.sh
python3 tools/upstreams.py fetch --repo FastVideo --repo flash-attention --submodules --execute
python3 tools/apply_source_patches.py --repo FastVideo --execute
python3 tools/upstreams.py status --repo FastVideo --repo flash-attention --strict
```

To inspect the RBA tools at the recorded revision, run `python3 tools/upstreams.py fetch --repo ResearchBoost-Agent --execute`. The Wan benchmarks run from the local [rba directory](../rba/README.md).

The optional [local settings template](../configs/local.env.example) can be copied to `configs/local.env`. Conda activation uses `UF_CONDA_EXE`, then `CONDA_EXE`, then the executable on `PATH`. A custom setup script runs only when `UF_WORKSPACE_ACTIVATION` is explicitly set. Use a trusted script that tolerates repeated sourcing.

## Runtime and build tools

The following installation commands create two fresh prefixes. Reuse existing compatible prefixes on subsequent runs. The runtime holds Python and Torch. The build prefix supplies NVCC, the host compiler and build tools.

```bash
conda create --prefix "$UF_ENV_PREFIX" python=3.12 pip --yes
conda create --prefix "$UF_BUILD_PREFIX" --override-channels \
  -c nvidia/label/cuda-12.6.3 -c conda-forge \
  'cuda-toolkit=12.6' 'gcc_linux-64=12' 'gxx_linux-64=12' make ninja cmake --yes
source scripts/activate_runtime.sh
python -m pip install --no-user uv packaging ninja psutil setuptools wheel
python -m uv pip install --python "$UF_PYTHON" \
  --index https://download.pytorch.org/whl/cu126 \
  --default-index https://pypi.org/simple 'torch==2.12.0'
bash scripts/with_cuda_toolchain.sh nvcc --version
```

## Native kernels and attention

The build scripts check the upstream revisions and CUTLASS submodules. Build a native FastVideo kernel wheel for the target system, including systems with glibc below 2.34. The FA3 build is specialized for SM90, BF16 and head dimension 128, with backward and variable-length support. The patch omits a zero-dropout keyword unsupported by the FA3 variable-length API and rejects nonzero dropout.

```bash
bash scripts/day1/build_kernel.sh --execute
bash scripts/day1/build_attention.sh --component all --jobs 4 --execute
```

Review the build manifests. With exactly one matching wheel per directory, install the verified artifacts as follows.

```bash
bash scripts/day1/install_env.sh --torch-backend cu126 --attention fa3 \
  --kernel-wheel artifacts/wheels/kernel-sm90/*.whl \
  --fa2-wheel artifacts/wheels/attention-sm90/components/fa2/*.whl \
  --fa3-wheel artifacts/wheels/attention-sm90/components/fa3/*.whl --execute
```

## Verification

```bash
bash scripts/day1/preflight.sh --static
bash scripts/day1/preflight.sh --cpu --execute
bash scripts/day1/preflight.sh --attention fa3 --expected-gpus 1 --execute
export TMPDIR="$WORKSPACE_ENV/tmp"
mkdir -p "$TMPDIR"
python tools/check_attention_numerics.py --output runs/attention-check.json --execute
```

For the numerical check, keep temporary files and explicit cache directories under `WORKSPACE_ROOT`. The static check inspects source compatibility, the CPU check verifies imports, and GPU checks exercise the selected backend. Use [NCCL checks](NCCL.md) on four devices before distributed training. The [usage guide](USAGE.md) covers model conversion and text preparation.
