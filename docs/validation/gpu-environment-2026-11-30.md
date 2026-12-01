# Single-H100 environment validation — 2026-11-30

## Scope and outcome

Executor: `H100 GPU node`. This records installation compatibility and small
numerical checks on one H100. Full teacher weights, model forward/generation,
four-GPU communication/training, RBA runs and speed/quality measurements were
not executed. The existing runtime and all three built wheels were reused;
no package reinstall, base/system change or CUDA rebuild was required.

**G1-SINGLE passed.** Fresh-shell FA3 and FA2 preflights both returned
`passed=true`, empty errors and exit0. Their exact-patch source gates passed;
compiler defaults were applied without manual CC overrides. Local and GPU-node
repository verification passed 77 tests, static checks and six default plans.

## Actual allocation and runtime

| Setting | Observed value |
| --- | --- |
| GPU | One NVIDIA H100 80GB HBM3, 81559 MiB visible, compute capability 9.0 |
| Driver / Torch CUDA build | 580.95.05 / 12.6 |
| Runtime | Python3.12.16, Torch2.12.0+cu126 |
| Package set | 189 distributions; versions match the CPU snapshot; uv check exit0 |
| CPU / RAM available to container | cgroup quota 8 CPUs / 128 GiB; host-visible counts are larger |
| Native / FA2 / FA3 | fastvideo-kernel0.3.5 / flash-attn2.8.1 / flash-attn-3 3.0.1 |
| Workspace rules | check_workspace exit0; fixed Codex/Claude/Node/npm and managed runtime precedence retained |

Power limit was queried (700 W), not changed. Single-GPU topology is recorded;
this does not establish four-GPU interconnect or collective correctness.

## Repairs and source provenance

The first preflight failed during Triton import because the new container had
no system C compiler. The project now defaults unset `CC`/`CXX` to the existing
executable GCC/G++ under the managed build prefix. Explicit overrides remain
untouched. This sets no global PATH, CUDA_HOME or LD_LIBRARY_PATH and installs
nothing into the system. Runtime activation and Python-controlled children use
the same defaults.

The second preflight passed native normalization and fixed-length FA3 backward,
but masked cross-attention raised TypeError. FastVideo passed `dropout_p` to an
FA3 interface without that keyword. The reviewed compatibility patch omits
zero dropout for FA3 and rejects nonzero dropout before backend dispatch;
FA2/FA4 behavior and the attention math remain unchanged.

- FastVideo base: `a04639fa976d9f27ea0ff0c3febb9e7643ecbc37`.
- Patch: [fastvideo-fa3-varlen-dropout.patch](../../patches/fastvideo-fa3-varlen-dropout.patch).
- Patch SHA256: `054dd9099bf4e7973245ebe6f39b65ef89e09c3508d40593591362ff3f4d3c26`.
- FA3 source: `6de69f35f73de320fb4340a408755a6a14fb1f06`.

HEAD/origin are checked independently. Source gates require the complete actual
Git diff to exactly equal the declared patch bytes; missing patches, other
tracked changes and untracked files are rejected. The original base SHA is not
rewritten. The application tool defaults to a plan and does not fetch/reset or
commit; exact already-applied state is idempotent. Day 1 receipts now record the
base commit plus declared/applied patch checksums.

## Numerical checks actually executed

The existing preflight directly loaded the installed native `.so` and compared
BF16 `rms_norm_cuda` and `layer_norm_cuda` against Torch at `rtol=1e-2`,
`atol=1e-2`. On the checked `(8,1024)` sample, both maximum absolute errors were
0.0. This is forward-only native normalization evidence, not native backward.

The [reference script](../../tools/check_attention_numerics.py) is byte-identical
to the executed run script (SHA256
`dbb29f6998d892504c70e47da37471dd844d7422be10268de2d0afd1e3851e9b`).
It tests B=2, Sq=64, Sk=80, H=4, D=128, BF16, noncausal, seed2026, dropout0.
The masked second sample has query length48 and key length64. Inputs and BF16
incoming gradients are identical across implementations; invalid-query incoming
gradients are zero. The reference explicitly computes FP32 QK/softmax/V with
TF32 disabled and BF16 gradient boundaries. Output comparison uses the FP32
reference before output rounding; masked output comparisons use valid queries,
and all q/k/v gradients are checked.

| Executed path | Max absolute output error | Max dQ / dK / dV error | Result |
| --- | --- | --- | --- |
| Direct FA2 fixed-length API | 0.003314853 | 0.00390625 / 0.00390625 / 0.0078125 | PASS |
| Direct FA3 fixed-length API | 0.003314853 | 0.00390625 / 0.00390625 / 0.0078125 | PASS |
| Actual FastVideo FA3 masked-varlen wrapper | 0.003314853 | 0.00390625 / 0.00390625 / 0.0078125 | PASS |

Output tolerance was fixed at `rtol=0.02, atol=0.01`, gradient tolerance at
`rtol=0.03, atol=0.01`, before execution. No result-dependent tolerance changes
were made. Outputs and gradients were finite and had the required shape/dtype.
The actual patched wrapper also rejected `dropout_p=0.1` with ValueError.
FastVideo's fixed and varlen resolvers both reported FA3. FA2 remains installed
and its direct API is tested; that is not a claim that FastVideo's global
resolver was forced to FA2. Some packed self-attention helpers still use FA2.

These small checks establish only the sampled numerical/ABI scope. They do not
establish full model equivalence, convergence, full-video quality or a speedup.

## Commands and retained evidence

Run from the project in Bash, after the existing root workspace activation:

```bash
source scripts/activate_runtime.sh
python3 tools/apply_source_patches.py --repo FastVideo --execute
bash scripts/day1/preflight.sh --attention fa3 --expected-gpus 1 --execute
bash scripts/day1/preflight.sh --attention fa2 --expected-gpus 1 --execute
# Numerical tool defaults to a plan; this explicit invocation runs the GPU check.
"$UF_PYTHON" tools/check_attention_numerics.py \
  --output "$PROJECT_ROOT/runs/a-new-run/attention-reference.json" --execute
```

The final SSH session was interrupted during result collection. Reconnection
confirmed both persisted preflight JSON receipts and exit0 markers before the
final summary was generated; no completed check was restarted.

Each numerical output must use a new path; preserve prior results. The four
actual preprocessing/train/export/inference commands also passed offline
`--help` import/argument checks in separate processes. They loaded no weights
and do not count as execution of those workflows.

Raw paths below are under ignored `runs/environment-gpu-20261130/`:

| Evidence | Meaning |
| --- | --- |
| `preflight-fa3-r1.json`, `.stderr.log` | Failed import/compiler attempt, retained |
| `preflight-fa3-r2.json`, `.stderr.log` | Native/fixed FA3 pass; masked API failure, retained |
| `preflight-fa3-r3.json`, `preflight-fa2-r1.json` | Final fresh-shell gates: both passed=true, exit0 |
| `compat-patch-applied.json`, `compat-patch-idempotent.json` | Base/patch SHA and exact-diff application evidence |
| `runtime-compiler.json` | Automatically selected project CC/CXX, no manual override in final shell |
| `attention-reference-r1.json`, `.log`, `gpu-attention-reference.py` | Three real numerical cases and nonzero-dropout rejection |
| `cli-help-summary.json`, `cli-help-*.log` | Four offline entry-point checks, exit0 |
| `hardware.json`, `nvidia-smi-query.csv`, `nvidia-smi-topo-m.txt` | Allocation, driver, topology and cgroup limits |
| `runtime-packages.json`, `uv-pip-check.log` | 189 versions and consistency |
| `workspace-check.log`, `cli-and-path-rules.json` | Workspace and fixed CLI checks |
| `repository-final.log` | Server repository regression and default plans |

The CPU preparation record remains [historical evidence](environment-2026-11-30.md).
Complete teacher assets and four-card training readiness remain separate gates.
