# ResearchBoost-Agent integration preparation

Training and inference are separate Wan tasks with separate frozen judges. The
planned task contracts live under this directory; adapters and measured runs are
still pending.

## CPU source preparation (2026-11-30)

The checkout is pinned to `223a085a297ca3ca058ad1cca56f034afe3bbac7`
from the official ResearchBoost-Agent repository. It is detached, clean and
ignored under `third_party/ResearchBoost-Agent`. System-Python AST checks passed
for 88 Python files, and `bash -n` passed for 34 scripts.

There is no root requirements/pyproject installation contract. The supplied
DMD2 example uses an SD1.5 recipe with Python3.8/Torch2.4.1/cu124. The Wan adapter
must target this project's Python3.12/Torch2.12/cu126 environment; do not run
that example's environment installer over this environment. `numerics` uses
Torch/NumPy; its dynamic compatibility and the Wan task adapters remain untested.

Codex/Claude/Node/npm workspace commands exist. `clawo` and `bwrap` were not
available at this check. Agent execution/sandbox setup and the frozen Wan
training/inference judges are separate follow-up tasks. No agent/model API call
or main-environment modification was made during source preparation.
