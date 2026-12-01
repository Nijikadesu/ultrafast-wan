# Training optimization task

Status: planned; not formulated, launched or verified.

Optimize the fixed four-GPU Wan DMD2 workload. Preserve data/order, precision, losses, learning rates, batch, updates, teacher freezing, student/critic optimizer state, EMA, RNG and checkpoint recovery. Prepare the task adapter and freeze the judge before candidates. Follow the pinned upstream RBA protocol; do not call a custom smoke check a full judge PASS.

Record: formulation cost; at least six baseline seeds if the statistical gate is needed; candidate paired trajectory; timing; final independent verification; accepted/rejected patches and total GPU/API cost. No automatic RBA launcher is installed or run in Day 1.

See [workflow](../../docs/WORKFLOW.md), [experiments](../../docs/EXPERIMENTS.md), and the [handoff template](../../docs/templates/handoff.md).
