# Contributing

Start with [AGENTS.md](AGENTS.md), [current status](docs/STATUS.md), and the [workflow](docs/WORKFLOW.md). Claim one task in [TASKS](docs/TASKS.md), state file ownership and acceptance evidence, and keep changes focused.

## Local checks

The scaffold tools use Python's standard library and Bash. They do not require the GPU environment.

```bash
python3 tools/verify.py --plans
```

Commands under `scripts/day1/` default to dry-run. A displayed plan is not evidence that the corresponding GPU command works. Use `--execute` only within a subsequently authorized milestone, on allocated hardware and after reviewing [Day 1](docs/DAY1.md).

## Changes and reviews

1. Open or claim a task; specify scope, protocol and expected artifacts.
2. Implement one change per branch and preserve unrelated work.
3. Run appropriate checks; attach actual command, exit status and sanitized evidence.
4. For performance changes, compare a frozen baseline on the same workload. Keep raw measurements, noise estimates and correctness results.
5. Update status and handoff notes. Review and merge locally; publication and pushes require a separate user instruction.

Do not commit credentials, dependency checkouts, raw datasets, checkpoints or runtime logs. Public results require a reviewed sanitized export and a reproduction command. Do not add CI badges, speedup claims or release status before the corresponding checks have actually run.
