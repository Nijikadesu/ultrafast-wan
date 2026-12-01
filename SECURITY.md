# Security and private data

Do not put tokens, SSH material, internal dataset samples, private endpoints or full environment dumps in issues, logs or commits. Use the existing workspace's authentication without copying or printing it.

Report sensitive issues privately to the repository owner rather than opening a public issue containing exploit details or credentials. This scaffold has no public release or security support commitment yet.

Run optimization agents in scoped workspaces with a frozen read-only judge. Read `docs/WORKFLOW.md` before granting execution. `--execute` is an action gate, not authorization to exceed the current milestone.
