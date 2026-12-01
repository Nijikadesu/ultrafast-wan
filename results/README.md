# Results

CPU and single-H100 environment validation have passed; records live under `docs/validation/`. Eight GPU text embeddings and one normal teacher video have passed sanity checks. Model training, exported student generation and formal performance/quality benchmarks have not run. The one recorded teacher request is not a speedup benchmark.

Keep machine logs in ignored `results/raw/` or `runs/`. Reviewed public exports may be committed under `results/tables/` and `results/figures/` with the exact command, protocol, source/weight revisions, seeds, hardware and raw evidence references. Never create placeholder speedup numbers or mix dry-run output with measured results.

See [experiment matrix](../docs/EXPERIMENTS.md) and [manifest template](../configs/run_manifest.example.json).
