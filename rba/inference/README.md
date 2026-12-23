# Inference optimization task

Bounded single-H100 profiling and development screens are implemented. The normal inference entry point is unchanged; an experimental candidate is never enabled implicitly. These checks are not the official RBA quality judge or a service benchmark.

`profile_wan.py` loads the frozen exported student once, measures first and warm new-prompt requests, checks repeated outputs, and captures one full-pipeline trace. `bench_wan.py` compares every latent, raw decoded tensor and decoded RGB hash against that original baseline. Both require `--execute`; a dry-run only previews the plan. Use a new output directory for each execution.

```bash
python rba/inference/profile_wan.py --config "$CONFIG" --output "$NEW_OUTPUT"
python rba/inference/bench_wan.py --config "$CONFIG" --output "$NEW_OUTPUT" \
  --reference "$BASELINE_RESULTS" --variant baseline
python rba/inference/summarize_trace.py "$TRACE_GZ" --output "$NEW_SUMMARY"
```

Freeze config, model receipts, source hashes, prompts, seed and hardware before measuring. Preserve four steps, precision and dimensions. Profile runs are excluded from speed measurements. Final adoption requires independent baseline/candidate/baseline measurements with a predeclared benefit and drift gate; new prompts include actual text encoding and MP4 saving. First-request compilation and verification costs are reported separately.

GPU execution needs an idle-device guard, a time budget and telemetry. Yield only the experiment's own process group when another GPU workload appears. Generated evidence stays in ignored `runs/`.

See [workflow](../../docs/WORKFLOW.md) and [acceptance gates](../../docs/ACCEPTANCE.md).

The explicit experimental option is `--variant vae-affine`. It installs the local VAE affine fusion only in this benchmark process, with first-live exact checks and fallback for unsupported inputs. Its first request includes compilation and checks. The normal application entry point stays unchanged.

See the [measured inference report](../../docs/validation/inference-optimization-2026-12-11.md): 1.0283× warm end-to-end speedup on the frozen development workload, with exact outputs. This is not a general shape/precision guarantee.

The combined option `--variant vae-residual` additionally fuses the DiT MLP residual update and its layout conversion. It requires all 120 residual calls per four-step request to use the candidate, with zero fallback, plus exact original output hashes. Unsupported workloads fail the benchmark gate. See the [follow-up report](../../docs/validation/inference-residual-2026-12-11.md): incremental 1.0400× and directly measured cumulative 1.0658× on the same development workload. This remains opt-in and does not alter training.
