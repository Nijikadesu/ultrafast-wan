# Training benchmark

The benchmark executes FastVideo's Wan trainer at the original per-rank batch and shape on one GPU. [The protocol](protocol-development-v1.json) and [timing table](../../docs/TRAINING_ACCELERATION.md) specify what is included.

Start with the resolved four-step training configuration. Keep a separate copy for each path. In the candidate, change the following targets while preserving model arguments, optimizer settings, losses, EMA decay and update cadence.

| Configuration key | Candidate value |
| --- | --- |
| `callbacks.ema._target_` | `ultrafast_wan.async_ema.AsyncEMACallback` |
| `models.student._target_` | `ultrafast_wan.attention_checkpoint_wan.AttentionCheckpointWanModel` |
| `models.critic._target_` | `ultrafast_wan.attention_checkpoint_wan.AttentionCheckpointWanModel` |

The attention policy defaults to 30 blocks per role. The optional `ultrafast_wan.attention_checkpoint_wan.AttentionCheckpointCounters` callback tracks saves and reuses.

## Commands

From the repository root, activate the [GPU runtime](../../docs/ENVIRONMENT.md). Set `BASELINE` and `CANDIDATE` to the corresponding resolved JSON files. Use a fresh output directory per invocation.

```bash
python rba/training/profile_wan.py --config "$BASELINE" --output runs/profile-baseline
python rba/training/loop_bench.py --mode numeric --steps 5 --deterministic-attention \
  --config "$CANDIDATE" --output runs/numeric-candidate
python rba/training/loop_measure.py --baseline "$BASELINE" --candidate "$CANDIDATE" \
  --output runs/training-timing
```

These commands preview the plans. For execution, use `--execute` on an idle GPU. Launch individual trainer workers with `python -m torch.distributed.run --standalone --nproc_per_node=1` in place of `python`. The timing controller `loop_measure.py` launches its own workers and uses NVML to check device identity and activity.

Repeat numeric mode on the baseline to compare the five-step cycle, including one student update. Deterministic attention is a diagnostic setting. The independent timing processes use default FA3, drain pending EMA updates at window boundaries, and exclude validation and checkpoint writes. See the [RBA disclosure](../README.md).
