# Inference optimization task

Status: planned; the inference adapter and output acceptance thresholds are not implemented.

Freeze a local student checkpoint, sampling schedule, dimensions, CFG, seeds and request set. First profile text encoding, conditioning, DiT, VAE, transfers and MP4 export. Optimize measured hotspots. Pipeline work is capped at half a day and is not a required new subsystem.

Define an inference-specific output/quality judge and timing harness. The default training-loss statistical judge is not automatically a video-output judge. Report cold start, warm new-prompt end-to-end latency, stage times and multi-worker throughput separately. Do not alter step count or cache scope inside a claimed equivalent comparison.

See [workflow](../../docs/WORKFLOW.md) and [acceptance gates](../../docs/ACCEPTANCE.md).
