# DMD run completion and teardown failure

Run `wan-dmd2-20261130T195319Z-1` reached 4000/4000 outer iterations, with 9:14:30 on its training progress timer. Final checkpoint and validation completed before rank 0 failed during `tracker.finish()`. The job exited with code 1 at 2026-12-01 05:11:42 UTC. This is a failed process exit after completed training iterations, not a successful end-to-end run.

The traceback points to `fastvideo/training/trackers.py:382`: writing `wandb-summary.json.tmp` under the tracker run directory raises `FileNotFoundError`. `build_tracker()` implicitly selects W&B when the tracker list is empty and the project name is nonempty. Therefore `trackers: []` alone did not disable the tracker. The summary writer does not create its parent directory before writing; the log does not establish why that directory was absent. Subsequent NCCL shutdown warnings are not evidence of a training-time communication failure.

Read-only artifact checks on 2026-12-01:

- Checkpoints 3600, 3800 and 4000 pass the project completion gate. Each contains four DCP shards, metadata, four RNG files and `.complete`, totaling 35,547,253,143 bytes.
- Each DCP metadata file loads successfully; all 41,728 indexed storage entries are within existing shard bounds. State groups include roles, optimizers, schedulers, dataloader and callbacks. This does not substitute for full tensor finiteness checks or an actual restore.
- The run contains 160 validation MP4s, with no empty files. All eight final-step videos were fully decoded: 77 frames, 832×448, 16 FPS. Mid-frame inspection shows recognizable scenes, not blank/noise-only output; no formal quality or temporal-consistency evaluation was performed.
- No standalone student export or fresh-process inference was performed in this inspection. Do not rerun 4000 steps merely because teardown returned an error; retain the final checkpoint for export/restore validation.

Private evidence is in ignored `runs/dmd-postmortem/`: `artifact-audit.json` records log/config hashes and audit source revisions; `audit.log` contains structural/video checks; `final-validation-contact-sheet.jpg` contains the eight final mid-frames. Original logs and checkpoints remain unchanged. Tracker handling still needs a separately validated correction before another training run.
