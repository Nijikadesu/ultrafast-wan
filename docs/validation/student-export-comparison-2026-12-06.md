# Student export and independent inference validation

This inspection uses the existing `checkpoint-4000` from `wan-dmd2-20261130T195319Z-1`. The training process had failed during tracker finalization after its last checkpoint and validation; its DCP files remain the export source.

The previous CPU export was interrupted and had no final safetensors index or completion receipt. That directory was preserved locally with a `-partial-20261201` suffix. A new export at `artifacts/models/wan-dmd2-step4000-student/` contains the non-EMA student weights. It has 825 FP32 tensors (5,675,987,200 payload bytes) in 21 standard Diffusers safetensors shards. All tensors are finite, all differ from their teacher initialization, and each serialized tensor was checked against its assembled DCP value. Auxiliary tokenizer, text encoder, VAE and scheduler components reuse the original local assets; no weights were downloaded or teacher reconversion performed.

The CPU extractor reads only the student role, validates full nonoverlapping DCP chunk coverage, and uses the exact pinned FastVideo Wan parameter mapping. Full independent Diffusers loading and a second equality check using PyTorch's official DCP reader are recorded separately under `runs/student-export-4000/`.

The comparison protocol uses one allocated H100, one fixed sailboat prompt and seed 2026, 77 frames at 832×448 and 16 FPS. Both use FA3, BF16 DiT compute, FP32 text encoder/VAE settings, BF16 VAE decoding, and no compile/offload. Student uses WanDMDPipeline, four steps, CFG1, shift8; teacher uses WanPipeline, 50 steps, CFG3, shift3. Each sample runs in a fresh CLI process, with three samples per model and alternating execution order. Process wall time includes startup/loading; framework request latency is reported separately. Device-used memory is sampled every 0.5 seconds and is not a PyTorch allocated-memory peak. This is a single-prompt smoke comparison, not a formal quality benchmark or steady-state service benchmark.

Private commands, input hashes, software versions, raw logs and results are kept under `runs/student-export-4000/` and `runs/student-teacher-comparison-20261206-r2/`. GPU measurements are reported only after successful generation and full video decoding.

Full CPU validation passed: standard Diffusers loading reported no missing, unexpected or mismatched keys and no loading errors; no meta parameters remained. All 825 tensors match PyTorch’s independent official DCP reader bitwise. The CPU receipt retains its historical GPU-pending field; GPU outcomes are recorded separately in the comparison results.

The first GPU launch used a UUID in `CUDA_VISIBLE_DEVICES`, which the pinned FastVideo platform parser rejects. Its failed log is preserved under `runs/student-teacher-comparison-20261206/`. The comparison launcher was corrected to use the selected numeric GPU index; no upstream source was modified.

## Reproduction and evidence

Commands executed from the project root after `source scripts/activate_project.sh`:

```bash
"$UF_PYTHON" runs/student-export-4000/export_cpu_r2.py --execute
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
  "$UF_PYTHON" runs/student-export-4000/verify_full_cpu.py
"$UF_PYTHON" runs/student-export-4000/compare_gpu.py --execute \
  --output runs/student-teacher-comparison-20261206-r2
"$UF_PYTHON" runs/student-export-4000/review_videos.py
```

The comparison output directory must be new. These one-off scripts and generated configurations are local ignored evidence, not published entry points. Each exact child CLI command and configuration hash is retained in `results.json`; `manifest.json` binds the runner, source lock, teacher receipt, student export receipt and CPU verification hashes. Full model file hashes are in `full-cpu-validation.json`.

The engine remains FastVideo `a04639fa976d9f27ea0ff0c3febb9e7643ecbc37`, with the sole locked compatibility patch SHA256 `054dd9099bf4e7973245ebe6f39b65ef89e09c3508d40593591362ff3f4d3c26`. Runtime versions: Torch 2.12.0+cu126, Diffusers 0.43.0, Transformers 5.15.1, Safetensors 0.9.0rc1. Hardware: one NVIDIA H100 80GB HBM3, driver 580.95.05.

First-sample visual inspection uses frames 0, 19, 38, 57 and 76 in `student-teacher-contact-sheet.jpg`. Both depict a yellow sailboat on blue water. The student shows a closer view of the yellow hull; the teacher shows a distant boat with a prominent yellow sail. These are different compositions despite identical prompt and seed. The decoded frame statistics are diagnostic only; no quality score, temporal-quality verdict or parity claim is established by this single prompt.

## Measured results

All six independent CLI processes exited 0. Every video decoded as 77 frames, 832×448, 16 FPS. All three MP4 hashes within each model are identical. GPU validation is recorded separately in `runs/student-export-4000/gpu-validation.json`.

| Metric (median of three) | Student, 4 steps / CFG1 | Teacher, 50 steps / CFG3 |
| --- | ---: | ---: |
| Framework request, including encoding/denoising/decoding/video save | 7.68 s | 67.42 s |
| Fresh CLI process including startup/loading/shutdown | 157.64 s | 217.12 s |
| Sampled device-used memory peak | 35,647 MiB | 35,937 MiB |

Request speedup is **8.78×**; full-process speedup is **1.38×**. Fresh processes may benefit from filesystem caches; this is not a cold-storage or persistent-service measurement. Memory peaks are sampled whole-device usage, not allocator peaks.

| Model | Repeat | Request (s) | Full process (s) | Device peak (MiB) |
| --- | ---: | ---: | ---: | ---: |
| student | 1 | 7.93 | 157.64 | 35647 |
| teacher | 1 | 67.45 | 217.12 | 35937 |
| teacher | 2 | 67.42 | 218.22 | 35937 |
| student | 2 | 7.68 | 158.04 | 35647 |
| student | 3 | 7.68 | 152.44 | 35647 |
| teacher | 3 | 67.35 | 211.73 | 35937 |
