"""Frozen held-out inference for one non-EMA student. Dry-run by default."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODELS = {1: 'wan-dmd2-1step-4000-student', 2: 'wan-dmd2-2step-4000-student', 4: 'wan-dmd2-step4000-student', 10: 'wan-dmd2-10step-4000-student'}
SCHEDULES = {1: [1000], 2: [1000, 500], 4: [1000, 750, 500, 250], 10: list(range(1000, 0, -100))}


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, choices=MODELS, required=True)
    parser.add_argument('--variant', choices=['baseline', 'optimized'], default='baseline')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'runs/heldout-eval-v1')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    records_path = ROOT / 'data/protocol/formal-v1/final-test.jsonl'
    lock = json.loads((ROOT / 'configs/formal_data.lock.json').read_text())
    assert hashlib.sha256(records_path.read_bytes()).hexdigest() == lock['splits']['final-test']['records']['sha256']
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    assert len(records) == 32 and lock['evaluation_seeds'] == [2026, 2027]
    cfg = json.loads((ROOT / 'configs/infer/heldout_ablation.json').read_text())
    cfg['generator']['model_path'] = str(ROOT / 'artifacts/models' / MODELS[args.steps])
    cfg['generator']['pipeline']['experimental']['dmd_denoising_steps'] = SCHEDULES[args.steps]
    cfg['request']['sampling']['num_inference_steps'] = args.steps
    out = args.output_root / f'steps-{args.steps}'
    print(f'{args.steps} steps: 32 held-out prompts x 2 seeds; output {out}', flush=True)
    if not args.execute:
        return
    assert not out.exists(), 'Existing evaluation output protected'
    import pynvml as nv
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(int(os.environ.get('CUDA_VISIBLE_DEVICES', '0')))
    assert not nv.nvmlDeviceGetComputeRunningProcesses(handle), 'GPU busy; preserve other jobs'
    hardware = {'name': nv.nvmlDeviceGetName(handle), 'uuid': nv.nvmlDeviceGetUUID(handle), 'driver': nv.nvmlSystemGetDriverVersion()}
    out.mkdir()
    write(out / 'config.json', cfg)
    write(out / 'hardware.json', hardware)
    import torch
    from fastvideo import VideoGenerator
    import fastvideo.envs as envs
    import av
    import cv2
    import numpy as np
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    envs.FASTVIDEO_STAGE_LOGGING.set(False)
    t = time.perf_counter()
    generator = VideoGenerator.from_config(cfg['generator'])
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - t
    patches = []
    if args.variant == 'optimized':
        sys.path.insert(0, str(ROOT / 'src'))
        from ultrafast_wan.inference_vae_rms import VAEFullRMSFusion
        from ultrafast_wan.inference_vae_activation_layout import VAEActivationLayoutFusion
        from ultrafast_wan.inference_residual import InferenceResidualFusion
        modules = generator.executor.driver_worker.worker.pipeline.modules
        patches = [VAEFullRMSFusion(modules['vae']), VAEActivationLayoutFusion(modules['vae']),
                   InferenceResidualFusion(modules['transformer'])]
    write(out / 'implementation.json', {'variant': args.variant,
          'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    rows = []
    try:
        requests = [('warmup', cfg['request']['prompt'], 2026, None)]
        requests += [(f'p{i:02d}-s{seed}', record['prompt'], seed, i)
                     for i, record in enumerate(records) for seed in (2026, 2027)]
        for name, prompt, seed, index in requests:
            req = copy.deepcopy(cfg['request'])
            req['prompt'] = prompt
            req['sampling']['seed'] = seed
            video = out / (name + '.mp4')
            req['output']['output_path'] = str(video)
            import psutil
            allowed_pids = {os.getpid(), *(p.pid for p in psutil.Process().children(recursive=True))}
            assert all(p.pid in allowed_pids for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)), 'External GPU process detected'
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = generator.generate(req)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            # Metrics and full decoding are outside generation timing.
            sharpness, delta = [], []
            previous = None
            count = 0
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                assert (stream.width, stream.height, float(stream.average_rate)) == (832, 448, 16.0)
                for frame in container.decode(video=0):
                    rgb = frame.to_ndarray(format='rgb24')
                    assert rgb.shape == (448, 832, 3)
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                    if previous is not None:
                        delta.append(float(np.abs(rgb.astype(np.float32) - previous).mean() / 255))
                    previous = rgb.astype(np.float32)
                    count += 1
            assert count == 77
            row = {'name': name, 'prompt_index': index, 'seed': seed, 'steps': args.steps,
                   'request_seconds': elapsed, 'framework_seconds': result.generation_time,
                   'torch_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                   'laplacian_variance': float(np.mean(sharpness)), 'temporal_l1': float(np.mean(delta)),
                   'decoded_frames': count, 'video_sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
                   'stages': result.logging_info.stages if result.logging_info else {}}
            row['variant'] = args.variant
            row['fusion'] = [p.diagnostics() for p in patches]
            if patches:
                assert patches[1].fallbacks == 0 and patches[2].fallbacks == 0
                assert patches[2].calls == (len(rows) + 1 + (index is not None)) * args.steps * len(patches[2].originals)
            if index is None:
                write(out / 'warmup.json', row)
            else:
                rows.append(row)
                write(out / 'results.json', {'status': 'running', 'load_seconds': load_seconds, 'results': rows})
            print('DONE', name, f'{elapsed:.3f}s', flush=True)
        write(out / 'results.json', {'status': 'completed', 'load_seconds': load_seconds, 'results': rows})
    finally:
        for patch in reversed(patches):
            patch.close()
        generator.shutdown()
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
