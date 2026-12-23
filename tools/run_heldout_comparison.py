"""Sequential, protected four-student inference comparison; dry-run by default."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--output', type=Path, default=ROOT/'runs/heldout-eval-v2')
    a = p.parse_args()
    plan = [(s, v) for s in (1, 2, 4, 10) for v in ('baseline', 'optimized')]
    print(json.dumps({'output': str(a.output), 'order': plan, 'videos': 512,
                      'quality': 'optimized videos only', 'execute': a.execute}), flush=True)
    if not a.execute:
        return
    a.output.mkdir(parents=True, exist_ok=False)
    files = ['tools/evaluate_ablation.py', 'configs/infer/heldout_ablation.json',
             'configs/formal_data.lock.json', 'configs/upstreams.lock.json',
             'data/protocol/formal-v1/final-test.jsonl',
             *[f'src/ultrafast_wan/{n}.py' for n in ('inference_vae_rms', 'inference_vae_activation_layout', 'inference_residual')]]
    protocol = {'version': 2, 'steps': [1,2,4,10], 'checkpoint_iteration': 4000,
                'role': 'student', 'ema': False, 'seeds': [2026,2027], 'prompts': 32,
                'order': plan, 'warmup': 'one fixed development prompt per process, excluded',
                'timing': 'synchronized generate including text encoder, DiT, VAE and MP4; exclude load and scoring',
                'quality': {'variants': ['optimized'], 'frames': '16 equally spaced indices including endpoints',
                            'clip': 'ViT-B/32 normalized cosine; first 77 tokens',
                            'musiq': 'SPAQ, resize longer edge to 512, bilinear antialias=False; mean raw score /100',
                            'temporal': 'adjacent sampled CLIP cosine, descriptive only; static video can score highly',
                            'diagnostics': ['all-frame Laplacian variance', 'all-frame adjacent RGB L1'],
                            'uncertainty': '2000 bootstrap resamples of 32 prompt means, keep both seeds, seed2026'},
                'limitations': 'prompt-only set: no real-reference PSNR/FID/FVD; custom sampled metrics are not official VBench total',
                'sha256': {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}}
    (a.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_DATASETS_OFFLINE='1', WANDB_MODE='disabled', FASTVIDEO_ATTENTION_BACKEND='FLASH_ATTN',
               FASTVIDEO_FA4='0', OMP_NUM_THREADS='1')
    commands = []
    for steps, variant in plan:
        for f, h in protocol['sha256'].items():
            assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest() == h, f
        folder = a.output/variant
        folder.mkdir(exist_ok=True)
        cmd = [sys.executable, str(ROOT/'tools/evaluate_ablation.py'), '--steps', str(steps),
               '--variant', variant, '--output-root', str(folder), '--execute']
        commands.append(cmd)
        (a.output/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        print('START', steps, variant, flush=True)
        with (a.output/f'{steps}-{variant}.log').open('w') as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print('COMPLETE', steps, variant, flush=True)
    (a.output/'generation-complete.json').write_text(json.dumps({'videos':512,'status':'completed'})+'\n')

if __name__ == '__main__':
    main()
