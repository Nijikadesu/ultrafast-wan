"""Separate numerical VAE screen; frozen output-error gates and exact latents."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]

def digest_tensor(tensor):
    import torch
    t = tensor.detach().cpu().contiguous()
    return {'shape': list(t.shape), 'dtype': str(t.dtype),
            'sha256': hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()}

def write(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def quality_metrics(output, reference):
    import torch
    import torch.nn.functional as F
    assert output.shape == reference.shape and output.shape == (1,3,77,448,832)
    finite = bool(torch.isfinite(output).all())
    error = output-reference
    frame_mse = error.square().mean(dim=(0,1,3,4))
    mse = frame_mse.mean().item()
    import math
    psnr = lambda value: -10*math.log10(max(value,1e-30))
    temporal = (error[:,:,1:]-error[:,:,:-1]).square().mean().sqrt().item()
    x = F.avg_pool2d(output[0].permute(1,0,2,3),4)
    y = F.avg_pool2d(reference[0].permute(1,0,2,3),4)
    pool = lambda v:F.avg_pool2d(v,7,stride=1)
    mx,my=pool(x),pool(y)
    vx,vy=pool(x*x)-mx*mx,pool(y*y)-my*my
    cov=pool(x*y)-mx*my
    ssim=((2*mx*my+.01**2)*(2*cov+.03**2)/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))).mean().item()
    return dict(finite=finite,raw_psnr_db=psnr(mse),worst_frame_psnr_db=psnr(frame_mse.max().item()),
                pooled_ssim=ssim,temporal_error_rmse=temporal,max_abs_error=error.abs().max().item())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--rounds', type=int, choices=range(1, 4), default=1)
    p.add_argument('--variant', choices=['baseline','vae-rms'], default='baseline')
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--raw-reference', type=Path, required=True)
    a = p.parse_args()
    protocol = json.loads(a.protocol.read_text())
    cfg = json.loads(a.config.read_text())
    prompts = (ROOT/'data/prompts/smoke_train.txt').read_text().splitlines()[:3]
    assert len(prompts) == 3 and all(prompts)
    print('Plan: one process, warm new-prompt screen, exact latents and frozen numeric quality gates against original baseline.', flush=True)
    if not a.execute:
        return
    a.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    import torch
    from fastvideo import VideoGenerator
    import fastvideo.envs as envs
    torch.set_num_threads(1)
    envs.FASTVIDEO_STAGE_LOGGING.set(False)
    write(a.output/'config.json', cfg)
    write(a.output/'inputs.json', {'prompts': prompts, 'seed': 2026, 'scope': 'development smoke, not quality benchmark', 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    load_start = time.perf_counter()
    generator = VideoGenerator.from_config(cfg['generator'])
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-load_start
    executor = generator.executor
    pipeline = executor.driver_worker.worker.pipeline
    sys.path.insert(0,str(ROOT/'src'))
    patch = None
    if a.variant == 'vae-rms':
        from ultrafast_wan.inference_vae_rms import VAEFullRMSFusion
        patch = VAEFullRMSFusion(pipeline.modules['vae'])
    activation_patch = None
    if a.variant == 'vae-rms':
        from ultrafast_wan.inference_vae_activation_layout import VAEActivationLayoutFusion
        activation_patch = VAEActivationLayoutFusion(pipeline.modules['vae'])
    residual_patch = None
    if a.variant == 'vae-rms':
        from ultrafast_wan.inference_residual import InferenceResidualFusion
        residual_patch = InferenceResidualFusion(pipeline.modules['transformer'])
    original = executor.execute_forward
    captured = {}
    def forward(*args, **kwargs):
        result = original(*args, **kwargs)
        captured['output'] = result.output
        captured['latents'] = result.latents
        return result
    executor.execute_forward = forward
    requests = [('first', cfg['request']['prompt'])] + [(f'warm-{i}', prompt) for _ in range(a.rounds) for i,prompt in enumerate(prompts)] + [('repeat-first', cfg['request']['prompt'])]
    results = []
    try:
        for request_index,(name,prompt) in enumerate(requests):
            req = copy.deepcopy(cfg['request']); req['prompt'] = prompt; req['sampling']['seed'] = 2026
            req['output']['output_path'] = str(a.output/(str(request_index)+'-'+name+'.mp4'))
            captured.clear(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter(); result = generator.generate(req); torch.cuda.synchronize(); elapsed = time.perf_counter()-t
            row = {'name': name, 'prompt': prompt, 'request_wall_seconds': elapsed, 'framework_seconds': result.generation_time, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'profiled': name=='profile', 'stages': result.logging_info.stages if result.logging_info else {}}
            # Verification work lies outside request timing; retain full float-output and latent hashes.
            row['output'] = digest_tensor(captured['output']); row['latents'] = digest_tensor(captured['latents'])
            import av
            h = hashlib.sha256()
            with av.open(req['output']['output_path']) as container:
                count = 0
                for frame in container.decode(video=0):
                    pixels = frame.to_ndarray(format='rgb24'); h.update(pixels.tobytes()); count += 1
            assert count == 77 and pixels.shape == (448,832,3)
            row['decoded_rgb_sha256'] = h.hexdigest(); row['decoded_frames'] = count
            if patch is not None: row['candidate'] = patch.diagnostics()
            if activation_patch is not None: row['candidate'] = activation_patch.diagnostics()
            if residual_patch is not None:
                row['residual_candidate'] = residual_patch.diagnostics()
                expected_calls = (request_index + 1) * 4 * len(residual_patch.originals)
                if residual_patch.calls != expected_calls or residual_patch.fallbacks:
                    write(a.output/'inactive-candidate.json', row)
                    raise RuntimeError('Residual candidate did not cover the full frozen workload')
            reference = json.loads(a.reference.read_text())['results']
            ref = next(x for x in reference if x['name']==name)
            assert row['latents'] == ref['latents'], 'Denoising latent changed'
            raw = captured['output'].detach().float().cpu().contiguous()
            raw_path = a.raw_reference/(name+'.pt')
            if a.variant == 'baseline':
                row['exact_reference'] = {key: row[key]==ref[key] for key in ['output','latents','decoded_rgb_sha256']}
                assert all(row['exact_reference'].values()), 'Baseline is not original exact output'
                a.raw_reference.mkdir(parents=True, exist_ok=True)
                if raw_path.exists():
                    assert torch.equal(raw, torch.load(raw_path, weights_only=True))
                else:
                    torch.save(raw,raw_path)
            else:
                reference_raw = torch.load(raw_path, weights_only=True)
                row['quality'] = quality_metrics(raw, reference_raw)
                g = protocol['gates']; q = row['quality']
                row['quality_pass'] = (q['finite'] and q['raw_psnr_db'] >= g['raw_psnr_db_min']
                    and q['worst_frame_psnr_db'] >= g['worst_frame_psnr_db_min']
                    and q['pooled_ssim'] >= g['pooled_ssim_min']
                    and q['temporal_error_rmse'] <= g['temporal_error_rmse_max'])
                if not row['quality_pass']:
                    write(a.output/'quality-failure.json', row)
                    raise RuntimeError('Frozen numeric quality screen failed')
                torch.save(raw, a.output/(name+'.pt')) if request_index < 4 else None
                del reference_raw
            del raw
            results.append(row); write(a.output/'results.json', {'load_seconds':load_seconds, 'startup_to_loaded_seconds':load_start-start+load_seconds, 'results':results})
            print('DONE',name,elapsed,flush=True)
        assert results[0]['output']==results[-1]['output'] and results[0]['latents']==results[-1]['latents'], 'Repeated baseline differs'
        write(a.output/'completion.json',{'status':'screen_complete','variant':a.variant,'requests':len(results),'baseline_repeat_exact':True,'worker_total_seconds':time.perf_counter()-start,'candidate':activation_patch.diagnostics() if activation_patch is not None else None, 'protocol_sha256':hashlib.sha256(a.protocol.read_bytes()).hexdigest()})
    finally:
        if residual_patch is not None: residual_patch.close()
        if activation_patch is not None: activation_patch.close()
        if patch is not None: patch.close()
        generator.shutdown()

if __name__ == '__main__':
    main()
