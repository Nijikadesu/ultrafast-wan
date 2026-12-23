"""Bounded real-Wan inference diagnosis; no GPU work without --execute."""
import argparse
import copy
import gzip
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

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    prompts = (ROOT/'data/prompts/smoke_train.txt').read_text().splitlines()[:3]
    assert len(prompts) == 3 and all(prompts)
    print('Plan: load once; first request + 3 new-prompt warm requests + repeated first request; separate synchronized full-pipeline profile.', flush=True)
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
    original = executor.execute_forward
    captured = {}; profile_next = False
    def forward(*args, **kwargs):
        nonlocal profile_next
        if profile_next:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                result = original(*args, **kwargs)
            prof.export_chrome_trace(str(a.output/'trace.json'))
            write(a.output/'operators.json', [{'name': e.key, 'calls': e.count, 'cpu_us': e.cpu_time_total, 'self_device_us': e.self_device_time_total} for e in prof.key_averages()])
            profile_next = False
        else:
            result = original(*args, **kwargs)
        captured['output'] = result.output
        captured['latents'] = result.latents
        return result
    executor.execute_forward = forward
    requests = [('first', cfg['request']['prompt'])] + [(f'warm-{i}', prompt) for i,prompt in enumerate(prompts)] + [('repeat-first', cfg['request']['prompt']), ('profile', prompts[0])]
    results = []
    try:
        for name,prompt in requests:
            req = copy.deepcopy(cfg['request']); req['prompt'] = prompt; req['sampling']['seed'] = 2026
            req['output']['output_path'] = str(a.output/(name+'.mp4'))
            captured.clear(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            if name == 'profile':
                profile_next = True
                envs.FASTVIDEO_STAGE_LOGGING.set(True)
                from fastvideo.pipelines.stages.base import PipelineStage
                call = PipelineStage.__call__
                def annotated(stage, *args, **kwargs):
                    with torch.profiler.record_function('wan/'+type(stage).__name__):
                        return call(stage, *args, **kwargs)
                PipelineStage.__call__ = annotated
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
            results.append(row); write(a.output/'results.json', {'load_seconds':load_seconds, 'startup_to_loaded_seconds':load_start-start+load_seconds, 'results':results})
            print('DONE',name,elapsed,flush=True)
        assert results[0]['output']==results[4]['output'] and results[0]['latents']==results[4]['latents'], 'Repeated baseline differs'
        trace = a.output/'trace.json'; raw_hash=hashlib.sha256(trace.read_bytes()).hexdigest()
        with trace.open('rb') as source,gzip.open(a.output/'trace.json.gz','xb',compresslevel=1) as target:
            for block in iter(lambda:source.read(8*1024*1024),b''):target.write(block)
        with gzip.open(a.output/'trace.json.gz','rb') as source:
            h=hashlib.sha256()
            for block in iter(lambda:source.read(8*1024*1024),b''):h.update(block)
        assert h.hexdigest()==raw_hash
        write(a.output/'trace-receipt.json',{'raw_sha256':raw_hash,'raw_bytes':trace.stat().st_size,'roundtrip_exact':True})
        trace.unlink()
        write(a.output/'completion.json',{'status':'profile_complete','requests':len(results),'baseline_repeat_exact':True,'worker_total_seconds':time.perf_counter()-start})
    finally:
        generator.shutdown()

if __name__ == '__main__':
    main()
