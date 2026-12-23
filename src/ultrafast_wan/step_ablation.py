"""Two/four-rank, independent DMD step ablations. Dry-run unless --execute."""
import argparse
import copy
import hashlib
import json
import math
import os
import signal
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from ultrafast_wan.day1 import RECIPE, require_verified_teacher_receipt
from ultrafast_wan.source_checks import verify_source
from ultrafast_wan.training import MERGE, run_logged, validate_data

SCHEDULES = {1: [1000], 2: [1000, 500], 10: list(range(1000, 0, -100))}


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def local_path(value):
    path = (ROOT / value).resolve()
    if ROOT not in path.parents:
        raise ValueError('Run paths must be inside the project')
    return path


def overlay_for(base, steps, iterations, num_gpus=2):
    cfg = copy.deepcopy(base)
    cfg['method']['dmd_denoising_steps'] = SCHEDULES[steps]
    cfg['training']['distributed'].update(num_gpus=num_gpus, hsdp_shard_dim=num_gpus)
    cfg['training']['loop'].update(max_train_steps=iterations, gradient_accumulation_steps=4 // num_gpus)
    if num_gpus == 4:
        # The parser restores empty project_name to 'fastvideo'; an explicit
        # 'none' tracker survives parsing and prevents implicit W&B selection.
        cfg['training']['tracker']['trackers'] = ['none']
    cfg['callbacks']['validation'].update(sampling_steps=[steps], sampling_timesteps=SCHEDULES[steps])
    return cfg


def checkpoint(path, steps, num_gpus=2):
    iteration = int(path.name.split('-')[-1])
    rng_names = {f'rng_state_rank{i}.pt' for i in range(num_gpus)}
    required = ['metadata.json', 'dcp/.metadata', '.complete', *sorted(rng_names)]
    if any(not (path / name).is_file() or not (path / name).stat().st_size for name in required):
        raise ValueError('Incomplete training checkpoint')
    metadata = json.loads((path / 'metadata.json').read_text())
    if metadata.get('step') != iteration or metadata.get('weights_only', False):
        raise ValueError('Need full optimizer/RNG training state at the expected step')
    if (path / '.complete').read_text() != 'complete\n':
        raise ValueError('Incomplete checkpoint marker')
    if {p.name for p in path.glob('rng_state_rank*.pt')} != rng_names:
        raise ValueError('Resume requires the configured number of rank RNG states')
    shards = list((path / 'dcp').glob('*.distcp'))
    if not shards or any(p.stat().st_size == 0 for p in shards):
        raise ValueError('Empty DCP checkpoint')
    cfg = json.loads((path / 'metadata.json').read_text())['config']
    if (cfg['method']['dmd_denoising_steps'] != SCHEDULES[steps]
            or int(cfg['training']['distributed']['num_gpus']) != num_gpus
            or int(cfg['training']['loop']['gradient_accumulation_steps']) != 4 // num_gpus):
        raise ValueError('Checkpoint belongs to a different ablation')
    return iteration


PREFLIGHT = r'''
import datetime,torch,torch.distributed as dist
from pathlib import Path
import os
rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);torch.cuda.set_device(rank)
assert torch.cuda.device_count()==world, 'Expose exactly the requested GPUs with CUDA_VISIBLE_DEVICES'
assert all('H100' in torch.cuda.get_device_name(i) and torch.cuda.get_device_properties(i).total_memory>=70*2**30 for i in range(world))
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=90))
x=torch.tensor([rank+1.],device='cuda');dist.all_reduce(x);torch.cuda.synchronize();assert x.item()==world*(world+1)/2
print('NCCL all-reduce passed; rank',rank,flush=True)
dist.destroy_process_group()
'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', default='runs/step-ablation-v1')
    parser.add_argument('--order', nargs='+', type=int, choices=SCHEDULES, default=[1, 2, 10])
    parser.add_argument('--num-gpus', type=int, choices=[2, 4], default=2)
    parser.add_argument('--iterations', type=int, default=4000)
    parser.add_argument('--resume', action='store_true', help='Resume each incomplete run from its latest complete same-rank-count checkpoint')
    parser.add_argument('--max-hours', type=float, default=36, help='Wall-time cap for this queue invocation, including all selected runs')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if args.iterations < 1 or not math.isfinite(args.max_hours) or args.max_hours <= 0 or len(set(args.order)) != len(args.order):
        parser.error('Need positive iterations/hours and distinct step counts')
    root = local_path(args.run_root)
    base = json.loads((ROOT / 'configs/train/formal_dmd2.json').read_text())
    overlays = {n: overlay_for(base, n, args.iterations, args.num_gpus) for n in args.order}
    print(json.dumps({'mode': 'execute' if args.execute else 'dry-run', 'run_root': str(root),
        'order': args.order, 'outer_iterations_each': args.iterations, 'num_gpus': args.num_gpus,
        'batch_per_rank': 1, 'gradient_accumulation': 4 // args.num_gpus, 'effective_batch': 4,
        'schedules': {n: SCHEDULES[n] for n in args.order}, 'resume': args.resume,
        'max_hours_this_invocation': args.max_hours, 'initialization': 'independent original Wan weights',
        'note': 'Training only; no export, test evaluation or GPU work during dry-run'}, indent=2), flush=True)
    if not args.execute:
        return
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def interrupted(signum, frame):
            raise KeyboardInterrupt('Queue interrupted; stopping its own torchrun process group')
        signal.signal(signal.SIGTERM, interrupted)
        execute(args, root, overlays)


def execute(args, root, overlays):
    python = os.environ['UF_PYTHON']
    upstream = ROOT / 'third_party/FastVideo'
    repositories = json.loads((ROOT / 'configs/upstreams.lock.json').read_text())['repositories']
    source = verify_source(ROOT, upstream, next(r for r in repositories if r['name'] == 'FastVideo'))
    model = ROOT / 'artifacts/models/Wan2.1-T2V-1.3B-Diffusers'
    require_verified_teacher_receipt(model, ROOT / 'configs/wan_converted_assets.json', converted=True)
    data = ROOT / 'artifacts/data/formal-v1/train'
    validation = ROOT / 'data/protocol/formal-v1/dev_validation.json'
    receipt = json.loads((data / 'embeddings-receipt.json').read_text())
    validate_data(ROOT, {'dataset_version': 'formal-v1', 'dataset_manifest': receipt['dataset_manifest']}, data / 'embeddings-receipt.json')
    env = dict(os.environ, OMP_NUM_THREADS='1', FASTVIDEO_ATTENTION_BACKEND='FLASH_ATTN',
               FASTVIDEO_FA4='0', WANDB_MODE='disabled', WANDB_DISABLED='true',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    env['UF_ABLATION_NUM_GPUS'] = str(args.num_gpus)
    begun = time.monotonic()
    def remaining():
        seconds = args.max_hours * 3600 - (time.monotonic() - begun)
        if seconds <= 0:
            raise TimeoutError('Queue invocation budget exhausted')
        return seconds
    for steps in overlays:
        if (root / ('steps-' + str(steps))).exists() and not args.resume:
            raise ValueError('Existing output protected; use a new root or explicit --resume')
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + str(os.getpid())
    preflight = root / ('preflight-' + stamp + '.py')
    preflight.write_text(PREFLIGHT)
    idle_check = """import os,pynvml as nv
nv.nvmlInit()
selected=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
count=int(os.environ['UF_ABLATION_NUM_GPUS'])
assert len(selected)==count and len(set(selected))==count, 'Set CUDA_VISIBLE_DEVICES to the requested distinct allocated GPUs'
for value in selected:
 h=nv.nvmlDeviceGetHandleByIndex(int(value)) if value.isdigit() else nv.nvmlDeviceGetHandleByUUID(value)
 assert not nv.nvmlDeviceGetComputeRunningProcesses(h), 'Allocated GPU busy; preserve other jobs'
nv.nvmlShutdown()
print('All selected GPUs idle',flush=True)
"""
    if run_logged([python, '-c', idle_check], ROOT, env, root / ('idle-' + stamp + '.log'), min(60, remaining())):
        raise RuntimeError('Select the requested idle allocated GPUs before starting')
    launch = [python, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={args.num_gpus}']
    if run_logged(launch + [str(preflight)], ROOT, env, root / ('preflight-' + stamp + '.log'), min(180, remaining())):
        raise RuntimeError('GPU/NCCL preflight failed')
    bindings = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [ROOT / 'configs/upstreams.lock.json', ROOT / 'configs/formal_data.lock.json',
         ROOT / 'configs/wan_converted_assets.json', data / 'embeddings-receipt.json', validation,
         upstream / RECIPE, Path(__file__)]}
    for steps, overlay in overlays.items():
        run = root / ('steps-' + str(steps))
        spec = {'overlay': overlay, 'inputs_sha256': bindings, 'source': source}
        resume = None
        if run.exists():
            if not args.resume:
                raise ValueError('Existing output protected; use a new root or explicit --resume')
            if json.loads((run / 'ablation-spec.json').read_text()) != spec:
                raise ValueError('Frozen run specification changed; use a new run root')
            checkpoints = sorted(run.glob('checkpoint-[0-9]*'), key=lambda p: int(p.name.split('-')[-1]))
            if checkpoints:
                resume = checkpoints[-1]
                at = checkpoint(resume, steps, args.num_gpus)
                if at == args.iterations:
                    print('Already complete:', run, flush=True)
                    continue
                if at > args.iterations:
                    raise ValueError('Checkpoint exceeds requested target')
            elif (run / 'attempts').exists():
                raise ValueError('No checkpoint to resume; use a new run root to restart this model')
        else:
            run.mkdir()
            write(run / 'ablation-spec.json', spec)
        attempt = run / 'attempts' / stamp
        attempt.mkdir(parents=True, exist_ok=False)
        write(attempt / 'overlay.json', overlay)
        env['WANDB_DIR'] = str(run / 'wandb')
        context = dict(model=str(model), data=str(data), steps=args.iterations, run=str(run),
                       resume=str(resume) if resume else '', run_name=run.name, validation=str(validation))
        runtime = attempt / 'runtime.json'
        merge = [python, '-c', MERGE, str(upstream / RECIPE), str(attempt / 'overlay.json'), json.dumps(context), str(runtime)]
        command = launch + [str(upstream / 'fastvideo/train/entrypoint/train.py'), '--config', str(runtime)]
        record = {'status': 'running', 'command': command, 'started_unix': time.time(), 'resume': context['resume']}
        write(attempt / 'receipt.json', record)
        try:
            if run_logged(merge, upstream, env, attempt / 'merge.log', min(180, remaining())):
                raise RuntimeError('Runtime merge failed')
            code = run_logged(command, upstream, env, attempt / 'train.log', remaining())
            record['returncode'] = code
            if code:
                raise RuntimeError('Training failed; inspect train.log; queue stopped')
            checkpoint(run / ('checkpoint-' + str(args.iterations)), steps, args.num_gpus)
            record['status'] = 'completed'
        except BaseException as exc:
            record.update(status='failed', error=str(exc))
            raise
        finally:
            record['ended_unix'] = time.time()
            record['allocated_gpu_hours'] = args.num_gpus * (record['ended_unix'] - record['started_unix']) / 3600
            write(attempt / 'receipt.json', record)
    write(root / 'checkpoints.json', {'status': 'completed', 'iterations': args.iterations,
        'checkpoints': {str(n): str(root / ('steps-' + str(n)) / ('checkpoint-' + str(args.iterations))) for n in overlays}})


if __name__ == '__main__':
    main()
