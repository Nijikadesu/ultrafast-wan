"""Formulation-only real Wan training profile; no performance verdict.

Preserves per-rank workload. Single-rank results do not validate four-rank
communication or the formal global batch. Outputs must be new.
"""
import argparse
import functools
import hashlib
import json
import math
import time
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--mode', choices=('profile', 'screen', 'numeric'), default='profile')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--window', type=int, default=5)
    parser.add_argument('--windows', type=int, default=2)
    parser.add_argument('--deterministic-attention', action='store_true', help='diagnostic stand-in only; never compare timing with default attention')
    parser.add_argument('--checkpoint-every', type=int, default=1, help='development recompute experiment only')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.mode == 'screen':
        args.steps = args.warmup + args.window * args.windows
        if min(args.warmup, args.window, args.windows) < 1 or args.window % 5:
            parser.error('Positive windows must cover complete five-step DMD cycles')
    if args.steps < 5:
        parser.error('At least five outer steps are needed to cover both DMD phases')
    print('Development profile: one GPU, original per-rank batch/precision/shape; no eval/checkpoint events.')
    if not args.execute:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    cfg['training']['distributed'].update(num_gpus=1, hsdp_shard_dim=1, hsdp_replicate_dim=1)
    cfg['training']['tracker'].update(project_name='', run_name='', trackers=['none'])
    cfg['training']['checkpoint'].update(output_dir=str(args.output.resolve()), resume_from_checkpoint='')
    cfg['callbacks'].pop('validation', None)
    config_path = args.output / 'config.json'
    config_path.write_text(json.dumps(cfg, indent=2)+'\n')
    (args.output/'manifest.json').write_text(json.dumps({
        'original_config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope': 'development profile, not RBA PASS or target four-rank timing',
        'target_world_size': 4, 'local_world_size': 1, 'per_rank_batch': 1,
        'steps': args.steps, 'mode': args.mode, 'eval_checkpoint_events': False, 'deterministic_attention': args.deterministic_attention, 'checkpoint_every': args.checkpoint_every,
    }, indent=2)+'\n')
    import torch
    import torch.distributed as dist
    if args.deterministic_attention:
        import flash_attn_interface as fa3
        def force_deterministic(function):
            @functools.wraps(function)
            def call(*a, **kw):
                kw['deterministic'] = True  # Upstream varlen explicitly passes False.
                return function(*a, **kw)
            return call
        fa3.flash_attn_func = force_deterministic(fa3.flash_attn_func)
        fa3.flash_attn_varlen_func = force_deterministic(fa3.flash_attn_varlen_func)
    if args.checkpoint_every < 1:
        raise ValueError('checkpoint-every must be positive')
    if args.checkpoint_every != 1:
        import fastvideo.train.models.wan.wan as wan_module
        original_ac = wan_module.apply_activation_checkpointing
        def partial_ac(module, checkpointing_type='full', **kwargs):
            if checkpointing_type != 'full':
                raise ValueError('Partial checkpoint experiment requires original full policy')
            return original_ac(module, checkpointing_type='block_skip', n_layer=args.checkpoint_every)
        wan_module.apply_activation_checkpointing = partial_ac
    from fastvideo.distributed import maybe_init_distributed_environment_and_model_parallel
    from fastvideo.train.utils.config import load_run_config
    from fastvideo.train.utils.builder import build_from_config
    from fastvideo.train import Trainer
    from fastvideo.training.training_utils import canonical_param_name
    torch.set_num_threads(1)
    (args.output/'runtime.json').write_text(json.dumps({'torch': torch.__version__, 'cpu_threads': torch.get_num_threads(), 'gpu': torch.cuda.get_device_name(0)})+'\n')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    maybe_init_distributed_environment_and_model_parallel(1, 1)
    parsed = load_run_config(str(config_path))
    tc, method, dataloader, _ = build_from_config(parsed)
    trainer = Trainer(tc, config=parsed.resolved_config(), callback_configs=parsed.callbacks)
    metrics_log = []
    original_log = trainer.tracker.log
    def checked_log(metrics, step):
        values = {k: float(v) for k, v in metrics.items()}
        if not all(math.isfinite(v) for v in values.values()):
            raise RuntimeError(f"Non-finite training metrics at step {step}")
        metrics_log.append({"step": step, "metrics": values})
        return original_log(metrics, step)
    trainer.tracker.log = checked_log
    def annotate(obj, name, label):
        original = getattr(obj, name)
        @functools.wraps(original)
        def wrapped(*a, **kw):
            with torch.profiler.record_function(label):
                return original(*a, **kw)
        setattr(obj, name, wrapped)
    if args.mode == 'profile':
        for name in ('single_train_step', 'backward', 'optimizers_schedulers_step', 'optimizers_zero_grad'):
            annotate(method, name, 'wan/'+name)
        for name in ('on_before_optimizer_step', 'on_training_step_end'):
            annotate(trainer.callbacks, name, 'wan/'+name)
    # Capture the final two steps, including the scheduled student update at step 5.
    schedule = torch.profiler.schedule(wait=3, warmup=1, active=args.steps-4, repeat=1)
    def trace_ready(prof):
        prof.export_chrome_trace(str(args.output/'trace.json'))
        (args.output/'operators.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=50))
        rows = [{'name': e.key, 'count': e.count, 'cpu_total_us': e.cpu_time_total,
                 'device_total_us': e.device_time_total, 'self_device_us': e.self_device_time_total}
                for e in prof.key_averages()]
        (args.output/'operators.json').write_text(json.dumps(rows, indent=2)+'\n')
    original = trainer.callbacks.on_training_step_end
    def drain_ema():
        ema = trainer.callbacks._callbacks['ema'].student_ema
        if hasattr(ema, 'flush'):
            ema.flush()
    def tensor_hash(t):
        if hasattr(t, 'to_local'):
            t = t.to_local()
        t = t.detach().cpu().contiguous()
        return {'shape': list(t.shape), 'dtype': str(t.dtype),
                'sha256': hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    numerical = {}
    if args.mode == 'numeric':
        before_opt = trainer.callbacks.on_before_optimizer_step
        def capture_grad(*a, **kw):
            result = before_opt(*a, **kw)
            if kw['iteration'] == args.steps:
                numerical['gradients'] = {role: {canonical_param_name(n): tensor_hash(p.grad) for n,p in getattr(method,role).transformer.named_parameters() if p.grad is not None} for role in ('student','critic')}
            return result
        trainer.callbacks.on_before_optimizer_step = capture_grad
    windows = []
    if args.mode == 'screen':
        boundary = None
        def end_step(*a, **kw):
            nonlocal boundary
            result = original(*a, **kw)
            step = kw['iteration']
            if step >= args.warmup and (step-args.warmup) % args.window == 0:
                drain_ema()
                torch.cuda.synchronize()
                now = time.perf_counter()
                if boundary is not None:
                    windows.append({'first_step': step-args.window+1, 'last_step': step,
                                    'seconds': now-boundary, 'seconds_per_outer': (now-boundary)/args.window})
                boundary = now
            return result
        trainer.callbacks.on_training_step_end = end_step
        trainer.run(method, dataloader=dataloader, max_steps=args.steps, checkpoint_manager=None)
        (args.output/'screen.json').write_text(json.dumps({'scope': 'short development screen, not official RBA PASS',
            'warmup': args.warmup, 'window_steps': args.window, 'windows': windows, 'profiler': False}, indent=2)+'\n')
    elif args.mode == 'numeric':
        trainer.run(method, dataloader=dataloader, max_steps=args.steps, checkpoint_manager=None)
        drain_ema()
        numerical['parameters'] = {role: {canonical_param_name(n): tensor_hash(p) for n,p in getattr(method,role).transformer.named_parameters()} for role in ('student','critic')}
        numerical['ema'] = {n:tensor_hash(v) for n,v in trainer.callbacks._callbacks['ema'].student_ema.state_dict().items()}
        numerical['optimizers'] = {role: [{str(k):tensor_hash(v) if isinstance(v,torch.Tensor) else v for k,v in state.items()} for state in getattr(method, '_'+role+'_optimizer').state.values()] for role in ('student','critic')}
        numerical['cpu_rng'] = tensor_hash(torch.get_rng_state())
        numerical['cuda_rng'] = tensor_hash(torch.cuda.get_rng_state())
        (args.output/'numerical.json').write_text(json.dumps(numerical,indent=2)+'\n')
    else:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                    schedule=schedule, on_trace_ready=trace_ready) as prof:
            def end_step(*a, **kw):
                result = original(*a, **kw)
                prof.step()
                return result
            trainer.callbacks.on_training_step_end = end_step
            trainer.run(method, dataloader=dataloader, max_steps=args.steps, checkpoint_manager=None)
    torch.cuda.synchronize()
    (args.output/'metrics.json').write_text(json.dumps(metrics_log, indent=2)+'\n')
    ema = trainer.callbacks._callbacks['ema'].student_ema
    ema_diagnostics = {key: getattr(ema, key, None) for key in ('fast_updates', 'fallback_updates', 'live_verification_passed', 'pinned_bytes', 'async_updates')}
    (args.output/'completion.json').write_text(json.dumps({'status': args.mode+'_completed', 'steps': args.steps,
         'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'torch': torch.__version__, 'ema': ema_diagnostics, 'finite_metrics': True})+'\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
