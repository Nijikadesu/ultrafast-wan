"""Independent single-GPU B-C-B timing with telemetry; not a numerical judge."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]


def write(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.'+path.name+'-', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--window', type=int, default=35)
    parser.add_argument('--windows', type=int, default=3)
    parser.add_argument('--candidate-checkpoint-every', type=int, default=1)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if min(args.warmup, args.window, args.windows, args.candidate_checkpoint_every) < 1 or args.window % 5:
        parser.error('Positive windows must cover complete five-step DMD cycles')
    print(f'Plan: independent baseline-candidate-baseline, {args.warmup}+{args.windows}x{args.window} outer iterations each; no checkpoint/validation events.', flush=True)
    if not args.execute:
        return
    if args.output.exists():
        parser.error('Output exists; use a fresh evidence directory')
    configs = [args.baseline.resolve(), args.candidate.resolve()]
    for path in configs:
        json.loads(path.read_text())
    import pynvml as nv
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(args.gpu)
    uuid = nv.nvmlDeviceGetUUID(gpu)
    if isinstance(uuid, bytes):
        uuid = uuid.decode()
    def idle():
        processes = nv.nvmlDeviceGetComputeRunningProcesses(gpu)
        utilization = nv.nvmlDeviceGetUtilizationRates(gpu).gpu
        # NVML v1 counts driver-reserved memory as used on this runtime.
        # nvidia-smi reports application usage; retain the strict idle cap.
        memory_mib = float(subprocess.check_output([
            'nvidia-smi', '--id='+uuid, '--query-gpu=memory.used',
            '--format=csv,noheader,nounits'], text=True).strip())
        if processes or utilization > 5 or memory_mib > 256:
            raise RuntimeError('GPU is not idle; no timing run was started')
    idle()
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [ROOT/'rba/training/loop_bench.py', Path(__file__).resolve(),
               *sorted((ROOT/'src/ultrafast_wan').glob('*.py')),
               ROOT/'configs/upstreams.lock.json', *configs]
    frozen = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    write(args.output/'freeze.json', {'files': frozen, 'gpu_uuid': uuid,
          'warmup': args.warmup, 'window': args.window, 'windows': args.windows,
          'scope': 'event-excluded single-GPU timing, not official RBA PASS',
          'max_internal_window_range': .10, 'minimum_benefit_ratio': 1.02,
          'max_active_clock_spread': .05,
          'idle_memory_source': 'nvidia-smi application memory.used <= 256 MiB',
          'telemetry_memory_source': 'NVML v1 used includes driver reservation'})
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': str(args.gpu),
           'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
           'FASTVIDEO_ATTENTION_BACKEND': 'FLASH_ATTN', 'FASTVIDEO_FA4': '0',
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'WANDB_MODE': 'disabled'}
    # Pinned FastVideo parses CUDA_VISIBLE_DEVICES as integers. Audit the
    # numeric mapping against the frozen UUID before any measured process.
    device_uuid = subprocess.check_output([sys.executable, '-c',
        'import torch; print(str(torch.cuda.get_device_properties(0).uuid))'],
        env=env, text=True).strip()
    if device_uuid.removeprefix('GPU-') != uuid.removeprefix('GPU-'):
        raise RuntimeError('CUDA ordinal does not map to the frozen NVML UUID')
    write(args.output/'device-mapping.json', {'cuda_visible_devices': str(args.gpu),
          'cuda_device_order': 'PCI_BUS_ID', 'torch_uuid': device_uuid, 'nvml_uuid': uuid})
    results = []
    try:
        for name, config in [('baseline-a', configs[0]), ('candidate', configs[1]), ('baseline-b', configs[0])]:
            for file, checksum in frozen.items():
                if hashlib.sha256(Path(file).read_bytes()).hexdigest() != checksum:
                    raise RuntimeError('Frozen source/config changed: '+file)
            idle()
            command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=1',
                       str(ROOT/'rba/training/loop_bench.py'), '--mode', 'screen', '--config', str(config),
                       '--output', str((args.output/name).resolve()), '--warmup', str(args.warmup),
                       '--window', str(args.window), '--windows', str(args.windows), '--execute']
            if name == 'candidate':
                command.extend(['--checkpoint-every', str(args.candidate_checkpoint_every)])
            cache = args.output/('cache-'+name)
            cache.mkdir(exist_ok=False)
            write(cache/'OWNER.json', {'task': 'Wan single-GPU timing', 'run': name, 'source_freeze': 'freeze.json'})
            run_env = {**env, 'TORCHINDUCTOR_CACHE_DIR': str((cache/'inductor').resolve()),
                       'TRITON_CACHE_DIR': str((cache/'triton').resolve()), 'TORCHINDUCTOR_COMPILE_THREADS': '1'}
            samples = []
            stop = threading.Event()
            telemetry_errors = []
            def monitor():
                try:
                    while not stop.is_set():
                        samples.append({'perf_counter': time.perf_counter(), 'unix': time.time(),
                            'power_w': nv.nvmlDeviceGetPowerUsage(gpu)/1000,
                            'sm_clock_mhz': nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM),
                            'memory_used': nv.nvmlDeviceGetMemoryInfo(gpu).used,
                            'gpu_utilization': nv.nvmlDeviceGetUtilizationRates(gpu).gpu,
                            'compute_pids': [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(gpu)]})
                        stop.wait(.2)
                except Exception as error:
                    telemetry_errors.append(str(error))
            thread = threading.Thread(target=monitor, daemon=True)
            record = {'name': name, 'command': command, 'start_unix': time.time(),
                      'compile_cache_initial_state': 'empty owned per-process directory',
                      'host_load_before': os.getloadavg(),
                      'meminfo_before': Path('/proc/meminfo').read_text(),
                      'power_limit_w': nv.nvmlDeviceGetPowerManagementLimit(gpu)/1000}
            print('START', name, flush=True)
            thread.start()
            try:
                with (args.output/(name+'.log')).open('x') as log:
                    proc = subprocess.run(command, cwd=ROOT, env=run_env, stdout=log, stderr=subprocess.STDOUT)
                record['returncode'] = proc.returncode
            finally:
                stop.set(); thread.join()
                record.update(end_unix=time.time(), telemetry_errors=telemetry_errors)
                write(args.output/(name+'-telemetry.json'), samples)
                results.append(record)
                write(args.output/'processes.json', results)
            if proc.returncode or telemetry_errors:
                raise RuntimeError(name+' failed; retained logs and telemetry')
            completion = json.loads((args.output/name/'completion.json').read_text())
            screen = json.loads((args.output/name/'screen.json').read_text())
            if len(screen['windows']) != args.windows or completion['steps'] != args.warmup+args.window*args.windows:
                raise RuntimeError('Incomplete timing artifact')
            values = [v['seconds_per_outer'] for v in screen['windows']]
            median = statistics.median(values)
            record.update(completion=completion, windows=screen['windows'], median_seconds_per_outer=median,
                          internal_range=(max(values)-min(values))/median)
            active_clocks = [s['sm_clock_mhz'] for s in samples if s['gpu_utilization'] > 50]
            record['active_sm_clock_median_mhz'] = statistics.median(active_clocks) if active_clocks else 0
            record['max_concurrent_compute_processes'] = max((len(s['compute_pids']) for s in samples), default=0)
            rows = json.loads((args.output/name/'metrics.json').read_text())
            record['workload_counters'] = {str(row['step']): {
                k:v for k,v in row['metrics'].items()
                if k == 'update_student' or k.endswith(('forward_calls', 'backward_forwards'))}
                for row in rows if 'update_student' in row['metrics']}
            if not completion['finite_metrics']:
                raise RuntimeError('Non-finite metrics')
            if name == 'candidate' and (completion['ema']['fallback_updates'] != 0
                                       or completion['ema']['live_verification_passed'] is not True):
                raise RuntimeError('Candidate EMA fast path failed')
            if name == 'candidate':
                targets = [v.get('_target_', '') for v in json.loads(config.read_text())['callbacks'].values()]
                for target, key in [('compiled_residual.', 'residual_fusion/compiled_calls'),
                                    ('copy_stream_ema.', 'ema/copy_stream_enqueues')]:
                    if any(target in t for t in targets):
                        hits = [row['metrics'] for row in rows if key in row['metrics']]
                        if not hits or hits[-1][key] <= 0:
                            raise RuntimeError('Configured candidate path was not observed: '+target)
                        record.setdefault('candidate_counters', {}).update(hits[-1])
                        if target == 'compiled_residual.' and hits[-1]['residual_fusion/fallback_calls'] != 0:
                            raise RuntimeError('Residual compilation fell back')
                        if target == 'copy_stream_ema.' and hits[-1][key] != completion['steps']-1:
                            raise RuntimeError('Copy-stream updates were not complete')
            record['allocation_gpu_hours'] = (record['end_unix']-record['start_unix'])/3600
            # Include loading/warmup/teardown in process energy; it is not steady-state J/sample.
            record['process_energy_j'] = sum((b['perf_counter']-a['perf_counter'])*(a['power_w']+b['power_w'])/2
                                            for a,b in zip(samples,samples[1:]))
            write(args.output/'processes.json', results)
            deadline = time.monotonic()+60
            while True:
                try:
                    idle(); break
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(2)
            print('DONE', name, median, flush=True)
        a,c,b = [r['median_seconds_per_outer'] for r in results]
        reference = (a+b)/2
        noise_gate = max(1.02, 1+2*abs(a-b)/reference)
        valid = all(r['internal_range'] <= .10 for r in results)
        clocks = [r['active_sm_clock_median_mhz'] for r in results]
        clock_valid = min(clocks) > 0 and (max(clocks)-min(clocks))/statistics.median(clocks) <= .05
        counters_equal = all(r['workload_counters'] == results[0]['workload_counters'] for r in results)
        exclusive = all(r['max_concurrent_compute_processes'] == 1 for r in results)
        write(args.output/'summary.json', {'scope': 'single-GPU steady-state timing; numerical/quality gate separate',
              'valid_windows': valid, 'active_clocks_comparable': clock_valid, 'workload_counters_equal': counters_equal,
              'gpu_exclusive': exclusive,
              'reference_seconds_per_outer': reference, 'candidate_seconds_per_outer': c,
              'speed_ratio': reference/c, 'time_reduction_percent': 100*(1-c/reference),
              'benefit_threshold': noise_gate, 'resolved_timing_benefit': valid and clock_valid and counters_equal and exclusive and reference/c > noise_gate,
              'allocation_gpu_hours': sum(r['allocation_gpu_hours'] for r in results)})
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    main()
