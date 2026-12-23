"""GPU component correctness diagnostics, not an official RBA training verdict."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    print('Check all teacher tensor shapes, repeated EMA updates, RNG, and state roundtrip; no training verdict.')
    if not a.execute:
        return
    a.output.mkdir(parents=True, exist_ok=False)
    import torch
    from safetensors import safe_open
    from fastvideo.training.training_utils import EMA_FSDP
    from ultrafast_wan.async_ema import AsyncEMA as PinnedEMA
    torch.set_num_threads(1)
    torch.manual_seed(1000)
    index = json.loads((a.model/'transformer/diffusion_pytorch_model.safetensors.index.json').read_text())
    shapes = {}
    for shard in sorted(set(index['weight_map'].values())):
        with safe_open(str(a.model/'transformer'/shard), framework='pt', device='cpu') as f:
            for name in f.keys():
                shapes[name] = list(f.get_slice(name).get_shape())
    model = torch.nn.ParameterList([
        torch.nn.Parameter(torch.empty(shape, device='cuda', dtype=torch.float32).uniform_(-2, 2))
        for _, shape in sorted(shapes.items())
    ])
    ref = EMA_FSDP(model, decay=.98)
    cand = PinnedEMA.from_existing(EMA_FSDP(model, decay=.98))
    checked = 0
    for iteration in range(3):
        with torch.no_grad():
            for parameter in model:
                parameter.add_(.001 * (iteration+1))
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        unchanged = [parameter.detach().clone() for parameter in model]
        ref.update(model)
        cand.update(model)
        cand.flush()
        assert all(torch.equal(parameter, before) for parameter, before in zip(model, unchanged))
        del unchanged
        assert torch.equal(cpu_rng, torch.get_rng_state())
        assert torch.equal(gpu_rng, torch.cuda.get_rng_state())
        assert ref.shadow.keys() == cand.shadow.keys()
        for name in ref.shadow:
            assert torch.equal(ref.shadow[name], cand.shadow[name]), name
            checked += 1
        if iteration == 1:
            # A DCP-compatible state roundtrip must not serialize transient pinned buffers.
            state = cand.state_dict()
            cand.load_state_dict(state)
            del state
    # Check CPU and non-FP32 fallbacks with the unmodified implementation.
    for device, dtype in [('cpu', torch.float32), ('cuda', torch.bfloat16)]:
        small = torch.nn.Linear(17, 9, device=device, dtype=dtype)
        r = EMA_FSDP(small, decay=.98)
        c = PinnedEMA.from_existing(EMA_FSDP(small, decay=.98))
        with torch.no_grad():
            for parameter in small.parameters():
                parameter.add_(.125)
        r.update(small); c.update(small); c.flush()
        assert all(torch.equal(r.shadow[k], c.shadow[k]) for k in r.shadow)
        assert c.fallback_updates == 1
        c.close()
    small = torch.nn.Linear(128, 128, device='cuda')
    r = EMA_FSDP(small, decay=.98)
    c = PinnedEMA.from_existing(EMA_FSDP(small, decay=.98))
    for step in range(7):
        r.update(small); c.update(small)
        with torch.no_grad():
            for param in small.parameters():
                param.add_(.125)  # Must not alter the queued EMA snapshot.
        if step == 2:
            state = c.state_dict()  # Drains the worker before serialization.
            assert all(torch.equal(state[k], r.shadow[k]) for k in state)
            c.close()
            c = PinnedEMA.from_existing(EMA_FSDP(small, decay=.98))
            c.load_state_dict(state)  # Fresh-object resume, staging not persisted.
        if step == 4:
            original = [p.detach().clone() for p in small.parameters()]
            with c.apply_to_model(small):
                assert all(torch.equal(p, r.shadow[n].to('cuda')) for n,p in small.named_parameters())
            assert all(torch.equal(p, v) for p,v in zip(small.parameters(), original))
    c.close()
    assert all(torch.equal(r.shadow[k], c.shadow[k]) for k in r.shadow)
    cand.close()
    report = {'status': 'component_checks_passed', 'full_training_judge': False,
              'tensor_shapes': len(shapes), 'updates': 3, 'tensor_equalities': checked,
              'rng_unchanged': True, 'model_unchanged': True, 'state_roundtrip': True, 'fresh_object_resume_and_apply': True, 'queued_snapshot_mutation': True, 'fallbacks_checked': ['cpu', 'bf16'],
              'async_updates': cand.async_updates, 'fast_updates': cand.fast_updates, 'pinned_bytes': cand.pinned_bytes,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated()}
    (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
