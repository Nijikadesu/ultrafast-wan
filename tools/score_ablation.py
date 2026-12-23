"""Score completed frozen videos; explicit execution, no prompt/model selection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print('Plan: CLIP ViT-B/32, 16 frames/video, 192 videos; summarize paired prompts.')
        return
    import av
    import numpy as np
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    out = ROOT / 'runs/heldout-eval-v1'
    assert not (out / 'scores.json').exists(), 'Existing scores protected'
    prompts = [json.loads(x)['prompt'] for x in (ROOT / 'data/protocol/formal-v1/final-test.jsonl').read_text().splitlines()]
    model_path = ROOT / 'artifacts/evaluation/clip-vit-base-patch32'
    torch.set_num_threads(1)
    model = CLIPModel.from_pretrained(model_path, local_files_only=True).eval().to('cuda')
    processor = CLIPProcessor.from_pretrained(model_path, local_files_only=True)
    lengths = [len(processor.tokenizer(p, truncation=False)['input_ids']) for p in prompts]
    text = processor.tokenizer(prompts, padding=True, truncation=True, max_length=77, return_tensors='pt').to('cuda')
    def features(value):
        return value if torch.is_tensor(value) else value.pooler_output
    with torch.inference_mode():
        text_features = features(model.get_text_features(**text)).float()
        text_features = torch.nn.functional.normalize(text_features, dim=-1)
        all_rows = []
        for steps in (1, 2, 4):
            data = json.loads((out / f'steps-{steps}/results.json').read_text())
            assert data['status'] == 'completed' and len(data['results']) == 64
            for row in data['results']:
                video = out / f'steps-{steps}' / (row['name'] + '.mp4')
                assert hashlib.sha256(video.read_bytes()).hexdigest() == row['video_sha256']
                selected = set(np.linspace(0, 76, 16, dtype=int).tolist())
                images = []
                with av.open(str(video)) as container:
                    for i, frame in enumerate(container.decode(video=0)):
                        if i in selected:
                            images.append(Image.fromarray(frame.to_ndarray(format='rgb24')))
                assert len(images) == 16
                batch = processor(images=images, return_tensors='pt')['pixel_values'].to('cuda')
                image_features = features(model.get_image_features(pixel_values=batch)).float()
                image_features = torch.nn.functional.normalize(image_features, dim=-1)
                score = (image_features @ text_features[row['prompt_index']]).mean().item()
                all_rows.append(dict(row, clip_cosine=score, clip_text_truncated=lengths[row['prompt_index']] > 77))
                print('SCORED', steps, row['name'], flush=True)
    (out / 'scores.json').write_text(json.dumps({'clip_truncated_prompts': sum(x > 77 for x in lengths), 'results': all_rows}, indent=2) + '\n')
    keys = ['request_seconds', 'clip_cosine', 'laplacian_variance', 'temporal_l1']
    summary = {}
    for steps in (1, 2, 4):
        rows = [r for r in all_rows if r['steps'] == steps]
        summary[steps] = {'videos': len(rows), 'metrics': {}}
        for key in keys:
            values = np.array([r[key] for r in rows])
            # Resample prompts, keeping their two seeds together.
            paired = values.reshape(32, 2).mean(axis=1)
            rng = np.random.default_rng(2026)
            boot = paired[rng.integers(0, 32, (2000, 32))].mean(axis=1)
            summary[steps]['metrics'][key] = {'mean': float(values.mean()), 'median': float(np.median(values)), 'p95': float(np.quantile(values, .95)), 'prompt_bootstrap_mean_ci95': np.quantile(boot, [.025, .975]).tolist()}
        summary[steps]['model_load_seconds'] = json.loads((out / f'steps-{steps}/results.json').read_text())['load_seconds']
        summary[steps]['peak_torch_allocated_gib'] = max(r['torch_peak_allocated_bytes'] for r in rows) / 2**30
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
