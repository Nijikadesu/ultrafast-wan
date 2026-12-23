"""Score only optimized held-out videos and report paired baseline efficiency."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'runs/heldout-eval-v2')
    p.add_argument('--execute', action='store_true')
    a=p.parse_args()
    if not a.execute:
        print('Plan: optimized 256 videos; 16 frames each; MUSIQ-SPAQ and CLIP; separate efficiency table.')
        return
    out=a.output
    assert (out/'generation-complete.json').exists()
    assert not (out/'quality.json').exists(), 'Existing scores protected'
    sys.path.insert(0,str(ROOT/'artifacts/evaluation/python'))
    import av
    import numpy as np
    import torch
    from PIL import Image
    from torchvision.transforms.functional import resize
    from transformers import CLIPModel, CLIPProcessor
    import pyiqa
    import pynvml as nv
    nv.nvmlInit()
    assert not nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByIndex(0)), 'GPU busy'
    torch.set_num_threads(1)
    model_path=ROOT/'artifacts/evaluation/clip-vit-base-patch32'
    clip=CLIPModel.from_pretrained(model_path,local_files_only=True).eval().cuda()
    processor=CLIPProcessor.from_pretrained(model_path,local_files_only=True)
    musiq=pyiqa.create_metric('musiq-spaq',device='cuda')
    prompts=[json.loads(x)['prompt'] for x in (ROOT/'data/protocol/formal-v1/final-test.jsonl').read_text().splitlines()]
    tokens=processor.tokenizer(prompts,padding=True,truncation=True,max_length=77,return_tensors='pt').to('cuda')
    def feature(x): return x if torch.is_tensor(x) else x.pooler_output
    def stats(values):
        values=np.asarray(values)
        assert len(values)==64
        paired=values.reshape(32,2).mean(axis=1)
        rng=np.random.default_rng(2026)
        boot=paired[rng.integers(0,32,(2000,32))].mean(axis=1)
        return {'mean':float(values.mean()),'median':float(np.median(values)), 'p95':float(np.quantile(values,.95)),
                'prompt_bootstrap_mean_ci95':np.quantile(boot,[.025,.975]).tolist()}
    rows=[]
    with torch.inference_mode():
        text=torch.nn.functional.normalize(feature(clip.get_text_features(**tokens)).float(),dim=-1)
        for steps in (1,2,4,10):
            folder=out/'optimized'/f'steps-{steps}'
            data=json.loads((folder/'results.json').read_text())
            assert data['status']=='completed' and len(data['results'])==64
            for row in data['results']:
                video=folder/(row['name']+'.mp4')
                assert hashlib.sha256(video.read_bytes()).hexdigest()==row['video_sha256']
                selected=set(np.linspace(0,76,16,dtype=int).tolist())
                frames=[]
                with av.open(str(video)) as c:
                    for i,f in enumerate(c.decode(video=0)):
                        if i in selected: frames.append(f.to_ndarray(format='rgb24'))
                assert len(frames)==16 and i==76
                images=[Image.fromarray(x) for x in frames]
                pixels=processor(images=images,return_tensors='pt')['pixel_values'].cuda()
                features=torch.nn.functional.normalize(feature(clip.get_image_features(pixel_values=pixels)).float(),dim=-1)
                clip_score=(features@text[row['prompt_index']]).mean().item()
                consistency=(features[1:]*features[:-1]).sum(-1).mean().item()
                values=[]
                for frame in frames:
                    tensor=torch.from_numpy(frame.copy()).permute(2,0,1).unsqueeze(0).cuda().float()/255
                    tensor=resize(tensor,[int(448*512/832),512],antialias=False)
                    values.append(float(musiq(tensor).item())/100)
                rows.append(dict(row,clip_cosine=clip_score,clip_temporal_cosine=consistency,
                                 musiq_spaq=float(np.mean(values)),musiq_frames=values))
                write(out/'quality-progress.json',{'results':rows})
                print('SCORED',steps,row['name'],flush=True)
    write(out/'quality.json',{'status':'completed','results':rows,'pyiqa_version':pyiqa.__version__,
                             'clip_truncated_prompts':sum(len(processor.tokenizer(p)['input_ids'])>77 for p in prompts)})
    efficiency={};quality={}
    for steps in (1,2,4,10):
        timing={}
        for variant in ('baseline','optimized'):
            folder=out/variant/f'steps-{steps}'
            data=json.loads((folder/'results.json').read_text())
            assert data['status']=='completed' and len(data['results'])==64
            timing[variant]={'seconds':stats([r['request_seconds'] for r in data['results']]),
                             'peak_allocated_gib':max(r['torch_peak_allocated_bytes'] for r in data['results'])/2**30,
                             'load_seconds':data['load_seconds'],
                             'warmup_seconds':json.loads((folder/'warmup.json').read_text())['request_seconds']}
        timing['agent_speedup']=timing['baseline']['seconds']['median']/timing['optimized']['seconds']['median']
        timing['videos_per_minute']=60/timing['optimized']['seconds']['mean']
        efficiency[steps]=timing
        sample=[r for r in rows if r['steps']==steps]
        quality[steps]={key:stats([r[key] for r in sample]) for key in ('musiq_spaq','clip_cosine','clip_temporal_cosine','laplacian_variance','temporal_l1')}
    write(out/'efficiency.json',efficiency)
    write(out/'quality-summary.json',quality)
    nv.nvmlShutdown()
    print(json.dumps({'efficiency':efficiency,'quality':quality},indent=2))

if __name__=='__main__':
    main()
