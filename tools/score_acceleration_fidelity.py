"""Matched optimized versus original MP4 fidelity; not ground-truth quality."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        print('Plan: 256 paired MP4s; 16 fixed frames; RGB PSNR and Gaussian-window SSIM, CPU only.')
        return
    import av
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    out=ROOT/'runs/heldout-eval-v2'
    assert (out/'completion.json').exists(), 'Wait for primary evaluation completion'
    assert not (out/'acceleration-fidelity.json').exists()
    protocol=json.loads((out/'fidelity-protocol.json').read_text())
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==protocol['script_sha256']
    selected=set(protocol['frame_indices'])
    def frames(path):
        with av.open(str(path)) as container:
            for i,frame in enumerate(container.decode(video=0)):
                if i in selected:
                    yield frame.to_ndarray(format='rgb24').astype(np.float64)/255
    def ssim(x,y):
        blur=lambda v:cv2.GaussianBlur(v,(11,11),1.5,borderType=cv2.BORDER_REFLECT_101)
        mx,my=blur(x),blur(y)
        vx,vy=blur(x*x)-mx*mx,blur(y*y)-my*my
        cov=blur(x*y)-mx*my
        value=((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
        return float(value[5:-5,5:-5].mean())
    # Minimal formula sanity: identical frames and a constant offset.
    x=np.full((32,32,3),.5);assert abs(ssim(x,x)-1)<1e-12
    assert abs(-10*math.log10(np.mean((x-(x+.1))**2))-20)<1e-10
    rows=[];summary={}
    for steps in (1,2,4,10):
        folders={v:out/v/f'steps-{steps}' for v in ('baseline','optimized')}
        data={v:json.loads((f/'results.json').read_text())['results'] for v,f in folders.items()}
        assert len(data['baseline'])==len(data['optimized'])==64
        for a,b in zip(data['baseline'],data['optimized']):
            assert (a['name'],a['seed'],a['prompt_index'])==(b['name'],b['seed'],b['prompt_index'])
            paths={v:f/(a['name']+'.mp4') for v,f in folders.items()}
            for v,row in [('baseline',a),('optimized',b)]:
                assert hashlib.sha256(paths[v].read_bytes()).hexdigest()==row['video_sha256']
            errors=[];similarities=[]
            for x,y in zip(frames(paths['baseline']),frames(paths['optimized'])):
                assert x.shape==y.shape==(448,832,3)
                errors.append(float(np.mean((x-y)**2)));similarities.append(ssim(x,y))
            assert len(errors)==16
            mse=float(np.mean(errors))
            rows.append({'steps':steps,'name':a['name'],'prompt_index':a['prompt_index'],'seed':a['seed'],
                         'mse':mse,'psnr_db':-10*math.log10(mse) if mse else None,
                         'ssim':float(np.mean(similarities)),'identical_sampled_frames':mse==0})
            print('PAIRED',steps,a['name'],flush=True)
        sample=[r for r in rows if r['steps']==steps]
        assert all(r['psnr_db'] is not None for r in sample), 'Exact pairs need explicit infinite-PSNR summary'
        def stats(key):
            values=np.array([r[key] for r in sample]);paired=values.reshape(32,2).mean(1)
            rng=np.random.default_rng(2026)
            boot=paired[rng.integers(0,32,(2000,32))].mean(1)
            return {'mean':float(values.mean()),'min':float(values.min()),'prompt_ci95':np.quantile(boot,[.025,.975]).tolist()}
        summary[steps]={k:stats(k) for k in ('psnr_db','ssim')}
    (out/'acceleration-fidelity.json').write_text(json.dumps({'protocol':protocol,'results':rows,'summary':summary},indent=2)+'\n')
    lines=['','## 加速保真度：PSNR / SSIM','',
           '参考为同一 checkpoint、同一 prompt/seed 的未加速视频；只衡量优化后的输出保留程度，不评价各模型的绝对画质。使用解码后的 MP4 RGB，包含有损视频编码差异；不可与历史未压缩张量 PSNR 直接比较。', '',
           '| 步数 | PSNR 均值 dB ↑ | 最低单视频 PSNR | SSIM 均值 ↑ | 最低单视频 SSIM |',
           '| --- | ---: | ---: | ---: | ---: |']
    for step,q in summary.items():
        p,s=q['psnr_db'],q['ssim']
        lines.append(f"| {step} | {p['mean']:.3f} | {p['min']:.3f} | {s['mean']:.6f} | {s['min']:.6f} |")
    lines+=['','均匀抽取 16 帧；PSNR 使用 RGB [0,1] 全部采样像素的 MSE，先算每段视频再取均值。SSIM 使用 11×11 Gaussian 窗口、sigma=1.5、K1=0.01、K2=0.03，剔除 5 像素边缘，RGB/帧平均。逐视频结果及 prompt bootstrap 区间见 `runs/heldout-eval-v2/acceleration-fidelity.json`。','']
    report=out/'comparison.md'
    summary_text='\n'.join(lines)
    (out/'fidelity.md').write_text(summary_text)
    if report.is_file():
        with report.open('a') as handle:
            handle.write(summary_text)

if __name__=='__main__':
    main()
