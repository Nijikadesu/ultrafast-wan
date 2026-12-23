"""Export real held-out frame comparisons, metric figures and a slide-ready deck."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import textwrap
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        print('Plan: 64 five-model temporal sheets; 8 stratified main samples; plots, crops and PPTX. CPU only.');return
    sys.path.insert(0,str(ROOT/'artifacts/presentation/python'))
    import av
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pptx import Presentation
    from pptx.util import Inches,Pt
    out=ROOT/'artifacts/presentation/heldout-v2'
    out.mkdir(parents=True,exist_ok=False)
    for n in ['all_samples','main','frames','plots','details']:(out/n).mkdir()
    run=ROOT/'runs/heldout-eval-v2'
    prompts=[json.loads(x) for x in (ROOT/'data/protocol/formal-v1/final-test.jsonl').read_text().splitlines()]
    chosen=[];seen=set()
    for i,r in enumerate(prompts):
        if r['subject'] not in seen:chosen.append(i);seen.add(r['subject'])
    frames_idx=[0,25,51,76]
    models=[('Teacher 50',run/'teacher/steps-50'),('Student 1',run/'optimized/steps-1'),('Student 2',run/'optimized/steps-2'),('Student 4',run/'optimized/steps-4'),('Student 10',run/'optimized/steps-10')]
    records={name:{r['name']:r for r in json.loads((folder/'results.json').read_text())['results']} for name,folder in models}
    font_dir=Path(matplotlib.get_data_path())/'fonts/ttf'
    def font(size,bold=False):return ImageFont.truetype(str(font_dir/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
    colors=['#666e7a','#3676ae','#3f9b87','#dd9c37','#9564a8']
    bg='#ffffff';ink='#182a3a';muted='#536475'
    evidence=[];selected_files=[]
    def extract(path,indices):
        result={}
        with av.open(str(path)) as container:
            stream=container.streams.video[0]
            assert (stream.width,stream.height,float(stream.average_rate))==(832,448,16.)
            for i,f in enumerate(container.decode(video=0)):
                if i in indices:result[i]=Image.fromarray(f.to_ndarray(format='rgb24'))
        assert i==76 and set(result)==set(indices)
        return result
    def save_canvas(canvas,path):canvas.save(path,dpi=(300,300))
    for i,prompt in enumerate(prompts):
        for seed in (2026,2027):
            name=f'p{i:02d}-s{seed}';canvas=Image.new('RGB',(3840,2160),bg);d=ImageDraw.Draw(canvas)
            d.text((80,50),f'Few-step distillation | {name}',font=font(54,True),fill=ink)
            d.text((80,124),f"Test stratum: {prompt['subject']}  |  Same prompt and seed; independent checkpoints",font=font(29),fill=muted)
            tilew=704;tileh=379;x0=200;gap=16;y0=282;rowgap=38
            for j,(label,folder) in enumerate(models):
                x=x0+j*(tilew+gap)
                d.rounded_rectangle((x,192,x+tilew,252),radius=10,fill=colors[j])
                d.text((x+22,202),label,font=font(34,True),fill='white')
                path=folder/(name+'.mp4');digest=hashlib.sha256(path.read_bytes()).hexdigest()
                assert digest==records[label][name]['video_sha256']
                images=extract(path,frames_idx)
                evidence.append({'model':label,'sample':name,'source':str(path.relative_to(ROOT)),'sha256':digest})
                for row,idx in enumerate(frames_idx):
                    y=y0+row*(tileh+rowgap)
                    canvas.paste(images[idx].resize((tilew,tileh),Image.Resampling.LANCZOS),(x,y))
                    if j==0:
                        d.text((52,y+145),f'{idx/16:.2f}s',font=font(32,True),fill=ink)
                        d.text((52,y+193),f'f{idx:02d}',font=font(25),fill=muted)
                    if i in chosen and seed==2026:
                        images[idx].save(out/'frames'/f'{name}-{label.lower().replace(" ","-")}-f{idx:02d}.png')
            excerpt=textwrap.wrap('Prompt excerpt: '+prompt['prompt'],width=175)[:2]
            if len(' '.join(excerpt))<len(prompt['prompt'])+16:excerpt[-1]=excerpt[-1].rstrip()+' ...'
            for k,line in enumerate(excerpt):d.text((80,1970+k*40),line,font=font(29),fill=ink)
            d.text((80,2071),'Teacher: CFG 3 / shift 3. Students: CFG 1 / shift 8; agent optimized. All: 77 frames, 448 x 832, 16 fps.',font=font(27),fill=muted)
            target=out/'all_samples'/(name+'.png');save_canvas(canvas,target)
            if i in chosen and seed==2026:
                main=out/'main'/(name+'.png');main.hardlink_to(target);selected_files.append(main)
            print('SHEET',name,flush=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.labelcolor':ink,'text.color':ink,'axes.titleweight':'bold'})
    eff=json.loads((run/'efficiency.json').read_text());q=json.loads((run/'quality-summary.json').read_text())
    steps=['1','2','4','10'];xx=np.arange(4)
    def save_plot(fig,name):
        for ext in ['png','pdf','svg']:fig.savefig(out/'plots'/f'{name}.{ext}',dpi=240,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    for j,v in enumerate(['baseline','optimized']):
        values=[eff[s][v]['seconds']['median'] for s in steps]
        bars=axes[0].bar(xx+(j-.5)*.34,values,.34,label=['Original','Agent optimized'][j],color=['#b4c2d0','#397fa3'][j])
        axes[0].bar_label(bars,fmt='%.2f',padding=3,fontsize=10)
        bars=axes[1].bar(xx+(j-.5)*.34,[eff[s][v]['peak_allocated_gib'] for s in steps],.34,color=['#b4c2d0','#397fa3'][j])
        axes[1].bar_label(bars,fmt='%.2f',padding=3,fontsize=10)
    for ax in axes:ax.set_xticks(xx,steps);ax.set_xlabel('Student denoising steps');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_ylabel('Median request latency (s)');axes[0].set_title('End-to-end inference');axes[0].legend(frameon=False)
    axes[1].set_ylabel('Peak allocated GPU memory (GiB)');axes[1].set_ylim(0,37);axes[1].set_title('GPU memory')
    fig.suptitle('Inference agent: same checkpoint, fewer memory operations',fontsize=17)
    fig.supxlabel('Single H100 | 64 requests/model/path | Includes text encoder, DiT, VAE and MP4; excludes load/warmup',fontsize=10)
    save_plot(fig,'agent_efficiency')
    fig,axes=plt.subplots(1,2,figsize=(14,5.8),layout='constrained')
    for ax,key,title in zip(axes,['musiq_spaq','clip_cosine'],['Frame quality: MUSIQ-SPAQ','Text alignment: CLIP (prefix only)']):
        for j,s in enumerate(steps):
            x=eff[s]['optimized']['seconds']['median'];m=q[s][key];y=m['mean'];lo,hi=m['prompt_bootstrap_mean_ci95']
            ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt='o',capsize=5,markersize=9,color=colors[j+1])
            ax.annotate(s+' step'+('s' if s!='1' else ''),(x,y),xytext=(8,5),textcoords='offset points')
        ax.set_xlabel('Optimized median request latency (s)');ax.set_title(title);ax.grid(alpha=.15);ax.margins(x=.16)
    axes[0].set_ylabel('MUSIQ-SPAQ / 100 (higher is better)');axes[1].set_ylabel('Normalized CLIP cosine (higher is better)')
    fig.suptitle('Quality versus inference time',fontsize=18)
    fig.supxlabel('32 held-out prompts x 2 seeds | 95% prompt-bootstrap intervals | No teacher quality score was measured',fontsize=10)
    save_plot(fig,'speed_quality')
    dist=json.loads((run/'teacher-distribution.json').read_text())['scores']
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    for ax,key,title in zip(axes,['teacher_frame_fid','teacher_fvd16'],['Teacher-reference frame FID','Teacher-reference FVD-16']):
        bars=ax.bar(xx,[dist[s][key] for s in steps],color=colors[1:]);ax.bar_label(bars,fmt='%.1f',padding=4)
        ax.set_xticks(xx,steps);ax.set_xlabel('Optimized student steps');ax.set_ylabel('Distance (lower is closer to teacher)');ax.set_title(title);ax.margins(y=.15)
    fig.suptitle('Similarity to the 50-step teacher, not ground-truth video quality',fontsize=16)
    fig.supxlabel('64 videos/set; 16 sampled frames/video | Small-sample, descriptive comparison; frames are correlated',fontsize=10)
    save_plot(fig,'teacher_distance')
    fidelity=json.loads((run/'acceleration-fidelity.json').read_text())['results']
    # Fixed middle-frame and central crop: no error-driven choice of location.
    for idx in [9,18]:
        name=f'p{idx:02d}-s2026';frame=38;box=(208,112,624,336)
        canvas=Image.new('RGB',(3840,2160),bg);d=ImageDraw.Draw(canvas)
        d.text((80,50),f'Agent fidelity | {name} | frame 38 (2.375 s)',font=font(52,True),fill=ink)
        d.text((80,126),'Same model, prompt and seed. Center crop fixed before inspection; RGB difference amplified 8x.',font=font(29),fill=muted)
        for j,label in enumerate(['Original full frame','Original center crop','Optimized center crop','Absolute RGB difference x8']):d.text((210+j*892,220),label,font=font(28,True),fill=ink)
        for row,s in enumerate(steps):
            y=300+row*426
            a=extract(run/'baseline'/f'steps-{s}'/(name+'.mp4'),[frame])[frame]
            b=extract(run/'optimized'/f'steps-{s}'/(name+'.mp4'),[frame])[frame]
            full=a.copy();ImageDraw.Draw(full).rectangle(box,outline='#ffcc33',width=4)
            ca,cb=a.crop(box),b.crop(box)
            delta=Image.fromarray(np.clip(np.abs(np.asarray(ca).astype(np.int16)-np.asarray(cb).astype(np.int16))*8,0,255).astype(np.uint8))
            d.text((50,y+110),s+' step',font=font(30,True),fill=ink)
            for j,img in enumerate([full,ca,cb,delta]):canvas.paste(img.resize((832,448 if j else 448),Image.Resampling.NEAREST if j else Image.Resampling.LANCZOS).resize((792,426),Image.Resampling.LANCZOS),(210+j*892,y))
        d.text((80,2050),'Crops are enlarged, not enhanced. Difference includes MP4 encoding; x8 is a display scale, not an error metric.',font=font(28),fill=muted)
        save_canvas(canvas,out/'details'/(name+'-agent.png'))
    # Portable offline visual index; full prompts available locally, never committed.
    import html
    links=[]
    for i,r in enumerate(prompts):
        for seed in (2026,2027):
            name=f'p{i:02d}-s{seed}'
            links.append(f'<article><h2>{name} / {html.escape(r["subject"])}</h2><p>{html.escape(r["prompt"])}</p><a href="all_samples/{name}.png"><img loading="lazy" src="all_samples/{name}.png"></a></article>')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Wan held-out comparisons</title><style>body{font:16px sans-serif;max-width:1400px;margin:40px auto;color:#182a3a}img{width:100%}article{margin-bottom:60px}p{line-height:1.6}</style><h1>Teacher + 1 / 2 / 4 / 10 steps</h1><p>All 32 prompts x 2 seeds. Columns=model; rows=time. Students use agent optimization.</p>'+''.join(links))
    deck=Presentation();deck.slide_width=Inches(16);deck.slide_height=Inches(9)
    slides=selected_files+list((out/'details').glob('*.png'))+list((out/'plots').glob('*.png'))
    for path in slides:
        slide=deck.slides.add_slide(deck.slide_layouts[6]);img=Image.open(path);w,h=img.size
        scale=min(16/w,9/h);sw,sh=w*scale,h*scale
        slide.shapes.add_picture(str(path),Inches((16-sw)/2),Inches((9-sh)/2),width=Inches(sw),height=Inches(sh))
        slide.notes_slide.notes_text_frame.text='Source: heldout-eval-v2. Figure: '+str(path.relative_to(out))+'. See manifest.json and captions.md for selection and metric limitations.'
    deck.save(out/'wan_evaluation_figures.pptx')
    captions=['# 报告与 PPT 配图使用说明','',
      '所有图片来自已完成的真实评测视频；没有重新生成、修图或增强。PNG 300 dpi；PPT 为 16:9 图片型幻灯片，文字与像素已合成在图中。图表另有可编辑矢量 SVG/PDF。','',
      '## 建议正文顺序','',
      '1. 先用 main/p09-s2026.png（书本场景）与 main/p18-s2026.png（红熊猫场景）展示少步模型与 teacher 的视觉差异；这是按题材组织展示，不是质量排名。',
      '2. 用 plots/speed_quality.png 说明速度与质量折中：四步与十步的均值/区间接近，不能据此声称四步统计显著更好。',
      '3. 用 plots/agent_efficiency.png 与 details/ 的对照说明系统优化收益与画面变化。',
      '4. teacher_distance.png 放补充页；必须保留小样本、teacher-reference 的说明。','',
      '## 样本与图注','',
      'main/：按冻结 final-test 文件顺序，每个 subject 类别取第一条，seed 固定 2026，共 8 张；不依据分数或画面质量选择。all_samples/：完整 32 prompts × 2 seeds，共 64 张。自动 subject 标签可能与画面主题不完全一致，仅代表原数据分层。',
      '每张图：横向为 teacher-50、student-1、2、4、10；纵向为第 0、25、51、76 帧（0、1.5625、3.1875、4.75 秒）。不同 ckpt 即使同 seed，生成构图也可能不同，不应把横向差异解释为逐像素重建误差。',
      'Teacher 为 CFG=3 / shift=3；student 为 CFG=1 / shift=8，均为优化后结果。所有 student 为第 4000 轮非 EMA 权重。图中 prompt 仅为前段节选，完整文本见 index.html 与 manifest.json。',
      'details/：固定 p09、p18，seed=2026，第 38 帧；固定中央裁剪框 [208,112,624,336]。差值图统一放大 8 倍并截断，仅用于定位差异，不是原始画面，也不是 PSNR/SSIM。',
      '抽帧图不能替代完整视频的动作评价。原视频路径、hash、帧号与所有文件 hash 均记录在 manifest.json。','']
    (out/'captions.md').write_text('\n'.join(captions))
    manifest={'source':'runs/heldout-eval-v2','selection':'first prompt in each frozen subject stratum; seed2026; no metric-based selection','main_prompt_indices':chosen,'frame_indices':frames_idx,'fps':16,'detail_frame':38,'crop':[208,112,624,336],'difference_gain':8,'prompts':prompts,'sources':evidence,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'files':{str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('COMPLETE',out,'slides',len(slides),flush=True)

if __name__=='__main__':main()
