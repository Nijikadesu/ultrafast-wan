"""Minimal all-case comparison sheets: model columns, frame rows, full prompt."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true')
    if not p.parse_args().execute:
        print('Plan: 64 minimal sheets, full prompts, all-case ZIP and PPTX. Reuse verified frame pixels.');return
    sys.path.insert(0,str(ROOT/'artifacts/presentation/python'))
    from PIL import Image,ImageDraw,ImageFont
    from pptx import Presentation
    from pptx.util import Inches
    source=ROOT/'artifacts/presentation/heldout-v2'
    out=ROOT/'artifacts/presentation/heldout-minimal'
    out.mkdir(parents=True,exist_ok=False);(out/'images').mkdir()
    old=json.loads((source/'manifest.json').read_text())
    prompts=old['prompts'];indices=[0,25,51,76]
    labels=['Teacher (50 steps)','Student (1 step)','Student (2 steps)','Student (4 steps)','Student (10 steps)']
    fontpath=ROOT/'artifacts/presentation/python/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'
    header=ImageFont.truetype(str(fontpath),36);body=ImageFont.truetype(str(fontpath),29)
    rowfont=ImageFont.truetype(str(fontpath),29)
    tilew,tileh=704,379;left=184;gap=10;top=76
    width=left+5*tilew+4*gap+24
    prompt_y=top+4*tileh+3*gap+28
    def wrap(text):
        lines=[];line=''
        for word in text.split():
            candidate=(line+' '+word).strip()
            if body.getlength(candidate)>width-48 and line:
                lines.append(line);line=word
            else:line=candidate
        if line:lines.append(line)
        assert all(body.getlength(x)<=width-48 for x in lines)
        return lines
    lines_by_prompt=[wrap('Prompt: '+r['prompt']) for r in prompts]
    height=prompt_y+max(map(len,lines_by_prompt))*40+24
    manifest={'layout':'model columns; frame rows; full prompt below; no additional image elements',
              'frame_indices':indices,'frame_numbering':'zero-based','models':labels,
              'student_variant':'agent optimized','teacher_cfg':3,'teacher_flow_shift':3,
              'student_cfg':1,'student_flow_shift':8,'samples':[],'dimensions':[width,height],
              'pixel_source':'verified frame tiles from heldout-v2; copied without resampling',
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    deck=Presentation();deck.slide_width=Inches(16);deck.slide_height=Inches(9)
    articles=[]
    for i,record in enumerate(prompts):
        for seed in (2026,2027):
            name=f'p{i:02d}-s{seed}';rel='all_samples/'+name+'.png';path=source/rel
            source_hash=hashlib.sha256(path.read_bytes()).hexdigest();assert source_hash==old['files'][rel]
            original=Image.open(path).convert('RGB');assert original.size==(3840,2160)
            canvas=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(canvas)
            for col,label in enumerate(labels):
                x=left+col*(tilew+gap)
                draw.text((x+(tilew-header.getlength(label))/2,20),label,font=header,fill='black')
                for row,frame in enumerate(indices):
                    y=top+row*(tileh+gap)
                    box=(200+col*720,282+row*417,200+col*720+tilew,282+row*417+tileh)
                    tile=original.crop(box);canvas.paste(tile,(x,y))
                    if col==0:draw.text((18,y+(tileh-35)/2),'Frame '+str(frame),font=rowfont,fill='black')
            for j,line in enumerate(lines_by_prompt[i]):draw.text((24,prompt_y+j*40),line,font=body,fill='black')
            target=out/'images'/(name+'.png');canvas.save(target,dpi=(300,300))
            # Verify exact tile placement after lossless saving.
            with Image.open(target) as saved:
                for col in range(5):
                    for row in range(4):
                        x=left+col*(tilew+gap);y=top+row*(tileh+gap)
                        src=original.crop((200+col*720,282+row*417,200+col*720+tilew,282+row*417+tileh))
                        assert saved.crop((x,y,x+tilew,y+tileh)).tobytes()==src.tobytes()
            slide=deck.slides.add_slide(deck.slide_layouts[6]);scale=min(16/width,9/height)
            sw,sh=width*scale,height*scale
            slide.shapes.add_picture(str(target),Inches((16-sw)/2),Inches((9-sh)/2),width=Inches(sw),height=Inches(sh))
            slide.notes_slide.notes_text_frame.text=f'{name}\n'+record['prompt']+'\nTeacher CFG=3, shift=3. Students optimized, CFG=1, shift=8. Frame indices are zero-based.'
            manifest['samples'].append({'name':name,'prompt_index':i,'seed':seed,'prompt':record['prompt'],
                  'source_sheet_sha256':source_hash,'image_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
                  'video_sources':[r for r in old['sources'] if r['sample']==name]})
            articles.append(f'<article><h2>{name}</h2><a href="images/{name}.png"><img loading="lazy" src="images/{name}.png"></a></article>')
            print('DONE',name,flush=True)
    deck.save(out/'all_cases_minimal.pptx')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>All tested cases</title><style>body{margin:24px;font-family:sans-serif}img{width:100%}article{margin-bottom:48px}h2{font-size:16px;font-weight:normal}</style>'+''.join(articles))
    (out/'README.txt').write_text('全部已测样本：32 prompts × seeds 2026、2027，共 64 张图 / 64 页 PPT。\n文件名 pXX-sYYYY 表示 prompt 索引与 seed。图中仅保留模型步数、帧号和完整 prompt。\n帧号从 0 开始：0、25、51、76。图片按原顺序逐一提供，没有筛选案例。\nStudent 为 agent 优化后输出；Teacher CFG=3/shift=3，Student CFG=1/shift=8。同 seed 不保证模型间构图一致。\nindex.html 可离线浏览全部图；PPT 为图片型页面。原视频来源与校验在 manifest.json。\n')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    with zipfile.ZipFile(out/'all_cases_images.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for file in sorted((out/'images').glob('*.png')):z.write(file,file.relative_to(out))
        for name in ['index.html','README.txt','manifest.json']:z.write(out/name,name)
    assert len(list((out/'images').glob('*.png')))==64
    assert len(Presentation(out/'all_cases_minimal.pptx').slides)==64
    receipt={'status':'passed','cases':64,'slides':64,'all_frame_tiles_exact':True,'full_prompts':True,
             'files':{name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['manifest.json','all_cases_images.zip','all_cases_minimal.pptx']}}
    (ROOT/'runs/heldout-eval-v2/minimal-figures-validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
