"""Export uncomposited native RGB frames for every evaluated case."""
import argparse,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');a=p.parse_args()
 if not a.execute:print('Plan: 32 prompts x 2 seeds x 5 models x 4 native frames = 1280 PNGs, ZIP');return
 import av
 from PIL import Image
 out=ROOT/'artifacts/presentation/raw-evaluation-frames';out.mkdir(parents=True,exist_ok=False)
 run=ROOT/'runs/heldout-eval-v2';indices=[0,25,51,76]
 prompts=[json.loads(s) for s in (ROOT/'data/protocol/formal-v1/final-test.jsonl').read_text().splitlines()]
 models=[('teacher_50steps',run/'teacher/steps-50')]+[(f'student_{s}steps',run/'optimized'/f'steps-{s}') for s in [1,2,4,10]]
 manifest={'frames':indices,'resolution':[832,448],'fps':16,'frame_numbering':'zero-based','student_variant':'agent optimized','images':[]}
 for label,folder in models:
  rows=json.loads((folder/'results.json').read_text())['results'];assert len(rows)==64
  for row in rows:
   i,seed=row['prompt_index'],row['seed'];dest=out/f'case_{i:02d}'/f'seed_{seed}'/label;dest.mkdir(parents=True)
   (out/f'case_{i:02d}'/'prompt.txt').write_text(prompts[i]['prompt']+'\n')
   video=folder/(row['name']+'.mp4');digest=hashlib.sha256(video.read_bytes()).hexdigest();assert digest==row['video_sha256']
   count=0
   with av.open(str(video)) as c:
    for frame_index,frame in enumerate(c.decode(video=0)):
     if frame_index not in indices:continue
     rgb=frame.to_ndarray(format='rgb24');assert rgb.shape==(448,832,3)
     target=dest/f'frame_{frame_index:03d}.png';Image.fromarray(rgb).save(target)
     with Image.open(target) as saved:assert saved.tobytes()==rgb.tobytes()
     manifest['images'].append({'file':str(target.relative_to(out)),'source':str(video.relative_to(ROOT)),'video_sha256':digest,'frame':frame_index,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()});count+=1
   assert frame_index==76 and count==4
   print('DONE',label,row['name'],flush=True)
 assert len(manifest['images'])==1280
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 (out/'README.txt').write_text('全部 32 个 prompt × 2 个 seed × 5 个模型 × 4 帧，共 1280 张独立 PNG。\n分辨率 832×448，RGB，无文字、无拼图、无缩放、无裁剪、无增强。\n目录：case_XX/seed_YYYY/模型/frame_NNN.png。每个 case 的完整 prompt 单独存放于 prompt.txt。\n抽帧为第 0、25、51、76 帧（从 0 开始）。Student 为 agent 优化后的输出。\n图片是原评测 MP4 解码得到的无损 PNG，不是视频编码前的浮点模型输出。\n')
 archive=ROOT/'artifacts/presentation/raw-evaluation-frames.zip'
 assert not archive.exists()
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED,allowZip64=True) as z:
  for f in sorted(out.rglob('*')):
   if f.is_file():z.write(f,f.relative_to(out))
 with zipfile.ZipFile(archive) as z:assert sum(n.endswith('.png') for n in z.namelist())==1280;assert z.testzip() is None
 receipt={'status':'passed','images':1280,'native_rgb_roundtrip_exact':True,'zip_crc_passed':True,'archive_bytes':archive.stat().st_size,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}
 (run/'raw-frames-validation.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
