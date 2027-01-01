"""Extract the non-EMA student from a completed step-ablation checkpoint."""
from pathlib import Path
import argparse
import ast, collections, gc, hashlib, io, json, math, os, re, shutil, sys

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--steps', type=int, choices=[1, 2, 10], required=True)
parser.add_argument('--run-root', type=Path, help='Training output root containing steps-K directories')
parser.add_argument('--execute', action='store_true')
args = parser.parse_args()
default_root = 'runs/step-ablation-v1' if args.steps == 1 else 'runs/step-ablation-4gpu-v2'
run_root = root / (args.run_root or default_root)
checkpoint = (run_root / f'steps-{args.steps}' / 'checkpoint-4000').resolve()
if root not in checkpoint.parents:
    parser.error('The checkpoint must stay inside the project')
if not args.execute:
    print('Plan: export non-EMA student from', checkpoint.relative_to(root))
    raise SystemExit(0)

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(root / 'src'))
from ultrafast_wan.day1 import require_verified_teacher_receipt
from ultrafast_wan.source_checks import verify_source

base=root/'artifacts/models/Wan2.1-T2V-1.3B-Diffusers'
out=root/f'artifacts/models/wan-dmd2-{args.steps}step-4000-student'
evidence=root/f'runs/heldout-eval-v1/export-{args.steps}';evidence.mkdir(parents=True,exist_ok=True)
assert not out.exists(),'Refusing existing output'
lock=json.loads((root/'configs/upstreams.lock.json').read_text())
spec=next(x for x in lock['repositories'] if x['name']=='FastVideo')
provenance=verify_source(root,root/'third_party/FastVideo',spec)
from ultrafast_wan.step_ablation import checkpoint as check_checkpoint
check_checkpoint(checkpoint,args.steps,2 if args.steps==1 else 4)
require_verified_teacher_receipt(base,root/'configs/wan_converted_assets.json',converted=True)
config=json.loads((checkpoint/'metadata.json').read_text())['config']
assert config['method']['rollout_mode']=='simulate'
assert config['models']['student']['_target_']=='fastvideo.train.models.wan.WanModel'
torch.set_num_threads(4)
mapping_source=root/'third_party/FastVideo/fastvideo/models/wan/config.py'
tree=ast.parse(mapping_source.read_text())
field=next(n for n in ast.walk(tree) if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.target.id=='param_names_mapping')
mapping=ast.literal_eval(next(k.value.body for k in field.value.keywords if k.arg=='default_factory'))
base_files={}
for f in (base/'transformer').glob('*.safetensors'):
 with safe_open(str(f),framework='pt',device='cpu') as stream:
  for key in stream.keys():
   assert key not in base_files
   base_files[key]=(f,tuple(stream.get_slice(key).get_shape()))
reverse={}
for key in base_files:
 matches=[re.sub(p,v,key) for p,v in mapping.items() if re.match(p,key)]
 assert len(matches)<=1,key
 internal=matches[0] if matches else key
 assert internal not in reverse
 reverse[internal]=key
metadata=dcp.FileSystemReader(checkpoint/'dcp').read_metadata()
prefix='roles.student.transformer.'
keys={k[len(prefix):]:v for k,v in metadata.state_dict_metadata.items() if k.startswith(prefix)}
assert set(keys)==set(reverse),(set(keys)-set(reverse),set(reverse)-set(keys))
storage={(i.fqn,tuple(i.offset)):v for i,v in metadata.storage_data.items() if i.fqn.startswith(prefix)}
# Verify that every tensor has a complete, nonoverlapping dim-0 partition before any output.
for key,md in keys.items():
 assert tuple(md.size)==base_files[reverse[key]][1],key
 chunks=sorted((c for c in md.chunks if math.prod(c.sizes)>0),key=lambda c:c.offsets[0]);cursor=0
 for c in chunks:
  assert c.offsets[0]==cursor and all(x==0 for x in c.offsets[1:]) and tuple(c.sizes[1:])==tuple(md.size[1:]),key
  cursor+=c.sizes[0]
  info=storage[prefix+key,tuple(c.offsets)]
  assert not info.transform_descriptors
  assert (checkpoint/'dcp'/info.relative_path).stat().st_size>=info.offset+info.length
 assert cursor==md.size[0],key
out.mkdir();(out/'transformer').mkdir()
# Copy independent auxiliary components; no inherited teacher receipt or transformer weights.
for name in ('model_index.json','scheduler','tokenizer','text_encoder','vae'):
 src=base/name; dst=out/name
 if src.is_dir():shutil.copytree(src,dst,copy_function=os.link)
 else:shutil.copy2(src,dst)
shutil.copy2(base/'transformer/config.json',out/'transformer/config.json')
pending={}; pending_bytes=0; shards=[]; weight_map={}; hashes={}; changed=0; total=0

def flush():
 global pending,pending_bytes
 if not pending:return
 name=f'part-{len(shards)+1:05d}.safetensors';p=out/'transformer'/name
 save_file(pending,str(p),metadata={'format':'pt'})
 with safe_open(str(p),framework='pt',device='cpu') as saved:
  for k,t in pending.items():assert torch.equal(saved.get_tensor(k),t),k
 shards.append((name,list(pending)))
 pending={};pending_bytes=0;gc.collect()

for i,(key,md) in enumerate(keys.items()):
 tensor=torch.empty(tuple(md.size),dtype=md.properties.dtype)
 for c in md.chunks:
  if math.prod(c.sizes)==0:continue
  info=storage[prefix+key,tuple(c.offsets)]
  with (checkpoint/'dcp'/info.relative_path).open('rb') as stream:
   stream.seek(info.offset);raw=stream.read(info.length)
  chunk=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
  assert tuple(chunk.shape)==tuple(c.sizes) and chunk.dtype==tensor.dtype
  slices=tuple(slice(a,a+b) for a,b in zip(c.offsets,c.sizes));tensor[slices].copy_(chunk)
  del chunk,raw
 assert torch.isfinite(tensor).all(),key
 hf=reverse[key]
 with safe_open(str(base_files[hf][0]),framework='pt',device='cpu') as original:
  changed+=not torch.equal(tensor,original.get_tensor(hf))
 hashes[hf]=hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
 pending[hf]=tensor;size=tensor.numel()*tensor.element_size();total+=size;pending_bytes+=size
 del tensor
 if pending_bytes>=256*1024**2:flush()
 if i%50==0:print('Tensors',i+1,'/',len(keys),flush=True)
flush()
for i,(old,names) in enumerate(shards,1):
 name=f'diffusion_pytorch_model-{i:05d}-of-{len(shards):05d}.safetensors'
 (out/'transformer'/old).rename(out/'transformer'/name)
 for k in names:weight_map[k]=name
(out/'transformer/diffusion_pytorch_model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total},'weight_map':weight_map},indent=2)+'\n')
assert changed>0,'Export unexpectedly equals teacher'
result={'status':'cpu_extracted_tensor_verified','checkpoint':str(checkpoint.relative_to(root)),'step':4000,'role':'student','ema':False,'tensor_count':len(keys),'changed_from_teacher':changed,'tensor_bytes':total,'shards':len(shards),'all_finite':True,'saved_tensors_equal_dcp':True,'source_provenance':provenance,'mapping_source_sha256':hashlib.sha256(mapping_source.read_bytes()).hexdigest(),'tensor_sha256':hashes,'gpu_inference':'pending','strict_reload':'pending'}
(out/'student_export_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
(evidence/'export-result.json').write_text(json.dumps(result,indent=2)+'\n')
print('EXPORTED',out,'tensors',len(keys),'changed',changed,flush=True)
