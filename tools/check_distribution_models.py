"""CPU-only fixed-shape model and weight validation before teacher generation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true')
    if not p.parse_args().execute:
        print('Plan: CPU I3D and FID forward/finite/shape checks');return
    sys.path.insert(0,str(ROOT/'artifacts/evaluation/python'))
    import torch
    from pytorch_fid.inception import InceptionV3
    torch.set_num_threads(1)
    out=ROOT/'runs/heldout-eval-v2'
    spec=json.loads((out/'distribution-models.json').read_text())
    assert hashlib.sha256(Path(spec['file']).read_bytes()).hexdigest()==spec['sha256']
    model=torch.jit.load(spec['file'],map_location='cpu').eval()
    fid=InceptionV3([3]).eval()
    with torch.inference_mode():
        video=model(torch.zeros(1,3,16,224,224),rescale=False,resize=False,return_features=True)
        image=fid(torch.zeros(1,3,448,832))[0].flatten(1)
    assert torch.isfinite(video).all() and video.numel()==400
    assert image.shape==(1,2048) and torch.isfinite(image).all()
    weights=Path(torch.hub.get_dir())/'checkpoints/pt_inception-2015-12-05-6726825d.pth'
    digest=hashlib.sha256(weights.read_bytes()).hexdigest();assert digest.startswith('6726825d')
    result={'status':'passed','i3d_features':400,'fid_features':2048,'fid_weight_sha256':digest,'i3d_weight_sha256':spec['sha256'],'device':'cpu'}
    (out/'distribution-preflight.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
