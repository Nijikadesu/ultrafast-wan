"""Teacher-reference frame FID and I3D FVD-16; descriptive small-sample protocol."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]

def frechet(x,y):
    import numpy as np
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    mx,my=x.mean(0),y.mean(0)
    a=(x-mx)/np.sqrt(len(x)-1);b=(y-my)/np.sqrt(len(y)-1)
    # Exact low-rank Gaussian covariance formula, stable with N < feature dimension.
    cross=np.linalg.svd(a @ b.T,compute_uv=False).sum()
    value=float(np.sum((mx-my)**2)+np.sum(a*a)+np.sum(b*b)-2*cross)
    assert value>=-1e-6 and np.isfinite(value)
    return max(0.,value)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    if not parser.parse_args().execute:
        print('Plan: 64 teacher + 256 optimized videos; FID 2048D / I3D FVD-16; no training')
        return
    out=ROOT/'runs/heldout-eval-v2'
    assert not (out/'teacher-distribution.json').exists()
    protocol=json.loads((out/'teacher-protocol.json').read_text())
    for name,digest in protocol['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    sys.path.insert(0,str(ROOT/'artifacts/evaluation/python'))
    import av
    import numpy as np
    import torch
    import torch.nn.functional as F
    import pynvml as nv
    from pytorch_fid.inception import InceptionV3
    torch.set_num_threads(1);nv.nvmlInit()
    handle=nv.nvmlDeviceGetHandleByIndex(0)
    assert not nv.nvmlDeviceGetComputeRunningProcesses(handle),'GPU busy'
    import scipy.linalg
    rng=np.random.default_rng(2026);x=rng.normal(size=(12,4));y=rng.normal(size=(13,4))
    reference=np.sum((x.mean(0)-y.mean(0))**2)+np.trace(np.cov(x,rowvar=False)+np.cov(y,rowvar=False)-2*scipy.linalg.sqrtm(np.cov(x,rowvar=False)@np.cov(y,rowvar=False)).real)
    assert abs(frechet(x,y)-reference)<1e-8 and frechet(x,x)<1e-8
    spec=json.loads((out/'distribution-models.json').read_text())
    assert hashlib.sha256(Path(spec['file']).read_bytes()).hexdigest()==spec['sha256']
    inception=InceptionV3([3]).eval().cuda()
    i3d=torch.jit.load(spec['file'],map_location='cuda').eval()
    folders={'teacher':out/'teacher/steps-50',**{str(s):out/'optimized'/f'steps-{s}' for s in (1,2,4,10)}}
    features={};selected=set(protocol['frame_indices']);evidence=[]
    with torch.inference_mode():
        for label,folder in folders.items():
            data=json.loads((folder/'results.json').read_text())
            assert data['status']=='completed' and len(data['results'])==64
            fid=[];fvd=[]
            for row in data['results']:
                path=folder/(row['name']+'.mp4')
                assert hashlib.sha256(path.read_bytes()).hexdigest()==row['video_sha256']
                frames=[]
                with av.open(str(path)) as c:
                    for index,frame in enumerate(c.decode(video=0)):
                        if index in selected:frames.append(frame.to_ndarray(format='rgb24'))
                assert len(frames)==16 and index==76
                tensor=torch.from_numpy(np.stack(frames)).permute(0,3,1,2).cuda().float()/255
                image_features=[]
                for chunk in tensor.split(4):
                    image_features.append(inception(chunk)[0].flatten(1).cpu().numpy())
                fid.append(np.concatenate(image_features))
                clip=F.interpolate(tensor*2-1,size=(224,224),mode='bilinear',align_corners=False).permute(1,0,2,3).unsqueeze(0).contiguous()
                with torch.jit.fuser('none'):
                    video_features=i3d(clip,rescale=False,resize=False,return_features=True).reshape(1,-1)
                fvd.append(video_features.cpu().numpy())
                evidence.append({'model':label,'name':row['name'],'sha256':row['video_sha256']})
                print('FEATURES',label,row['name'],flush=True)
            features[label]={'fid':np.concatenate(fid),'fvd':np.concatenate(fvd)}
            assert features[label]['fid'].shape==(1024,2048)
            assert features[label]['fvd'].shape[0]==64
            np.savez(out/f'distribution-features-{label}.npz',**features[label])
    assert all(np.isfinite(v).all() for f in features.values() for v in f.values())
    scores={label:{'teacher_frame_fid':frechet(f['fid'],features['teacher']['fid']),
                   'teacher_fvd16':frechet(f['fvd'],features['teacher']['fvd'])}
            for label,f in features.items() if label!='teacher'}
    result={'status':'completed','scores':scores,'reference':'50-step teacher, not real videos',
            'videos_per_set':64,'frames_per_video':16,'fid_feature_dim':2048,
            'fvd_feature_dim':features['teacher']['fvd'].shape[1],
            'limitations':'small sample; correlated frames; custom prompt set; not comparable to real-data benchmark scores',
            'inputs':evidence,'protocol':protocol}
    (out/'teacher-distribution.json').write_text(json.dumps(result,indent=2)+'\n')
    nv.nvmlShutdown()
    print(json.dumps(scores,indent=2))

if __name__=='__main__':main()
