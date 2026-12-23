"""Wait for students, generate teacher references, then score serially."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--student-pid',type=int)
    args=parser.parse_args()
    print('Plan: wait students -> metric CPU preflight -> teacher 50 steps -> FID/FVD -> MUSIQ/CLIP -> report -> PSNR/SSIM',flush=True)
    if not args.execute:return
    out=ROOT/'runs/heldout-eval-v2'
    lock=(out/'teacher-queue.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=time.monotonic()+4*3600
    while not (out/'generation-complete.json').exists():
        if args.student_pid:os.kill(args.student_pid,0)
        if time.monotonic()>deadline:raise TimeoutError('Students did not complete')
        time.sleep(5)
    assert (out/'distribution-models.json').exists(),'Metric assets not prepared'
    protocol=json.loads((out/'teacher-protocol.json').read_text())
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',
             FASTVIDEO_ATTENTION_BACKEND='FLASH_ATTN',FASTVIDEO_FA4='0')
    stages=[('metric-preflight','tools/check_distribution_models.py'),
            ('teacher-generate','tools/evaluate_teacher_reference.py'),
            ('teacher-distribution','tools/score_teacher_distribution.py'),
            ('score','tools/score_heldout_comparison.py'),
            ('report','tools/report_heldout_comparison.py'),
            ('fidelity','tools/score_acceleration_fidelity.py')]
    commands=[]
    for label,script in stages:
        for name,digest in protocol['sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
        cmd=[sys.executable,str(ROOT/script),'--execute']
        commands.append(cmd)
        (out/'teacher-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        print('START',label,flush=True)
        with (out/(label+'.log')).open('x') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('COMPLETE',label,flush=True)
    (out/'teacher-queue-complete.json').write_text(json.dumps({'status':'completed','stages':[x[0] for x in stages]})+'\n')

if __name__=='__main__':main()
