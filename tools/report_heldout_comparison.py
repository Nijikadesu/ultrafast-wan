"""Render separate efficiency and quality tables from completed v2 evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    if not parser.parse_args().execute:
        print('Plan: verify evidence and render efficiency / quality report')
        return
    out=ROOT/'runs/heldout-eval-v2'
    efficiency=json.loads((out/'efficiency.json').read_text())
    quality=json.loads((out/'quality-summary.json').read_text())
    protocol=json.loads((out/'protocol.json').read_text())
    for name,digest in protocol['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    lock=json.loads((out/'quality-implementation-lock.json').read_text())
    for name,digest in lock['files'].items():
        path=Path(name)
        if not path.is_absolute(): path=ROOT/path
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, name
    hardware=[]
    for step in (1,2,4,10):
        for variant in ('baseline','optimized'):
            folder=out/variant/f'steps-{step}'
            data=json.loads((folder/'results.json').read_text())
            assert data['status']=='completed' and len(data['results'])==64
            assert [(r['prompt_index'],r['seed']) for r in data['results']]==[(i,s) for i in range(32) for s in (2026,2027)]
            hardware.append(json.loads((folder/'hardware.json').read_text()))
    assert all(x==hardware[0] for x in hardware), 'Different hardware; comparison not accepted'
    scored=json.loads((out/'quality.json').read_text())
    assert len(scored['results'])==256
    lines=['# 不同步数下的推理效率与视频质量','',
           '各步数均采用第 4,000 轮的非 EMA 学生模型。每条路径在同一设备上运行 32 条提示词，每条使用两个种子。', '',
           '## 原始路径与融合路径的推理效率','',
           '原始路径与 VAE activation/layout + DiT residual 融合路径分别在独立进程测量。同步请求时间包含 T5、DiT、VAE 和 MP4 写出，排除加载、首次预热与质量评分。未改变步数、分辨率、帧数或权重。','',
           '| 步数 | 原始中位数 s | 优化中位数 s | 加速比 | 原始 P95 s | 优化 P95 s | 原始/优化峰值 GiB | 优化视频/分钟 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    csv_rows=[]
    for step in ('1','2','4','10'):
        e=efficiency[step];b=e['baseline'];o=e['optimized']
        lines.append(f"| {step} | {b['seconds']['median']:.3f} | {o['seconds']['median']:.3f} | {e['agent_speedup']:.3f}× | {b['seconds']['p95']:.3f} | {o['seconds']['p95']:.3f} | {b['peak_allocated_gib']:.2f} / {o['peak_allocated_gib']:.2f} | {e['videos_per_minute']:.2f} |")
        csv_rows.append({'steps':step,'baseline_median_s':b['seconds']['median'],'optimized_median_s':o['seconds']['median'],'agent_speedup':e['agent_speedup'],**{k:v['mean'] for k,v in quality[step].items()}})
    lines+=['','显存为 PyTorch peak allocated，不包含所有驱动开销。吞吐按串行平均请求耗时计算；这不是并发服务吞吐。加速比仅表示本次相邻原始/优化窗口的直接对照，不与训练加速相乘。','',
            '| 步数 | 原始/优化加载 s | 原始/优化首次请求 s |','| --- | ---: | ---: |']
    for step,e in efficiency.items():
        b=e['baseline'];o=e['optimized']
        lines.append(f"| {step} | {b['load_seconds']:.2f} / {o['load_seconds']:.2f} | {b['warmup_seconds']:.2f} / {o['warmup_seconds']:.2f} |")
    lines+=['','## 融合路径的视频质量','',
            '每段视频均匀抽取 16 帧。表中为均值及 95% prompt bootstrap 区间：2000 次重采样，保持同一 prompt 的两个 seed 在一起。','',
            '| 步数 | MUSIQ-SPAQ ↑ | CLIP 文本匹配 ↑ | CLIP 帧间一致性 ↑ |',
            '| --- | ---: | ---: | ---: |']
    def cell(m):
        lo,hi=m['prompt_bootstrap_mean_ci95']
        return f"{m['mean']:.4f} [{lo:.4f}, {hi:.4f}]"
    for step in ('1','2','4','10'):
        q=quality[step]
        lines.append(f"| {step} | {cell(q['musiq_spaq'])} | {cell(q['clip_cosine'])} | {cell(q['clip_temporal_cosine'])} |")
    lines+=['',
       'MUSIQ-SPAQ 评估逐帧技术画质，原分数除以 100；长边缩放至 512，bilinear、antialias=False。采用 [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) 0.1.14.1 的固定权重与实现，借鉴 [VBench imaging quality](https://vchitect.github.io/VBench-project/assets/vbench/VBench_paper.pdf)，本表使用自定义抽帧和留出集。', '',
       f"CLIP ViT-B/32 计算归一化余弦相似度。共有 {scored['clip_truncated_prompts']} 条提示词在 77 个 token 处截断。相邻采样帧的相似度也会随静止画面增多而上升。", '',
       '| 步数 | Laplacian 方差（描述性） | 相邻帧 RGB L1（运动/闪烁混合） |',
       '| --- | ---: | ---: |']
    for step,q in quality.items():
        lines.append(f"| {step} | {q['laplacian_variance']['mean']:.2f} | {q['temporal_l1']['mean']:.5f} |")
    lines+=['',
       '每个模型使用自己训练时的去噪步序列。相同提示词和随机种子用于配对比较。', '',
       '本地汇总见 `efficiency.json`、`quality-summary.json` 与 `comparison.csv`。', '']
    distribution=out/'teacher-distribution.json'
    if distribution.exists():
        dist=json.loads(distribution.read_text())
        lines+=['','## 相对 50 步 teacher 的分布距离','',
                '参考：原始 WanPipeline，50 步、CFG=3、flow shift=3，使用原始路径，与 student 使用相同 prompt、seed、77 帧、448×832、16 fps。Teacher 与 student 的采样策略不同，不是单纯只改变步数。', '',
                '| 优化 student 步数 | Teacher-reference frame FID ↓ | Teacher-reference FVD-16 ↓ |',
                '| --- | ---: | ---: |']
        for step,values in dist['scores'].items():
            lines.append(f"| {step} | {values['teacher_frame_fid']:.3f} | {values['teacher_fvd16']:.3f} |")
        lines+=['','每组 64 视频，均匀抽取 16 帧。FID 使用 pytorch-fid 0.3.0 的 2048 维 Inception 特征，每组 1024 帧；这些帧存在视频内相关性，不能当成 1024 个独立视频。FVD 使用 Kinetics-400 I3D TorchScript 特征、224×224 双线性缩放、[-1,1] 输入。特征维度、模型 revision/hash、抽帧和原始特征均归档。', '',
                '这些分数表示接近 teacher 的程度，不代表接近真实视频。每组只有 64 段，属于小样本探索性结果，不宜据微小差异做强排名，也不与其他数据集或不同 FVD 帧数/预处理的分数横向比较。证据：`teacher-protocol.json`、`distribution-models.json`、`teacher-distribution.json` 与 `distribution-features-*.npz`。','']
    target=out/'comparison.md'
    fidelity=out/'fidelity.md'
    target.write_text('\n'.join(lines)+(fidelity.read_text() if fidelity.is_file() else ''))
    with (out/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    receipt={'status':'completed','videos':512,'optimized_quality_scores':256,'hardware_equal':True,
             'frozen_inputs_unchanged':True,'files':{name:hashlib.sha256((out/name).read_bytes()).hexdigest()
             for name in ('protocol.json','quality.json','quality-summary.json','efficiency.json','comparison.csv')}}
    write=out/'completion.json';write.write_text(json.dumps(receipt,indent=2)+'\n')
    print('Report written:',target)

if __name__=='__main__':
    main()
