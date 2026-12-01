# 单卡完整 teacher 视频验收 — 2026-12-01

用户要求先完成单卡验证，四卡稍后安排。本次使用 native-conversion-v1，在 H100 GPU node 的一张 H100 上实际加载 UMT5、Wan1.3B DiT 与 VAE，生成一条视频。没有训练、RBA 或正式质量/性能 benchmark。

## 配置与实际执行

普通 WanPipeline，非 WanDMDPipeline。50 UniPC steps、CFG3、flow shift3、seed2026，77帧、448×832、16fps；prompt 是 smoke_validation 第一条 yellow sailboat 场景。DiT BF16、UMT5 FP32、VAE FP32加载/BF16decode，沿用 locked normal Wan 默认；compile/offload/TeaCache/VSA 均关闭。框架日志确认50次 unconditional CFG 计算，无缓存复用。

使用 [teacher 配置模板](../../configs/infer/teacher_reference.json)。模板的两个路径占位符需替换；本次完整渲染配置在 ignored runs/teacher-sanity-20261201/wan-teacher-sanity-r2.json。复现示例（新的输出目录，保留已有视频）：

```bash
source ${WORKSPACE_ROOT}/activate.sh
cd ${PROJECT_ROOT}
source scripts/activate_runtime.sh
python3 - <<'CONFIG'
import json, os
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT'])
run = root / 'runs/teacher-reference-new'
run.mkdir()  # existing directory refuses accidental overwrite
cfg = json.loads((root / 'configs/infer/teacher_reference.json').read_text())
cfg['generator']['model_path'] = os.environ['UF_MODEL_PATH']
cfg['request']['output']['output_path'] = str(run / 'teacher.mp4')
(run / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
CONFIG
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  "$UF_PYTHON" -m fastvideo.entrypoints.cli.main generate \
  --config "$PROJECT_ROOT/runs/teacher-reference-new/config.json"
```

原始 teacher 不是四步蒸馏 student，不能用 infer_student.sh 强制四步采样来替代本检查。

## 结果

实际命令 exit0，完成50步、VAE解码和H264 MP4保存，worker正常shutdown。全部77帧可解码，832×448、16fps，时长4.8125秒，文件942,402 bytes。

视频 SHA256：1df54ee019e1fe06a4b2ecd06f1437a815abbd46c758e30a4fb8a7c1f8be5c83。

像素检查所有帧非空，平均相邻帧绝对差约3.489/255；该数仅证明帧有变化，不代表运动质量评分。首/中/末帧人工查看：黄色帆船与蓝色水面场景连续，未见黑帧、噪声图或明显结构性失败。没有进行VBench或正式人工盲评。

框架报告首次请求端到端67.55秒（生成66.26秒、保存约1.26秒），不含模型初始化；包含首次kernel运行、仅一个prompt/seed，未预热/重复测量，不能作为warm P50或加速结论。启动/import/model-load日志独立保留。

## 首轮失败与修复

首轮在模型加载前被 compat.py 拒绝：schema接受 pipeline.preset/preset_version，但 VideoGenerator compatibility adapter 尚未实现支持。r2仅移除这两个元数据字段，显式实际采样/精度参数不变，按模型和 WanPipeline 自动选择实现。未修改上游源码、权重或容差；r1配置、输入hash、日志和exit1均保留。

## 证据与边界

ignored runs/teacher-sanity-20261201/ 保存 inputs.json/inputs-r2.json、两个配置/启动脚本、generate-r1.log/generate-r2.log、exit/exit-r2、video-validation.json、manifest.json、teacher-sanity.mp4 和 teacher-contact-sheet.png。

这验证了转换权重的完整单卡推理链路。训练 backward、optimizer更新、四rank通信/容量、DCP保存恢复与student四步导出视频仍未执行。下一阶段待用户安排四张H100后，按 [Day1](../DAY1.md) 推进20→40 smoke。
