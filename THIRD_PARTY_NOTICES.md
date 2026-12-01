# Third-party software and models

The MIT license in this repository covers original project code and documentation. It does not relicense upstream code, pretrained weights, datasets, or generated third-party assets.

Source repositories are referenced by immutable commits in `configs/upstreams.lock.json`. They are not vendored in the initial scaffold; optional checkouts live in ignored `third_party/`. Read and retain each upstream's license before redistribution. Pin changes require an explicit compatibility check and a new experiment baseline.

| Component | Upstream | Project use |
|---|---|---|
| Wan2.1 and pretrained model | https://github.com/Wan-Video/Wan2.1 | Model and original generation reference |
| FastVideo | https://github.com/hao-ai-lab/FastVideo | Training, preprocessing, DCP export and inference |
| ResearchBoost-Agent | https://github.com/DAGroup-PKU/ResearchBoost-Agent | Independent optimization and verification tasks |
| FlashAttention | https://github.com/Dao-AILab/flash-attention | Fused attention runtime |
| SageAttention | https://github.com/thu-ml/SageAttention | Optional inference comparison |
| VBench | https://github.com/Vchitect/VBench | Quality subset evaluation |

Model and dataset revisions, provenance and licenses must be recorded before an experiment. The model lock intentionally remains unresolved until the operator has acquired and verified the local snapshot. Do not infer model ownership or redistribute credentials. Cite Wan, DMD2 and the actual upstream implementations in the technical report.
