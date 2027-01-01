#!/usr/bin/env python3
"""Dependency-free syntax, contract and documentation-link checks.

This command never installs packages, fetches assets or imports the GPU runtime.
"""
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", "third_party", ".runtime", ".venv", "artifacts", "runs", "__pycache__"}
REQUIRED = [
    "README.md", "README_zh.md", "LICENSE", "CONTRIBUTING.md", "SECURITY.md",
    "THIRD_PARTY_NOTICES.md", "CITATION.cff", "docs/INDEX.md", "docs/USAGE.md",
    "docs/ARCHITECTURE.md", "docs/EXPERIMENTS.md", "docs/HELDOUT_EVALUATION_V2.md",
    "docs/DAY1.md", "docs/ENVIRONMENT.md", "docs/SOURCES.md", "docs/STEP_ABLATION.md",
    "docs/TRAINING_ACCELERATION.md", "configs/runtime_versions.json",
    "rba/README.md", "rba/training/README.md", "rba/inference/README.md",
    "rba/training/protocol-development-v1.json", "tools/run_heldout_comparison.py",
    "tools/score_heldout_comparison.py", "tools/report_heldout_comparison.py",
    "configs/protocol.json", "configs/models.lock.json", "configs/upstreams.lock.json",
    "configs/run_manifest.example.json", "configs/train/day1_smoke.json", "configs/infer/day1_student.json",
    "scripts/day1/install_env.sh", "scripts/day1/preflight.sh", "scripts/day1/preprocess_text.sh",
    "scripts/day1/smoke_distill.sh", "scripts/day1/export_student.sh", "scripts/day1/infer_student.sh",
    "docs/DATA.md", "docs/TRAINING.md", "docs/NCCL.md",
    "configs/prompt_source.lock.json", "configs/formal_data.lock.json", "configs/formal_training_protocol.json",
    "configs/train/formal_dmd2.json", "src/ultrafast_wan/training.py",
    "scripts/preprocess_formal_text.sh", "scripts/train_distill.sh", "scripts/check_nccl.sh",
    "tools/prepare_formal_data.py", "tools/preprocess_formal_text.py", "tools/check_nccl.py",
    "docs/CLUSTER.md", "scripts/cluster/run_four_gpu_smoke.sh",
]


def files():
    # Prune generated trees before traversal: CUTLASS/model/cache directories
    # can contain thousands of files on a high-latency shared filesystem.
    for directory, subdirectories, names in os.walk(ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in SKIP]
        for name in names:
            path = Path(directory) / name
            if path.is_file():
                yield path


def main():
    errors = []
    counts = {"python": 0, "shell": 0, "json": 0, "markdown_links": 0}
    for name in REQUIRED:
        if not (ROOT / name).is_file():
            errors.append("Missing required file: " + name)
    for path in files():
        relative = str(path.relative_to(ROOT))
        try:
            if path.suffix == ".py":
                ast.parse(path.read_text(encoding="utf-8"), filename=relative)
                counts["python"] += 1
            elif path.suffix == ".sh" or relative == "scripts/git-bin/git":
                result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
                if result.returncode:
                    errors.append(relative + ": " + result.stderr.strip())
                counts["shell"] += 1
            elif path.suffix == ".json":
                json.loads(path.read_text(encoding="utf-8"))
                counts["json"] += 1
            elif path.suffix == ".md":
                for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                    target = target.strip().split(" ", 1)[0].strip("<>")
                    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target) or target.startswith("#"):
                        continue
                    target = unquote(target.split("#", 1)[0])
                    if target and not (path.parent / target).exists():
                        errors.append(relative + ": broken relative link: " + target)
                    counts["markdown_links"] += 1
        except (OSError, ValueError, SyntaxError) as exc:
            errors.append(relative + ": " + str(exc))
    try:
        protocol = json.loads((ROOT / "configs/protocol.json").read_text())
        assert protocol["geometry"] == {"num_frames": 77, "height": 448, "width": 832, "fps": 16, "num_latent_t": 20}
        assert protocol["student_sampling"]["timesteps"] == [1000, 750, 500, 250]
        assert protocol["student_sampling"]["guidance_scale"] == 1.0
        assert protocol["training"]["num_gpus"] == 4
        assert protocol["training"]["generator_update_interval"] == 5
        assert protocol["timing"]["student_steps"] == [1, 2, 4, 10]
        data = json.loads((ROOT / "configs/formal_data.lock.json").read_text())
        assert data["evaluation_seeds"] == protocol["data"]["quality_seeds"]
        assert protocol["timing"]["requests_per_variant"] == (
            protocol["data"]["final_test_prompts"] * len(data["evaluation_seeds"]))
        disclosure = ROOT / protocol["rba"]["disclosure"]
        assert disclosure == ROOT / "rba/README.md" and disclosure.is_file()
        assert protocol["rba"]["official_judge_run"] is False
        manifest = json.loads((ROOT / "configs/run_manifest.example.json").read_text())
        assert manifest["mode"] == "dry_run" and manifest["status"] == "planned"
        assert not manifest["metrics"] and manifest["rba"]["verdict"] == "not_run"
        lock = json.loads((ROOT / "configs/upstreams.lock.json").read_text())
        assert all(re.fullmatch(r"[0-9a-f]{40}", repo["commit"]) for repo in lock["repositories"])
        agent = [row for row in lock["repositories"] if row["name"] == protocol["rba"]["method"]]
        assert len(agent) == 1 and agent[0]["commit"] in disclosure.read_text(encoding="utf-8")
        for page in ("README.md", "README_zh.md"):
            assert "(rba/README.md)" in (ROOT / page).read_text(encoding="utf-8")
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        errors.append("Protocol/template contract failed: " + (str(exc) or "unexpected value"))
    if errors:
        for error in errors:
            print("ERROR: " + error, file=sys.stderr)
        return 1
    print("Static checks passed: " + ", ".join("{}={}".format(k, v) for k, v in counts.items()))
    print("Scope: repository syntax/contracts/links only; this command does not verify GPU runtime or performance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
