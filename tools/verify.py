#!/usr/bin/env python3
"""Run CPU-only repository checks without make or installed dependencies."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", action="store_true", help="Preview installation, preparation, training and evaluation plans")
    args = parser.parse_args()
    commands = [[sys.executable, "tools/check_repo.py"], [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]]
    if args.plans:
        commands.extend([["bash", "scripts/day1/" + name + ".sh"] for name in
                         ("install_env", "preflight", "preprocess_text", "smoke_distill", "export_student", "infer_student")])
        commands.extend([[sys.executable, "tools/prepare_formal_data.py", action] for action in ("fetch", "build")])
        commands.extend([["bash", "scripts/" + name + ".sh"] for name in
                         ("preprocess_formal_text", "check_nccl", "train_distill")])
        commands.append(["bash", "scripts/cluster/run_four_gpu_smoke.sh"])
        commands.append(["bash", "scripts/train_step_ablation.sh", "--order", "1"])
        commands.append(["bash", "scripts/train_step_ablation_4gpu.sh"])
        commands.extend([[sys.executable, "tools/export_ablation_student.py", "--steps", step]
                         for step in ("1", "2", "10")])
        commands.extend([[sys.executable, "tools/" + tool + ".py"] for tool in
                         ("run_heldout_comparison", "score_heldout_comparison", "report_heldout_comparison",
                          "score_acceleration_fidelity", "build_evaluation_figures", "export_evaluation_frames")])
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for command in commands:
        print("[verify] " + " ".join(command), flush=True)
        result = subprocess.run(command, cwd=ROOT, env=env)
        if result.returncode:
            return result.returncode
    print("Repository verification complete; no environment installation or GPU execution.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
