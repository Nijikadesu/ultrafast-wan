#!/usr/bin/env python3
"""Run offline single-GPU UMT5 preprocessing on frozen, isolated prompt splits.

No training. All rows are checked by the CPU audit and a real trainer batch is
read before a split receives a successful embedding receipt.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ultrafast_wan.day1 import Context, TEXT_ENTRY, is_converted_teacher, require_project_write_path
ACTIVE_MANIFEST = None
ACTIVE_LOCK = None


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def entry(path, **kwargs):
    return {"path": str(path.relative_to(ROOT)), "size": path.stat().st_size, "sha256": sha(path), **kwargs}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def checked_destinations(root, splits):
    output = require_project_write_path(root, root / "artifacts/data/formal-v1", "embedding root")
    for split in splits:
        require_project_write_path(root, output / split, "embedding split")
    lock = require_project_write_path(root, output / ".preprocess.lock", "embedding lock")
    return output, lock


def checked_model(root, value):
    model = require_project_write_path(root, root / value, "teacher model")
    if not is_converted_teacher(root, model):
        raise RuntimeError("Formal embeddings require the locked native-conversion-v1 teacher")
    return model


def validate_prompt_manifest(manifest_path):
    data = json.loads(manifest_path.read_text())
    if data.get("schema_version") != 1 or data.get("status") != "frozen" or data.get("dataset_version") != "formal-v1":
        raise RuntimeError("Expected frozen formal-v1 prompt manifest")
    identities = []
    for split, count in (("train", 5000), ("dev", 8), ("final-test", 32)):
        item = data["splits"][split]
        path = require_project_write_path(ROOT, ROOT / item["prompts"]["path"], "prompt file")
        prompts = path.read_text().splitlines()
        if (item["count"] != count or len(prompts) != count or len(set(prompts)) != count
                or path.stat().st_size != item["prompts"]["size"] or sha(path) != item["prompts"]["sha256"]):
            raise RuntimeError("Prompt file count, size or hash differs from its frozen manifest")
        identities.append(set(prompts))
    if any(identities[i] & identities[j] for i in range(3) for j in range(i)):
        raise RuntimeError("Cross-split prompt leakage")
    return data


def main(argv=None):
    global ACTIVE_MANIFEST, ACTIVE_LOCK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["all", "train", "dev", "final-test"], default="all")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/protocol/formal-v1/manifest.json")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/formal-embeddings-20261201")
    parser.add_argument("--samples-per-file", type=int, default=64)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    splits = ["train", "dev", "final-test"] if args.split == "all" else [args.split]
    if not 1 <= args.samples_per_file <= 128:
        parser.error("--samples-per-file must be within 1..128 for bounded writer memory")
    run = require_project_write_path(ROOT, args.run_dir, "run directory")
    if not args.execute:
        print(json.dumps({"status": "planned", "splits": splits, "manifest": str(args.manifest),
                          "output_root": "artifacts/data/formal-v1", "single_gpu": True,
                          "encoder": "locked normal-Wan UMT5 FP32", "stored_shape": [512, 4096],
                          "samples_per_file": args.samples_per_file, "training_started": False}, indent=2))
        return 0
    manifest_path = args.manifest.resolve()
    require_project_write_path(ROOT, manifest_path, "dataset manifest")
    manifest = validate_prompt_manifest(manifest_path)
    if run.exists():
        raise RuntimeError("Preserve existing run evidence; select a fresh --run-dir")
    output_root, lock = checked_destinations(ROOT, splits)
    model = checked_model(ROOT, os.environ.get("UF_MODEL_PATH", "artifacts/models/Wan2.1-T2V-1.3B-Diffusers"))
    planned_rows = sum(manifest["splits"][split]["count"] for split in splits)
    if shutil.disk_usage(ROOT).free < planned_rows * 512 * 4096 * 4 + 4 * 1024**3:
        raise RuntimeError("Insufficient filesystem free space for uncompressed payload plus margin")
    for split in splits:
        if (output_root / split).exists():
            raise RuntimeError("Preserve existing embedding output: " + split)
    output_root.mkdir(parents=True, exist_ok=True)
    with lock.open("x") as stream:
        stream.write(str(os.getpid()) + "\n")
    ACTIVE_LOCK = lock
    run.mkdir(parents=True)
    summary = {"schema_version": 1, "status": "running", "dataset_manifest": entry(manifest_path),
               "started_utc": datetime.now(timezone.utc).isoformat(), "splits": {}, "is_training": False}
    dump(run / "manifest.json", summary)
    ACTIVE_MANIFEST = run / "manifest.json"
    for split in splits:
        output = output_root / split
        os.environ["UF_TEXT_DATA"] = str(output)
        os.environ["UF_RUN_DIR"] = str(run / split)
        ctx = Context(argparse.Namespace(execute=True))
        if ctx.model != model or not is_converted_teacher(ROOT, ctx.model):
            raise RuntimeError("Selected teacher changed during formal preprocessing")
        ctx.verify(model=ctx.model)
        (run / split).mkdir(exist_ok=True)
        prompts = ROOT / manifest["splits"][split]["prompts"]["path"]
        command = [ctx.python, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
                   str(ctx.upstream / TEXT_ENTRY), "--model_path", str(ctx.model),
                   "--data_merge_path", str(prompts), "--preprocess_task", "text_only",
                   "--preprocess_video_batch_size", "1", "--dataloader_num_workers", "0",
                   "--output_dir", str(output), "--samples_per_file", str(args.samples_per_file),
                   "--flush_frequency", str(args.samples_per_file), "--text_max_length", "512",
                   "--max_height", "448", "--max_width", "832", "--num_frames", "77",
                   "--num_latent_t", "20", "--train_fps", "16", "--seed", "42",
                   "--video_length_tolerance_range", "5"]
        inputs = {"schema_version": 1, "split": split, "command": command,
                  "dataset_manifest": entry(manifest_path), "prompts": entry(prompts),
                  "model_manifest": entry(ROOT / "configs/wan_converted_assets.json"),
                  "model_path": str(ctx.model.relative_to(ROOT)),
                  "model_receipt": entry(ctx.model / ".ultrafast-wan-assets.json"),
                  "source_provenance": ctx.source_provenance,
                  "controller_sha256": sha(Path(__file__)),
                  "reader_code_sha256": sha(ROOT / "tools/check_text_smoke.py")}
        dump(run / split / "inputs.json", inputs)
        ctx.run(command, "formal-text-" + split)
        audit_path = run / split / "reader-audit.json"
        ctx.run([ctx.python, str(ROOT / "tools/check_text_smoke.py"), "--data-root", str(output),
                 "--prompts", str(prompts), "--expected-rows", str(manifest["splits"][split]["count"]),
                 "--output", str(audit_path), "--execute"], "formal-reader-" + split, cwd=ROOT)
        audit = json.loads(audit_path.read_text())
        if audit.get("status") != "passed" or audit.get("dtype_counts") != {"float32": manifest["splits"][split]["count"]}:
            raise RuntimeError("Formal embedding audit must pass with the expected FP32 row count")
        files = [entry(Path(item["path"]), rows=item["rows"]) for item in audit["parquet_files"]]
        receipt = {"schema_version": 1, "status": "passed", "asset_variant": "native-conversion-v1",
                   "split": split, "data_root": str(output.relative_to(ROOT)),
                   "model_manifest": inputs["model_manifest"], "dataset_manifest": inputs["dataset_manifest"],
                   "model_path": inputs["model_path"], "model_receipt": inputs["model_receipt"],
                   "prompts": {**entry(prompts), "count": audit["row_count"]}, "parquet_files": files,
                   "validation": {**entry(audit_path), "status": "passed", "cpu_adapter": True},
                   "embedding_shape": [512, 4096], "dtype": "float32", "source_provenance": ctx.source_provenance,
                   "encoder_precision": "fp32 from locked normal-Wan pipeline",
                   "distributed_sampler_validated": False, "is_training": False,
                   "finished_utc": datetime.now(timezone.utc).isoformat()}
        dump(output / "embeddings-receipt.json", receipt)
        summary["splits"][split] = entry(output / "embeddings-receipt.json", rows=audit["row_count"])
        dump(run / "manifest.json", summary)
    summary.update(status="passed", finished_utc=datetime.now(timezone.utc).isoformat())
    dump(run / "manifest.json", summary)
    print("[passed] Isolated formal text splits encoded and audited; no training executed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        if ACTIVE_MANIFEST is not None:
            failed = json.loads(ACTIVE_MANIFEST.read_text())
            failed.update(status="failed", error_type=type(exc).__name__,
                          finished_utc=datetime.now(timezone.utc).isoformat())
            dump(ACTIVE_MANIFEST, failed)
        print("error:", str(exc), file=sys.stderr)
        raise SystemExit(2)
    finally:
        if ACTIVE_LOCK is not None:
            ACTIVE_LOCK.unlink(missing_ok=True)
