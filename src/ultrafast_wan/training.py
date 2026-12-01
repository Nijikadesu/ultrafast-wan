#!/usr/bin/env python3
"""Fail-closed formal DMD2 launcher; default plans use only the standard library."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import fcntl
import math
import json
import os
from pathlib import Path
import re
import selectors
import shlex
import signal
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode = True
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultrafast_wan.day1 import (RECIPE, TIMESTEPS, is_converted_teacher,
                               require_complete_checkpoint, require_verified_teacher_receipt)
from ultrafast_wan.source_checks import verify_source

class TrainingError(RuntimeError):
    pass

def fail(message):
    raise TrainingError(message)

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def path_in_project(root, value, label="path"):
    path = Path(value)
    lexical = path if path.is_absolute() else root / path
    resolved = lexical.resolve()
    if resolved == root or root not in resolved.parents:
        fail(label + " must resolve inside PROJECT_ROOT")
    current = root
    try:
        relative = lexical.absolute().relative_to(root)
    except ValueError:
        fail(label + " is outside PROJECT_ROOT")
    for part in relative.parts:
        if part in (".", ".."):
            fail(label + " contains traversal")
        current /= part
        if current.is_symlink():
            fail(label + " may not traverse symlinks")
    return resolved

def read_json(path):
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        fail("Unreadable JSON: " + str(path) + " (" + type(exc).__name__ + ")")
    if not isinstance(value, dict):
        fail("Expected JSON object: " + str(path))
    return value

def checked_file(root, entry, label):
    if not isinstance(entry, dict):
        fail(label + " needs path and sha256")
    name, digest = entry.get("path"), entry.get("sha256")
    if not isinstance(name, str) or not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
        fail(label + " needs a real path and SHA256")
    path = path_in_project(root, name, label)
    if not path.is_file() or sha256(path) != digest:
        fail(label + " file missing or SHA256 changed: " + str(path))
    return path

def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("x") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)

def validate_overlay(config):
    expected_roles = {"student": True, "teacher": False, "critic": True}
    if set(config.get("models", {})) != set(expected_roles):
        fail("Declare exactly student, teacher and critic")
    for role, trainable in expected_roles.items():
        model = config["models"][role]
        if model.get("_target_") != "fastvideo.train.models.wan.WanModel" or model.get("trainable") is not trainable:
            fail("Incorrect original-base role contract: " + role)
        if any(key in model for key in ("lora", "lora_path", "checkpoint_path")):
            fail("Baseline may not warm-start or add LoRA")
    required = {"_target_": "fastvideo.train.methods.distribution_matching.dmd2.DMD2Method",
                "rollout_mode": "simulate", "generator_update_interval": 5,
                "real_score_guidance_scale": 4.5, "dmd_denoising_steps": TIMESTEPS}
    if any(config.get("method", {}).get(k) != v for k, v in required.items()):
        fail("Locked dense four-step DMD2 method changed")
    training = config.get("training", {})
    expected_dist = {"num_gpus": 4, "sp_size": 1, "tp_size": 1,
                     "hsdp_replicate_dim": 1, "hsdp_shard_dim": 4}
    if any(training.get("distributed", {}).get(k) != v for k, v in expected_dist.items()):
        fail("Need four GPUs, HSDP shard4, SP1/TP1")
    expected_data = {"preprocessed_data_type": "text_only", "num_latent_t": 20,
                     "num_height": 448, "num_width": 832, "num_frames": 77,
                     "train_batch_size": 1, "training_cfg_rate": 0.0}
    if any(training.get("data", {}).get(k) != v for k, v in expected_data.items()):
        fail("Text-only workload/batch changed")
    if training.get("loop", {}).get("gradient_accumulation_steps") != 1:
        fail("Need accumulation1")
    if training.get("model", {}).get("enable_torch_compile") is not False:
        fail("FA3 baseline keeps training compile off")
    if training.get("checkpoint", {}).get("require_complete_training_checkpoint") is not True:
        fail("Need complete resumable DCP checkpoints")
    period = training.get("checkpoint", {}).get("training_state_checkpointing_steps")
    if type(period) is not int or period <= 0:
        fail("Positive checkpoint cadence is required for pinned save_final")
    validation = config.get("callbacks", {}).get("validation", {})
    if (validation.get("pipeline_target") != "fastvideo.pipelines.basic.wan.wan_dmd_pipeline.WanDMDPipeline"
            or validation.get("guidance_scale") != 1.0 or validation.get("sampling_steps") != [4]
            or validation.get("sampling_timesteps") != TIMESTEPS or validation.get("num_frames") != 77):
        fail("Validation needs the CFG-free four-step DMD sampler")
    if config.get("pipeline", {}).get("flow_shift") != 8:
        fail("Need student flow shift8")

def validate_protocol(root, protocol, overlay_path, receipt_path, steps):
    if (protocol.get("schema_version") != 1 or protocol.get("scope") != "formal-training"
            or protocol.get("status") != "ready" or not protocol.get("protocol_version")):
        fail("Independent formal-training protocol must be ready; draft is plan-only")
    if protocol.get("asset_variant") != "native-conversion-v1":
        fail("Need frozen native-conversion-v1 base")
    if checked_file(root, protocol.get("overlay"), "protocol overlay") != overlay_path:
        fail("Protocol binds another overlay")
    if checked_file(root, protocol.get("data_receipt"), "protocol data receipt") != receipt_path:
        fail("Protocol binds another embedding receipt")
    training = protocol.get("training", {})
    if (training.get("generator_update_interval") != 5 or type(training.get("max_outer_iterations")) is not int
            or not 1 <= steps <= training["max_outer_iterations"]):
        fail("Total outer iterations exceed frozen target")
    budget = protocol.get("budget", {})
    if budget.get("status") != "estimated_from_smoke":
        fail("Budget must be estimated from actual smoke costs; pending is plan-only")
    for key in ("max_wall_hours", "max_gpu_hours"):
        if type(budget.get(key)) not in (float, int) or not math.isfinite(budget[key]) or budget[key] <= 0:
            fail("Need positive " + key)
    checked_file(root, budget.get("basis"), "measured smoke budget basis")
    return min(float(budget["max_wall_hours"]), float(budget["max_gpu_hours"]) / 4) * 3600

def validate_data(root, protocol, receipt_path):
    receipt = read_json(receipt_path)
    if (receipt.get("schema_version") != 1 or receipt.get("status") != "passed" or receipt.get("split") != "train"
            or receipt.get("asset_variant") != "native-conversion-v1"
            or receipt.get("embedding_shape") != [512, 4096] or receipt.get("dtype") != "float32"):
        fail("Need passed FP32[512,4096] native-conversion-v1 embedding receipt")
    if checked_file(root, receipt.get("model_manifest"), "embedding model manifest") != root / "configs/wan_converted_assets.json":
        fail("Embeddings bind another teacher manifest")
    manifest_path = checked_file(root, receipt.get("dataset_manifest"), "embedding dataset manifest")
    if checked_file(root, protocol.get("dataset_manifest"), "protocol dataset manifest") != manifest_path:
        fail("Protocol/embeddings bind different datasets")
    manifest = read_json(manifest_path)
    if (manifest.get("schema_version") != 1 or manifest.get("status") != "frozen"
            or manifest.get("dataset_version") != protocol.get("dataset_version")):
        fail("Prompt dataset must be frozen/version matched")
    prompts = receipt.get("prompts", {})
    prompt_path = checked_file(root, prompts, "training prompts")
    count = prompts.get("count")
    if type(count) is not int or count <= 8:
        fail("Need an independent non-smoke train split/count")
    splits = manifest.get("splits", {})
    if splits.get("train", {}).get("count") != count:
        fail("Train manifest/embedding counts differ")
    frozen_prompts = splits.get("train", {}).get("prompts")
    if (checked_file(root, frozen_prompts, "frozen train prompts") != prompt_path
            or frozen_prompts["sha256"] != prompts["sha256"]
            or len(prompt_path.read_text().splitlines()) != count):
        fail("Embedding prompts differ from the frozen training prompt file")
    dev_path = checked_file(root, splits.get("dev", {}).get("validation_json"), "dev validation JSON")
    dev = read_json(dev_path).get("data")
    if (not isinstance(dev, list) or len(dev) != splits.get("dev", {}).get("count")
            or not dev or any(not isinstance(r, dict) or not isinstance(r.get("caption"), str) for r in dev)):
        fail("Dev validation JSON differs from frozen split")
    dev_prompts = checked_file(root, splits.get("dev", {}).get("prompts"), "frozen dev prompts")
    if [row["caption"] for row in dev] != dev_prompts.read_text().splitlines():
        fail("Dev JSON captions differ from frozen dev text")
    audit = receipt.get("validation", {})
    audit_path = checked_file(root, audit, "formal reader audit")
    if audit.get("status") != "passed" or audit.get("cpu_adapter") is not True:
        fail("Need passed CPU actual-reader audit")
    audited = read_json(audit_path)
    reader = audited.get("trainer_reader", {})
    if (audited.get("status") != "passed" or audited.get("row_count") != count
            or audited.get("dtype_counts") != {"float32": count} or audited.get("data_root_unchanged") is not True
            or type(reader.get("real_batches_read")) is not int or reader["real_batches_read"] < 1
            or reader.get("batch_shape") != [1,512,4096] or reader.get("batch_dtype") != "torch.float32"
            or reader.get("mask_shape") != [1,512]
            or reader.get("values_bitwise_equal_to_decoded_row") is not True
            or reader.get("cpu_world_rank_adapter") != {"world_size":1,"sp_world_size":1,"rank":0}):
        fail("Actual reader audit contents do not establish expected rows/dtype/real batch/immutability")
    data_root = path_in_project(root, receipt.get("data_root", ""), "data_root")
    files = receipt.get("parquet_files")
    if not isinstance(files, list) or not files:
        fail("Receipt must enumerate every Parquet")
    seen, rows = set(), 0
    for entry in files:
        path = checked_file(root, entry, "Parquet")
        if data_root not in path.parents or path.suffix != ".parquet" or path in seen:
            fail("Parquets must be unique children of data_root")
        if type(entry.get("size")) is not int or path.stat().st_size != entry["size"]:
            fail("Parquet size changed")
        if type(entry.get("rows")) is not int or entry["rows"] <= 0:
            fail("Need positive verified row count")
        seen.add(path)
        rows += entry["rows"]
    if {p.resolve() for p in data_root.rglob("*.parquet")} != seen or rows != count:
        fail("Parquet set/row count changed or unlisted shard leaked into training")
    expected_audit = {(str(path_in_project(root, item["path"])), item["sha256"], item["rows"]) for item in files}
    actual_audit = {(str(path_in_project(root, item["path"])), item["sha256"], item["rows"])
                    for item in audited.get("parquet_files", [])}
    if actual_audit != expected_audit or len(audited.get("parquet_files", [])) != len(files):
        fail("Reader audit does not bind the actual training Parquet inventory")
    return receipt, manifest, data_root, dev_path

def remaining_budget(run_dir, total_seconds):
    consumed = 0.0
    for path in sorted((Path(run_dir) / "attempts").glob("*/receipt.json")):
        receipt = read_json(path)
        elapsed = receipt.get("wall_seconds")
        if (receipt.get("status") not in ("succeeded", "failed", "interrupted")
                or type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0):
            fail("Prior attempt cost is unfinished/invalid; audit it before resuming: " + str(path))
        consumed += float(elapsed)
    remaining = total_seconds - consumed
    if remaining <= 0:
        fail("Cumulative formal-run wall/GPU-hour budget exhausted")
    return remaining, consumed


def complete_checkpoint(path, expected_step):
    require_complete_checkpoint(path, expected_step)
    if (path / ".complete").read_text() != "complete\n":
        fail("Checkpoint publication marker incomplete")
    if {p.name for p in path.glob("rng_state_rank*.pt")} != {"rng_state_rank%d.pt" % r for r in range(4)}:
        fail("Need exactly four RNG states")
    shards = list((path / "dcp").glob("*.distcp"))
    if not shards or any(not p.is_file() or p.stat().st_size == 0 for p in shards):
        fail("Need nonempty DCP state shards")

def validate_smoke(root, report_path):
    report = read_json(report_path)
    if (report.get("schema_version") != 1 or report.get("check") != "dmd2_training_to_inference"
            or report.get("passed") is not True or report.get("world_size") != 4
            or report.get("start_step") != 20 or report.get("resumed_total_step") != 40):
        fail("Need real four-rank 20-to-40 smoke acceptance")
    checkpoint = path_in_project(root, report.get("checkpoint", {}).get("path", ""), "smoke checkpoint")
    complete_checkpoint(checkpoint, 40)
    checkpoint_config = read_json(checkpoint / "metadata.json").get("config", {})
    validate_overlay(checkpoint_config)
    base = path_in_project(root, os.environ.get("UF_MODEL_PATH", "artifacts/models/Wan2.1-T2V-1.3B-Diffusers"), "smoke base")
    if any(Path(checkpoint_config["models"][role]["init_from"]).resolve() != base
           for role in ("student", "teacher", "critic")):
        fail("Smoke must initialize all roles from this original base")
    cost = report.get("cost", {})
    if cost.get("status") != "measured" or any(type(cost.get(k)) not in (int, float) or not math.isfinite(cost[k]) or cost[k] <= 0 for k in ("wall_seconds", "gpu_hours")):
        fail("Smoke cost must be measured before estimating formal budget")
    commands = report.get("commands", {})
    for action in ("train", "resume", "export", "infer"):
        record = read_json(checked_file(root, commands.get(action), "smoke " + action))
        if record.get("status") != "succeeded" or record.get("returncode") != 0:
            fail("Smoke command failed: " + action)
        command = record.get("command", [])
        if not isinstance(command, list):
            fail("Malformed smoke command")
        if action in ("train", "resume") and "--nproc_per_node=4" not in command:
            fail("Smoke did not use four ranks")
        if action == "resume":
            flag = "--training.checkpoint.resume_from_checkpoint"
            if flag not in command or command.index(flag) + 1 >= len(command):
                fail("Smoke did not restore full state")
            original = path_in_project(root, command[command.index(flag) + 1], "smoke resume source")
            if original.parent != checkpoint.parent or original.name != "checkpoint-20":
                fail("Smoke resume must restore its original checkpoint-20")
            complete_checkpoint(original, 20)
        if action == "export" and ("--verify" not in command or "--role" not in command
                or command.index("--role") + 1 >= len(command) or command[command.index("--role") + 1] != "student"):
            fail("Need strictly verified student export")
        if action == "infer":
            if "generate" not in command or "--config" not in command or command.index("--config")+1 >= len(command):
                fail("Need separate configured inference process")
            config_path = path_in_project(root, command[command.index("--config")+1], "smoke inference config")
            expected_hash = record.get("input_sha256", {}).get(str(config_path))
            checked_file(root, {"path": str(config_path), "sha256": expected_hash}, "smoke inference config")
            inferred = read_json(config_path)
            sample = inferred.get("request", {}).get("sampling", {})
            pipe = inferred.get("generator", {}).get("pipeline", {})
            if (pipe.get("components", {}).get("override_pipeline_cls_name") != "WanDMDPipeline"
                    or pipe.get("experimental", {}).get("dmd_denoising_steps") != TIMESTEPS
                    or pipe.get("experimental", {}).get("flow_shift") != 8
                    or any(sample.get(k) != v for k,v in {"num_inference_steps":4,"guidance_scale":1.0,"num_frames":77,"height":448,"width":832,"fps":16}.items())):
                fail("Smoke inference sampler/geometry mismatch")
    export = report.get("export", {})
    exported = path_in_project(root, export.get("path", ""), "smoke export")
    if (export.get("verified") is not True or not (exported / "model_index.json").is_file()
            or not any((exported / "transformer").glob("*.safetensors"))):
        fail("Verified exported student files missing")
    export_files = export.get("files", [])
    if not isinstance(export_files, list) or not export_files:
        fail("Smoke export needs a hashed model_index and transformer file inventory")
    hashed = {checked_file(root, entry, "smoke exported file") for entry in export_files}
    required_export_files = {exported / "model_index.json"} | set((exported / "transformer").glob("*.safetensors"))
    if not required_export_files.issubset(hashed) or any(exported not in path.parents for path in hashed):
        fail("Smoke export inventory does not cover its model and transformer")
    video = report.get("video", {})
    checked_file(root, video, "smoke video")
    if (video.get("passed") is not True or video.get("num_frames") != 77
            or video.get("height") != 448 or video.get("width") != 832 or video.get("fps") != 16):
        fail("Smoke video specs/content acceptance incomplete")
    return report

def validate_gpu_reports(preflight, nccl, devices):
    if preflight.get("mode") != "executed" or preflight.get("passed") is not True or preflight.get("errors") != []:
        fail("Need executed passed four-GPU environment preflight")
    probe = preflight.get("probe", {})
    gpus = probe.get("gpus", [])
    if (probe.get("cuda_available") is not True or len(gpus) != 4
            or any("H100" not in str(g.get("name")) for g in gpus)
            or probe.get("attention_backend") != "fa3"
            or any(probe.get(k) is not True for k in ("attention_backward_passed", "attention_varlen_backward_passed", "native_kernel_forward_passed"))):
        fail("Environment report does not establish four-H100 FA3 baseline")
    if (nccl.get("schema_version") != 1 or nccl.get("check") != "nccl_collectives"
            or nccl.get("status") != "passed" or nccl.get("passed") is not True
            or nccl.get("gpu_checked") is not True or nccl.get("expected_gpus") != 4
            or nccl.get("world_size") != 4 or nccl.get("backend") != "nccl"
            or nccl.get("collectives_passed") is not True):
        fail("Need passed real four-rank NCCL report")
    uuids = {d["uuid"] for d in devices}
    observed, ranks = nccl.get("observed_devices", []), nccl.get("ranks", [])
    if (len(uuids) != 4 or len(observed) != 4 or {d.get("uuid") for d in observed} != uuids
            or len(ranks) != 4 or {r.get("rank") for r in ranks} != set(range(4))
            or {r.get("local_rank") for r in ranks} != set(range(4))
            or {r.get("device_uuid") for r in ranks} != uuids):
        fail("NCCL UUID/rank set differs from current allocation")
    for rank in ranks:
        if rank.get("world_size") != 4 or any(rank.get(k) is not True for k in
                ("passed", "all_reduce_passed", "all_gather_passed", "broadcast_passed", "barrier_passed", "process_group_destroyed")):
            fail("Every NCCL rank must pass every collective")

def current_devices(env):
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    devices = []
    for row in csv.reader(result.stdout.splitlines()):
        index, device_uuid, name, memory = (p.strip() for p in row)
        devices.append({"index": int(index), "uuid": device_uuid, "name": name, "memory_mib": float(memory)})
    if env.get("CUDA_VISIBLE_DEVICES") is not None:
        selected = []
        for token in env["CUDA_VISIBLE_DEVICES"].split(","):
            matches = [d for d in devices if token.strip() in (str(d["index"]), d["uuid"])]
            if len(matches) != 1:
                fail("CUDA_VISIBLE_DEVICES needs exact indexes or UUIDs")
            selected.append(matches[0])
        devices = selected
    if (len(devices) != 4 or len({d["uuid"] for d in devices}) != 4
            or any("H100" not in d["name"] or d["memory_mib"] < 70 * 1024 for d in devices)):
        fail("Need exactly four distinct H100 devices of at least 70GiB")
    return devices

MERGE = r"""
import copy,json,pathlib,sys,yaml
recipe,overlay,context_json,output=sys.argv[1:]
config=yaml.safe_load(pathlib.Path(recipe).read_text())
def merge(dst,src):
    for key,value in src.items():
        if isinstance(value,dict) and isinstance(dst.get(key),dict):merge(dst[key],value)
        else:dst[key]=copy.deepcopy(value)
merge(config,json.loads(pathlib.Path(overlay).read_text()))
context=json.loads(context_json)
for role in ('student','teacher','critic'):config['models'][role]['init_from']=context['model']
config['training']['model_path']=context['model']
config['training']['data']['data_path']=context['data']
config['training']['loop']['max_train_steps']=context['steps']
config['training']['checkpoint']['output_dir']=context['run']
config['training']['checkpoint']['resume_from_checkpoint']=context['resume'] or ''
config['training']['tracker']['run_name']=context['run_name']
config['callbacks']['validation']['dataset_file']=context['validation']
pathlib.Path(output).write_text(json.dumps(config,indent=2)+'\n')
print('Merged original-base runtime config:',output)
"""

def build_command(python, upstream, runtime, resume=None):
    command = [python, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4",
               str(upstream / "fastvideo/train/entrypoint/train.py"), "--config", str(runtime)]
    return command + (["--training.checkpoint.resume_from_checkpoint", str(resume)] if resume else [])

def run_logged(command, cwd, env, log_path, timeout_seconds):
    started = time.monotonic()
    with Path(log_path).open("xb") as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True, bufsize=0)
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        try:
            while selector.get_map():
                if time.monotonic() - started > timeout_seconds:
                    raise TimeoutError("Frozen wall/GPU-hour budget exhausted")
                for key, _ in selector.select(timeout=1):
                    block = os.read(key.fileobj.fileno(), 65536)
                    if not block:
                        selector.unregister(key.fileobj)
                    else:
                        log.write(block)
                        log.flush()
                        sys.stdout.buffer.write(block)
                        sys.stdout.buffer.flush()
            return process.wait(timeout=max(1, timeout_seconds - (time.monotonic() - started)))
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
        finally:
            selector.close()
            process.stdout.close()

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train/formal_dmd2.json")
    parser.add_argument("--protocol", default=os.environ.get("UF_FORMAL_PROTOCOL", "configs/formal_training_protocol.json"))
    parser.add_argument("--data-receipt", default=os.environ.get("UF_FORMAL_DATA_RECEIPT", "artifacts/data/formal-v1/train/embeddings-receipt.json"))
    parser.add_argument("--preflight", default=os.environ.get("UF_FORMAL_PREFLIGHT", "runs/REQUIRES_4GPU_PREFLIGHT/report.json"))
    parser.add_argument("--nccl-report", default=os.environ.get("UF_FORMAL_NCCL_REPORT", "runs/REQUIRES_4GPU_NCCL/report.json"))
    parser.add_argument("--smoke-report", default=os.environ.get("UF_FORMAL_SMOKE_REPORT", "runs/day1-smoke/acceptance.json"))
    parser.add_argument("--run-dir", default="runs/formal/REQUIRES_RUN_ID")
    parser.add_argument("--steps", type=int, help="Total outer iterations, including resumed iterations")
    parser.add_argument("--resume-from")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
        paths = {name: path_in_project(root, getattr(args, name.replace("-", "_")), name)
                 for name in ("config", "protocol", "data-receipt", "preflight", "nccl-report", "smoke-report", "run-dir")}
        run_dir = paths["run-dir"]
        if root / "runs/formal" not in run_dir.parents:
            fail("--run-dir needs a dedicated child of runs/formal/")
        upstream = path_in_project(root, os.environ.get("UF_FASTVIDEO_DIR", "third_party/FastVideo"), "FastVideo")
        if upstream != root / "third_party/FastVideo":
            fail("Need exact third_party/FastVideo slot")
        overlay = read_json(paths["config"])
        validate_overlay(overlay)
        steps = args.steps if args.steps is not None else overlay["training"]["loop"]["max_train_steps"]
        if type(steps) is not int or steps <= 0:
            fail("Need positive total outer iterations")
        resume = path_in_project(root, args.resume_from, "resume") if args.resume_from else None
        resume_step = None
        if resume:
            match = re.fullmatch(r"checkpoint-(\d+)", resume.name)
            if not match or resume.parent != run_dir:
                fail("--resume-from needs checkpoint-<step> inside this formal run")
            resume_step = int(match.group(1))
            if steps <= resume_step:
                fail("--steps is total and must exceed resumed step")
        python = os.environ.get("UF_PYTHON", "UF_PYTHON_NOT_CONFIGURED")
        launch_id = stamp()
        runtime = run_dir / "runtime" / launch_id / ("train-to-%d.json" % steps if resume is None else "resume-%d-to-%d.json" % (resume_step, steps))
        command = build_command(python, upstream, runtime, resume)
        plan = {"mode": "execute" if args.execute else "dry-run", "steps_total": steps,
                "generator_update_interval": 5, "generator_updates_from_zero": steps // 5,
                "geometry": [77, 448, 832], "num_gpus": 4, "run_dir": str(run_dir), "command": command,
                "gates": {k: {"path": str(p), "present": p.is_file()} for k, p in paths.items() if k != "run-dir"},
                "note": "4000 outer iterations is an unmeasured target; dry-run never trains/downloads/installs."}
        readiness = {}
        for key in ("protocol", "data-receipt"):
            if paths[key].is_file():
                existing = read_json(paths[key])
                readiness[key] = {"status": existing.get("status"),
                                  "budget_status": existing.get("budget", {}).get("status")}
            else:
                readiness[key] = {"status": "pending_missing"}
        plan["readiness"] = readiness
        plan["hardware_status"] = "not_checked_in_dry_run"
        print(json.dumps(plan, indent=2))
        if not args.execute:
            return 0
        if "REQUIRES_" in str(run_dir):
            fail("Choose a real independent run ID")
        protocol = read_json(paths["protocol"])
        total_budget_seconds = validate_protocol(root, protocol, paths["config"], paths["data-receipt"], steps)
        timeout, consumed_budget_seconds = remaining_budget(run_dir, total_budget_seconds)
        if protocol["training"].get("seed") != overlay["training"]["data"].get("seed"):
            fail("Protocol/overlay seeds differ")
        receipt, dataset, data_root, validation = validate_data(root, protocol, paths["data-receipt"])
        if checked_file(root, protocol["budget"]["basis"], "budget basis") != paths["smoke-report"]:
            fail("Budget must bind this measured smoke report")
        validate_smoke(root, paths["smoke-report"])
        entries = [e for e in read_json(root / "configs/upstreams.lock.json")["repositories"] if e["name"] == "FastVideo"]
        if len(entries) != 1:
            fail("Need one FastVideo source lock")
        env = dict(os.environ)
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                    "WANDB_MODE": "disabled", "WANDB_DISABLED": "true", "PYTHONUNBUFFERED": "1",
                    "FASTVIDEO_ATTENTION_BACKEND": "FLASH_ATTN", "FASTVIDEO_FA4": "0",
                    "WANDB_DIR": str(run_dir / "wandb"), "GIT_OPTIONAL_LOCKS": "0"})
        provenance = verify_source(root, upstream, entries[0], child_env=env)
        model = path_in_project(root, os.environ.get("UF_MODEL_PATH", "artifacts/models/Wan2.1-T2V-1.3B-Diffusers"), "model")
        if not is_converted_teacher(root, model):
            fail("Need locked original native-conversion-v1 base")
        model_manifest = root / "configs/wan_converted_assets.json"
        require_verified_teacher_receipt(model, model_manifest, converted=True)
        for item in read_json(model_manifest)["files"]:
            if sha256(path_in_project(root, model / item["path"], "model file")) != item.get("sha256"):
                fail("Original-base model file SHA256 changed: " + item["path"])
        devices = current_devices(env)
        validate_gpu_reports(read_json(paths["preflight"]), read_json(paths["nccl-report"]), devices)
        inputs = [paths[k] for k in ("config", "protocol", "data-receipt", "preflight", "nccl-report", "smoke-report")]
        inputs += [model_manifest, model / ".ultrafast-wan-assets.json", upstream / RECIPE, root / "configs/upstreams.lock.json",
                   Path(__file__).resolve(), root / "src/ultrafast_wan/day1.py", root / "src/ultrafast_wan/source_checks.py"]
        hashes = {str(p): sha256(p) for p in inputs}
        identity = {"protocol": hashes[str(paths["protocol"])], "overlay": hashes[str(paths["config"])],
                    "data_receipt": hashes[str(paths["data-receipt"])], "model_manifest": hashes[str(model_manifest)],
                    "model_receipt": hashes[str(model / ".ultrafast-wan-assets.json")],
                    "recipe": hashes[str(upstream / RECIPE)], "source_provenance": provenance,
                    "launcher": hashes[str(Path(__file__).resolve())],
                    "asset_and_source_gate_code": {str(p): hashes[str(p)] for p in
                        (root / "src/ultrafast_wan/day1.py", root / "src/ultrafast_wan/source_checks.py")}}
        if resume is None:
            if run_dir.exists() and any(run_dir.iterdir()):
                fail("New formal run directory must be absent/empty")
        else:
            complete_checkpoint(resume, resume_step)
            if read_json(run_dir / "manifest.json").get("identity") != identity:
                fail("Resume protocol/source/data/model/config identity changed")
        if runtime.exists() or (run_dir / ("checkpoint-%d" % steps)).exists():
            fail("Target runtime config/checkpoint exists; preserve earlier evidence")
        if not Path(python).is_file():
            fail("UF_PYTHON must be prepared runtime Python")
        runtime.parent.mkdir(parents=True, exist_ok=True)
        # Kernel-managed lock is automatically released even on interruption.
        launch_lock = (run_dir / ".launch.lock").open("a")
        try:
            fcntl.flock(launch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fail("Another launcher owns this formal run")
        if runtime.exists() or (run_dir / ("checkpoint-%d" % steps)).exists():
            fail("Runtime/checkpoint appeared during launch; refusing overwrite")
        attempt = run_dir / "attempts" / launch_id
        attempt.mkdir(parents=True)
        if resume is None:
            atomic_json(run_dir / "manifest.json", {"schema_version": 1, "scope": "formal-training",
                        "identity": identity, "created_utc": stamp(), "model": str(model),
                        "dataset_version": dataset["dataset_version"], "initialization": "original-base for all three roles"})
        context = {"model": str(model), "data": str(data_root), "run": str(run_dir), "steps": steps,
                   "resume": str(resume) if resume else None, "validation": str(validation), "run_name": run_dir.name}
        merge_command = [python, "-c", MERGE, str(upstream / RECIPE), str(paths["config"]), json.dumps(context), str(runtime)]
        record = {"schema_version": 1, "status": "running", "started_utc": stamp(), "command": command,
                  "merge_command": merge_command, "cwd": str(upstream), "inputs_sha256": hashes,
                  "identity": identity, "devices": devices, "resume": str(resume) if resume else None,
                  "steps_total": steps, "generator_update_interval": 5, "budget_seconds": timeout,
                  "budget_total_seconds": total_budget_seconds, "budget_consumed_seconds_before_attempt": consumed_budget_seconds,
                  "environment": {k: env.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                    "HF_DATASETS_OFFLINE", "WANDB_MODE", "FASTVIDEO_ATTENTION_BACKEND", "CUDA_VISIBLE_DEVICES")}}
        atomic_json(attempt / "receipt.json", record)
        begun = time.monotonic()
        try:
            snapshots = attempt / "inputs"
            snapshots.mkdir()
            record["input_snapshots"] = {}
            for number, path in enumerate(inputs):
                saved = snapshots / ("%02d-" % number + path.name)
                saved.write_bytes(path.read_bytes())
                if sha256(saved) != hashes[str(path)]:
                    fail("Input changed while snapshotting: " + str(path))
                record["input_snapshots"][str(path)] = str(saved)
            atomic_json(attempt / "receipt.json", record)
            code = run_logged(merge_command, upstream, env, attempt / "merge.log", min(timeout, 300))
            if code:
                fail("Runtime config merge failed")
            record["runtime_sha256"] = sha256(runtime)
            atomic_json(attempt / "receipt.json", record)
            code = run_logged(command, upstream, env, attempt / "train.log", max(1, timeout - (time.monotonic() - begun)))
            if code:
                fail("Training subprocess exited " + str(code))
            complete_checkpoint(run_dir / ("checkpoint-%d" % steps), steps)
            record.update({"status": "succeeded", "returncode": 0})
        except BaseException as exc:
            record.update({"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                           "error": type(exc).__name__ + ": " + str(exc), "returncode": 1})
            raise
        finally:
            elapsed = time.monotonic() - begun
            record.update({"finished_utc": stamp(), "wall_seconds": elapsed, "allocated_gpu_hours_upper_bound": 4 * elapsed / 3600})
            atomic_json(attempt / "receipt.json", record)
            atomic_json(run_dir / "status.json", record)
        return 0
    except (RuntimeError, OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        print("[blocked] " + str(exc), file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
