#!/usr/bin/env python3
"""Construct the Day 1 commands with the standard library; execute only on request.

GPU work is delegated to a separately prepared, pinned FastVideo checkout and
UF_PYTHON. This module does not install dependencies or fetch model assets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import subprocess
import sys
from datetime import datetime, timezone

if not __package__:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultrafast_wan.source_checks import SourceCheckError, verify_source


RECIPE = "examples/train/configs/distribution_matching/wan/dmd2_t2v_fa3.yaml"
TEXT_ENTRY = "fastvideo/pipelines/preprocess/v1_preprocess.py"
TIMESTEPS = [1000, 750, 500, 250]

# Executed only by UF_PYTHON after --execute. PyYAML is an upstream dependency,
# not a dependency of this dry-run controller. JSON is valid YAML 1.2.
MERGE_CONFIG = r"""
import json, pathlib, sys, yaml
recipe, patch_path, context_json, output = sys.argv[1:]
config = yaml.safe_load(pathlib.Path(recipe).read_text())
patch = json.loads(pathlib.Path(patch_path).read_text())
context = json.loads(context_json)
def merge(dst, src):
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            merge(dst[key], value)
        else:
            dst[key] = value
merge(config, patch)
for role in ('student', 'teacher', 'critic'):
    config['models'][role]['init_from'] = context['model']
config['training']['data']['data_path'] = context['data']
config['training']['loop']['max_train_steps'] = context['steps']
config['training']['checkpoint']['output_dir'] = context['run']
config['training']['checkpoint']['resume_from_checkpoint'] = context.get('resume') or ''
config['callbacks']['validation']['dataset_file'] = context['validation']
path = pathlib.Path(output)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(config, indent=2) + '\n')
print('Wrote merged runtime config:', path)
"""


def project_path(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def fail(message: str) -> None:
    raise RuntimeError(message)


def require_project_write_path(root: Path, path: Path, label: str) -> Path:
    """Resolve symlinks before accepting a future output destination."""
    resolved = path.resolve()
    if resolved == root or root not in resolved.parents:
        fail(f"{label} must resolve to a child path inside PROJECT_ROOT: {resolved}")
    return resolved


def require_complete_checkpoint(checkpoint: Path, expected_step: int) -> None:
    """Read-only gate for the pinned four-rank resumable checkpoint format."""
    required = [checkpoint / "metadata.json", checkpoint / "dcp/.metadata", checkpoint / ".complete"]
    required.extend(checkpoint / f"rng_state_rank{rank}.pt" for rank in range(4))
    missing = [str(path) for path in required if not path.is_file()
               or (path.name != ".complete" and path.stat().st_size == 0)]
    if missing:
        fail("Incomplete four-rank DCP checkpoint: " + ", ".join(missing))
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    if metadata.get("step") != expected_step or metadata.get("weights_only", False):
        fail("Resume requires a full training checkpoint with the expected step")
    training = metadata.get("config", {}).get("training", {})
    if training.get("distributed", {}).get("num_gpus") != 4:
        fail("Day 1 checkpoint must have four-rank training metadata")


def is_converted_teacher(root: Path, model: Path) -> bool:
    """Select the converted gate from the checked-in artifact location, not its name."""
    lock = root / "configs/models.lock.json"
    if not lock.is_file():
        return False
    return any(item.get("artifact_id") == "native-conversion-v1"
               and (root / item["local_path"]).resolve() == model.resolve()
               for item in json.loads(lock.read_text())["models"])


def require_verified_teacher_receipt(model: Path, manifest_path: Path, *, converted: bool = False) -> None:
    """Check every teacher file and any completion proof without rehashing weights."""
    try:
        manifest_raw = manifest_path.read_bytes()
        manifest = json.loads(manifest_raw)
    except (OSError, ValueError):
        fail("Unreadable pinned teacher asset manifest; complete and verify the teacher assets first")
    if (not isinstance(manifest, dict)
            or manifest.get("schema_version") != 1
            or not isinstance(manifest.get("repo"), str) or not manifest["repo"]
            or not isinstance(manifest.get("revision"), str)
            or not re.fullmatch(r"[0-9a-f]{40}", manifest["revision"])):
        fail("Pinned teacher asset manifest must identify its repository and revision")
    files = manifest.get("files")
    if converted and (manifest.get("artifact_type") != "native-to-diffusers-conversion"
                      or not isinstance(manifest.get("conversion"), dict)):
        fail("Converted teacher requires its pinned conversion provenance")
    if (not isinstance(files, list) or not files or manifest.get("file_count") != len(files)):
        fail("Pinned teacher asset manifest must include its complete file list")
    expected = {}
    model_root = model.resolve()
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            fail("Pinned teacher asset manifest contains an invalid file entry")
        name = item["path"]
        relative = PurePosixPath(name)
        if (not relative.parts or relative.is_absolute() or str(relative) != name or ".." in relative.parts
                or "\\" in name or any(ord(character) < 32 for character in name) or name in expected):
            fail("Pinned teacher asset manifest contains an unsafe or duplicate file path")
        if type(item.get("size")) is not int or item["size"] < 0:
            fail("Pinned teacher asset manifest contains an invalid file size")
        generated = converted and "sha256" in item
        lfs = "lfs_sha256" in item
        digest = item.get("sha256" if generated else "lfs_sha256" if lfs else "blob_id")
        if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}" if lfs or generated else r"[0-9a-f]{40}", digest)
                or (lfs and item.get("lfs_size") != item["size"])):
            fail("Pinned teacher asset manifest contains an invalid content hash")
        expected[name] = {"size": item["size"], "algorithm": "sha256" if lfs or generated else "git-blob-sha1", "digest": digest}
        candidate = model_root
        for part in relative.parts:
            candidate = candidate / part
            if candidate.is_symlink():
                fail("Teacher asset path may not traverse symlinks: " + name)
        if model_root not in candidate.resolve().parents:
            fail("Teacher asset path escapes the model directory: " + name)
        try:
            info = candidate.lstat()
        except OSError:
            fail("Teacher asset file is missing or unreadable: " + name)
        if not stat.S_ISREG(info.st_mode):
            fail("Teacher asset file must be a regular file: " + name)
        if info.st_size != item["size"]:
            fail("Teacher asset file byte size does not match the pinned manifest: " + name)
    if manifest.get("total_size_bytes") != sum(item["size"] for item in expected.values()):
        fail("Pinned teacher asset manifest has an inconsistent total byte size")
    receipt_path = model_root / ".ultrafast-wan-assets.json"
    if receipt_path.is_symlink():
        fail("Teacher asset receipt may not be a symlink")
    if not receipt_path.exists():
        if converted:
            fail("Converted teacher requires a completed conversion validation receipt")
        return  # Manually prepared teachers still require every pinned file and size above.
    if not receipt_path.is_file():
        fail("Teacher asset receipt must be a regular file")
    try:
        receipt = json.loads(receipt_path.read_text())
    except (OSError, ValueError):
        fail("Unreadable teacher asset receipt; complete and verify the teacher assets first")
    if not isinstance(receipt, dict):
        fail("Teacher asset receipt must be a JSON object")
    if (receipt.get("schema_version") != 1 or receipt.get("status") != ("converted_verified" if converted else "downloaded_verified")
            or receipt.get("partial") is not False or receipt.get("configs_only") is not False
            or receipt.get("scope") != "complete-teacher-files"
            or receipt.get("full_asset_hashes_verified") is not True):
        fail("Teacher asset receipt does not prove complete, hash-verified assets; partial or unfinished assets cannot run Day 1")
    if converted and receipt.get("conversion") != manifest["conversion"]:
        fail("Converted teacher receipt provenance does not match the pinned manifest")
    if (receipt.get("repo") != manifest["repo"] or receipt.get("revision") != manifest["revision"]
            or receipt.get("manifest_sha256") != hashlib.sha256(manifest_raw).hexdigest()):
        fail("Teacher asset receipt identity does not match configs/wan_teacher_assets.json")
    verified = receipt.get("verified_files")
    if not isinstance(verified, list) or len(verified) != len(expected):
        fail("Teacher asset receipt must prove the complete pinned file set")
    seen = set()
    for item in verified:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            fail("Teacher asset receipt contains an invalid verified file entry")
        name = item["path"]
        if name not in expected or name in seen:
            fail("Teacher asset receipt verified file set does not match the pinned manifest")
        if (type(item.get("size")) is not int
                or any(item.get(key) != expected[name][key] for key in ("size", "algorithm", "digest"))):
            fail("Teacher asset receipt verified file metadata does not match the pinned manifest: " + name)
        seen.add(name)


class Context:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.root = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
        self.upstream = project_path(self.root, os.environ.get("UF_FASTVIDEO_DIR", "third_party/FastVideo"))
        if self.upstream != self.root / "third_party/FastVideo":
            fail("UF_FASTVIDEO_DIR must resolve to PROJECT_ROOT/third_party/FastVideo without an escaping symlink")
        self.python = os.environ.get("UF_PYTHON", "UF_PYTHON_NOT_CONFIGURED")
        self.model = project_path(self.root, os.environ.get("UF_MODEL_PATH", "artifacts/models/Wan2.1-T2V-1.3B-Diffusers"))
        self.data = require_project_write_path(self.root, project_path(self.root, os.environ.get("UF_TEXT_DATA", "artifacts/data/text_smoke")), "UF_TEXT_DATA")
        self.run_dir = require_project_write_path(self.root, project_path(self.root, os.environ.get("UF_RUN_DIR", "runs/day1-smoke")), "UF_RUN_DIR")
        self.export_dir = require_project_write_path(self.root, project_path(self.root, os.environ.get("UF_EXPORT_DIR", "artifacts/models/day1-student")), "UF_EXPORT_DIR")
        self.runtime = require_project_write_path(self.root, self.run_dir / "runtime", "runtime config directory")
        self.execute = args.execute
        lock = json.loads((self.root / "configs/upstreams.lock.json").read_text())
        matches = [entry for entry in lock["repositories"] if entry["name"] == "FastVideo"]
        if len(matches) != 1:
            fail("Expected exactly one FastVideo entry in configs/upstreams.lock.json")
        self.source_lock = matches[0]
        self.commit = self.source_lock["commit"]
        self.source_provenance = {"commit": self.commit,
                                  "declared_patches": self.source_lock.get("patches", []), "applied_patches": []}
        self.env = dict(os.environ)
        self.env.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        self.env.setdefault("WANDB_MODE", "disabled")
        self.env["WANDB_DIR"] = str(require_project_write_path(self.root, self.run_dir / "wandb", "WANDB_DIR"))
        self.env.setdefault("PYTHONUNBUFFERED", "1")
        attention = os.environ.get("UF_ATTENTION_BACKEND", "fa3")
        if attention not in {"fa3", "sdpa"}:
            fail("UF_ATTENTION_BACKEND must be fa3 or sdpa for the Day 1 baseline")
        self.attention = attention
        self.env["FASTVIDEO_ATTENTION_BACKEND"] = {"fa3": "FLASH_ATTN", "sdpa": "TORCH_SDPA"}[attention]
        self.env["FASTVIDEO_FA4"] = "0"

    def verify(self, *, model: Path | None = None) -> None:
        print(f"[{'execute' if self.execute else 'dry-run'}] FastVideo={self.upstream} @ {self.commit}")
        print("[gate] checkout must match lock and only its declared patch bytes; model assets must already exist locally")
        print("[policy] offline assets; no package installation, repository clone, or model download")
        if not self.execute:
            return
        if not Path(self.python).is_file():
            fail("UF_PYTHON must name the prepared environment's Python executable")
        if not self.upstream.is_dir():
            fail(f"Missing prepared checkout: {self.upstream}")
        git_env = {**self.env, "GIT_OPTIONAL_LOCKS": "0"}
        try:
            self.source_provenance = verify_source(self.root, self.upstream, self.source_lock, child_env=git_env)
        except SourceCheckError as exc:
            fail(str(exc))
        if model is not None:
            if not (model / "model_index.json").is_file():
                fail(f"Missing local model_index.json under {model}; this workflow never downloads weights")
            for component in ("transformer", "vae", "text_encoder", "tokenizer"):
                if not (model / component).is_dir():
                    fail(f"Missing local model component: {model / component}")
            if model.resolve() == self.model:
                converted = is_converted_teacher(self.root, model)
                manifest_name = "wan_converted_assets.json" if converted else "wan_teacher_assets.json"
                require_verified_teacher_receipt(model, self.root / "configs" / manifest_name, converted=converted)
        if self.attention == "fa3":
            self.run([self.python, "-c", "from fastvideo.attention.utils.flash_attn_default import fa_version; assert fa_version == '3', f'Expected FA3, resolved FA{fa_version}'; print('Verified FastVideo selected FA3')"], "verify-fa3")

    def write_json(self, path: Path, value: dict) -> None:
        path = require_project_write_path(self.root, path, "runtime config")
        print(f"[{'write' if self.execute else 'would write'}] {path}")
        if self.execute:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, indent=2) + "\n")

    def run(self, command: list[str], label: str, *, cwd: Path | None = None) -> None:
        workdir = cwd or self.upstream
        print(f"[{'run' if self.execute else 'would run'}] (cwd={workdir}) {shlex.join(command)}", flush=True)
        if not self.execute:
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        logs = require_project_write_path(self.root, self.run_dir / "logs", "logs directory")
        logs.mkdir(parents=True, exist_ok=True)
        log_path = logs / f"{label}-{stamp}.log"
        receipt = {
            "action": label, "started_utc": stamp, "status": "running",
            "command": command, "cwd": str(workdir), "fastvideo_commit": self.commit,
            "source_provenance": self.source_provenance,
            "log": str(log_path), "model": str(self.model),
            "environment": {key: self.env.get(key) for key in (
                "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "WANDB_MODE", "FASTVIDEO_ATTENTION_BACKEND", "CUDA_VISIBLE_DEVICES")},
        }
        input_paths = [self.root / "configs/train/day1_smoke.json", self.root / "configs/infer/day1_student.json"]
        if is_converted_teacher(self.root, self.model):
            input_paths.extend([self.root / "configs/wan_conversion.lock.json",
                                self.root / "configs/wan_converted_assets.json",
                                self.model / ".ultrafast-wan-assets.json"])
        if "--config" in command:
            input_paths.append(Path(command[command.index("--config") + 1]))
        resume_flag = "--training.checkpoint.resume_from_checkpoint"
        if resume_flag in command:
            input_paths.append(Path(command[command.index(resume_flag) + 1]) / "metadata.json")
        receipt["input_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in input_paths if path.is_file()}
        receipt_path = logs / f"{label}-{stamp}.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        with log_path.open("w") as log:
            process = subprocess.Popen(command, cwd=workdir, env=self.env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                code = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                receipt["status"] = "interrupted"
                receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
                raise
        receipt.update({"status": "succeeded" if code == 0 else "failed", "returncode": code})
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        if code:
            raise subprocess.CalledProcessError(code, command)


def preprocess(ctx: Context) -> None:
    input_path = project_path(ctx.root, ctx.args.input)
    ctx.verify(model=ctx.model)
    prompts = [line for line in input_path.read_text().splitlines() if line.strip()]
    if not prompts:
        fail("The prompt input is empty")
    print(f"[scope] {len(prompts)} hand-written smoke prompts; no quality or convergence claim")
    if ctx.execute and ctx.data.exists():
        fail(f"Refusing to append to existing preprocessing output: {ctx.data}; choose a new UF_TEXT_DATA")
    command = [ctx.python, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
               str(ctx.upstream / TEXT_ENTRY), "--model_path", str(ctx.model),
               "--data_merge_path", str(input_path), "--preprocess_task", "text_only",
               "--preprocess_video_batch_size", "1", "--dataloader_num_workers", "0",
               "--output_dir", str(ctx.data), "--samples_per_file", "8", "--flush_frequency", "8",
               "--text_max_length", "512", "--max_height", "448", "--max_width", "832",
               "--num_frames", "77", "--train_fps", "16", "--seed", "42",
               "--video_length_tolerance_range", "5"]
    ctx.run(command, "preprocess")
    if ctx.execute and not any(ctx.data.rglob("*.parquet")):
        fail("Preprocessing exited without producing Parquet files")


def smoke(ctx: Context) -> None:
    resume = None
    resume_step = None
    if ctx.args.resume_from:
        resume = require_project_write_path(ctx.root, project_path(ctx.root, ctx.args.resume_from), "resume checkpoint")
        match = re.fullmatch(r"checkpoint-(\d+)", resume.name)
        if match is None:
            fail("--resume-from must name a complete checkpoint-<step> directory")
        resume_step = int(match.group(1))
        if ctx.args.steps <= resume_step:
            fail("--steps is the total outer-iteration target and must exceed the resume checkpoint step")
        if ctx.execute:
            require_complete_checkpoint(resume, resume_step)
    if ctx.execute and (ctx.run_dir / f"checkpoint-{ctx.args.steps}").exists():
        fail("The target checkpoint already exists; choose a new total step target or a new UF_RUN_DIR")
    ctx.verify(model=ctx.model)
    if ctx.execute and not any(ctx.data.rglob("*.parquet")):
        fail(f"Run text preprocessing first; no Parquet files under {ctx.data}")
    if ctx.execute and list(ctx.run_dir.glob("checkpoint-*")) and resume is None:
        fail("Existing smoke checkpoint found; choose a new UF_RUN_DIR instead of overwriting")
    context = {"model": str(ctx.model), "data": str(ctx.data), "run": str(ctx.run_dir),
               "steps": ctx.args.steps, "resume": str(resume) if resume else None,
               "validation": str(ctx.root / "data/prompts/smoke_validation.json")}
    runtime_name = "train.json" if resume is None else f"train-resume{resume_step}-to{ctx.args.steps}.json"
    runtime = require_project_write_path(ctx.root, ctx.runtime / runtime_name, "training runtime config")
    command = [ctx.python, "-c", MERGE_CONFIG, str(ctx.upstream / RECIPE),
               str(ctx.root / "configs/train/day1_smoke.json"), json.dumps(context), str(runtime)]
    ctx.run(command, "merge-training-config")
    print("[protocol] 4 GPUs, 77x448x832, latent_t=20, dense DMD2, 4 SDE steps, no training compile")
    training_command = [ctx.python, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4",
                        str(ctx.upstream / "fastvideo/train/entrypoint/train.py"), "--config", str(runtime)]
    if resume is not None:
        training_command.extend(["--training.checkpoint.resume_from_checkpoint", str(resume)])
        print(f"[resume] full optimizer/dataloader/callback/RNG state from step {resume_step}; total target={ctx.args.steps}")
    ctx.run(training_command, "smoke-distill")
    if ctx.execute:
        checkpoint = ctx.run_dir / f"checkpoint-{ctx.args.steps}"
        require_complete_checkpoint(checkpoint, ctx.args.steps)
        print(f"[artifact] complete DCP checkpoint: {checkpoint}")


def export(ctx: Context) -> None:
    ctx.verify(model=ctx.model)
    checkpoint = project_path(ctx.root, ctx.args.checkpoint) if ctx.args.checkpoint else ctx.run_dir
    if ctx.execute and not checkpoint.exists():
        fail(f"Missing checkpoint path: {checkpoint}")
    if ctx.execute and ctx.export_dir.exists():
        fail(f"Refusing to overwrite existing export: {ctx.export_dir}; choose a new UF_EXPORT_DIR")
    ctx.run([ctx.python, "-m", "fastvideo.train.entrypoint.dcp_to_diffusers",
             "--checkpoint", str(checkpoint), "--output-dir", str(ctx.export_dir),
             "--role", "student", "--verify"], "export-student")
    print("[selection] exports student weights; this command does not claim to export EMA weights")


def infer(ctx: Context) -> None:
    ctx.verify(model=ctx.export_dir)
    template = json.loads((ctx.root / "configs/infer/day1_student.json").read_text())
    template["generator"]["model_path"] = str(ctx.export_dir)
    template["request"]["prompt"] = ctx.args.prompt
    output = require_project_write_path(ctx.root, project_path(ctx.root, ctx.args.output) if ctx.args.output else ctx.run_dir / "inference", "inference --output")
    template["request"]["output"]["output_path"] = str(output)
    if ctx.execute and output.exists():
        fail(f"Inference output already exists: {output}; pass --output with a new path")
    runtime = require_project_write_path(ctx.root, ctx.runtime / "infer.json", "inference runtime config")
    ctx.write_json(runtime, template)
    print("[protocol] WanDMDPipeline, 4 steps [1000,750,500,250], CFG-free=1, shift=8, 77x448x832, 16fps")
    ctx.run([ctx.python, "-m", "fastvideo.entrypoints.cli.main", "generate", "--config", str(runtime)], "infer-student")
    if ctx.execute:
        videos = sorted(output.rglob("*.mp4")) if output.is_dir() else []
        if not videos:
            fail(f"Inference exited without an MP4 under {output}; inspect the raw log")
        print("[artifact]", *map(str, videos), sep="\n")
        print("[remaining gate] visually inspect motion/content; file existence alone is not quality validation")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preprocess", "smoke", "export", "infer"):
        sub = commands.add_parser(name)
        sub.add_argument("--execute", action="store_true", help="Actually run commands; otherwise only print the plan")
        if name == "preprocess":
            sub.add_argument("--input", default="data/prompts/smoke_train.txt")
        elif name == "smoke":
            sub.add_argument("--steps", type=int, default=20, help="Outer iterations (1-100); generator updates every fifth iteration")
            sub.add_argument("--resume-from", help="Complete project-local checkpoint-<step> directory; --steps is the total target")
        elif name == "export":
            sub.add_argument("--checkpoint", help="Specific checkpoint directory, or default smoke output (upstream resolves latest)")
        elif name == "infer":
            sub.add_argument("--prompt", default="A yellow sailboat glides slowly across a calm blue lake. Gentle waves follow the boat. The camera remains still in daylight.")
            sub.add_argument("--output", help="New output directory, relative to project or absolute")
    args = parser.parse_args(argv)
    if args.command == "smoke" and not 1 <= args.steps <= 100:
        parser.error("Day 1 smoke --steps must be between 1 and 100; create a separately reviewed full-run config")
    try:
        context = Context(args)
        {"preprocess": preprocess, "smoke": smoke, "export": export, "infer": infer}[args.command](context)
        if not args.execute:
            print("[dry-run complete] No runtime files, GPU jobs, installations, or downloads were performed.")
        return 0
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
