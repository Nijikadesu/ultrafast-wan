#!/usr/bin/env python3
"""Explicit single-node four-H100 NCCL numeric/topology smoke; default dry-run."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
from ultrafast_wan.environment import configured_paths, runtime_environment
EXPECTED_GPUS = 4
MIN_MEMORY_MIB = 75 * 1024
ALL_REDUCE_SIZES = (1, 1024, 1048576)


class NCCLError(RuntimeError):
    pass


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def safe_text(value, limit=1600):
    text = re.sub(r"https?://[^\s\"'<>]+", "<redacted_url>", str(value))
    return text if limit is None else text[:limit]


def save_json(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=str(path.parent), prefix=".nccl-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def parse_inventory(text):
    rows = []
    try:
        for fields in csv.reader(text.splitlines()):
            if not fields or all(not field.strip() for field in fields):
                continue
            if len(fields) != 5:
                raise ValueError("wrong column count")
            index, uuid, name, memory, bus = [field.strip() for field in fields]
            rows.append({"physical_index": int(index), "uuid": uuid, "name": name,
                         "memory_total_mib": int(memory), "pci_bus_id": bus})
    except (TypeError, ValueError) as exc:
        raise NCCLError("Cannot parse nvidia-smi index/UUID/name/memory/PCI inventory") from exc
    return rows


def query_inventory():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,pci.bus_id",
                                 "--format=csv,noheader,nounits"], check=True, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise NCCLError("Read-only nvidia-smi inventory query failed") from exc
    return parse_inventory(result.stdout)


def select_devices(rows, visible=None):
    if visible is None:
        selected = list(rows)
    elif visible in ("", "-1"):
        selected = []
    else:
        selected = []
        for token in visible.split(","):
            token = token.strip()
            if not token or token.startswith("MIG-"):
                raise NCCLError("Visibility contains an invalid or MIG selector")
            if token.isdecimal():
                matches = [row for row in rows if row["physical_index"] == int(token)]
            elif token.startswith("GPU-"):
                matches = [row for row in rows if row["uuid"].startswith(token)]
            else:
                matches = []
            if len(matches) != 1:
                raise NCCLError("CUDA_VISIBLE_DEVICES selector is unknown or ambiguous")
            if matches[0]["uuid"] in {row["uuid"] for row in selected}:
                raise NCCLError("CUDA_VISIBLE_DEVICES selects a GPU more than once")
            selected.append(matches[0])
    return [{**row, "local_rank": index} for index, row in enumerate(selected)]


def validate_inventory(devices):
    if len(devices) != EXPECTED_GPUS:
        raise NCCLError("Expected exactly 4 visible full H100 GPUs; found " + str(len(devices)))
    uuids, indices = set(), set()
    for device in devices:
        uuid = device.get("uuid")
        if not isinstance(uuid, str) or not uuid.startswith("GPU-") or uuid in uuids:
            raise NCCLError("Require four unique physical GPU UUIDs; MIG is unsupported")
        if device.get("physical_index") in indices:
            raise NCCLError("Physical GPU indices are not unique")
        if "H100" not in str(device.get("name", "")):
            raise NCCLError("Every selected GPU must be an H100")
        memory = device.get("memory_total_mib")
        if type(memory) is not int or memory < MIN_MEMORY_MIB:
            raise NCCLError("Each full H100 must expose at least 75 GiB")
        uuids.add(uuid)
        indices.add(device.get("physical_index"))


def checked_run_dir(value):
    root = ROOT.resolve()
    lexical = Path(value).expanduser()
    if not lexical.is_absolute():
        lexical = root / lexical
    resolved = lexical.resolve()
    if root / "runs" not in resolved.parents:
        raise NCCLError("Use a new child run directory inside PROJECT_ROOT/runs")
    for ancestor in (lexical, *lexical.parents):
        if ancestor.is_symlink():
            raise NCCLError("Run directory may not traverse symlinks")
        if ancestor == root:
            break
    if resolved.exists() or lexical.is_symlink():
        raise NCCLError("Run directory already exists; preserve it and choose a new run ID")
    return resolved


def build_launch_command(python, run_dir, timeout_seconds, script_path=None):
    script = Path(__file__).resolve() if script_path is None else Path(script_path)
    return [str(python), "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            "--nproc_per_node=4", "--max_restarts=0", str(script), "--worker", "--execute",
            "--run-dir", str(run_dir), "--timeout-seconds", str(timeout_seconds)]


def _stop_group(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=15)


def launch_job(command, run_dir, child_env, timeout_seconds):
    with (run_dir / "torchrun.log").open("x") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=child_env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            _stop_group(process)
            raise NCCLError("Torchrun exceeded its wall-clock timeout; this process group was terminated") from exc
        except BaseException:
            _stop_group(process)
            raise


def capture_topology(run_dir, devices):
    try:
        result = subprocess.run(["nvidia-smi", "topo", "-m"], check=True, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise NCCLError("Read-only topology capture failed") from exc
    path = run_dir / "nvidia-smi-topo-m.txt"
    path.write_text(result.stdout)
    labels = set(re.findall(r"\bGPU([0-9]+)\b", result.stdout))
    if any(str(device["physical_index"]) not in labels for device in devices):
        raise NCCLError("Topology output omits a selected physical GPU")
    return {"status": "captured", "path": str(path),
            "selected_physical_indices": [device["physical_index"] for device in devices],
            "scope": "Reported topology, not link bandwidth measurement"}


def normalized_uuid(value):
    text = str(value).lower()
    if text.startswith("gpu-"):
        text = text[4:]
    return text.replace("-", "")


def validate_rank_reports(ranks, devices):
    if len(ranks) != EXPECTED_GPUS:
        raise NCCLError("Exactly four completed rank reports are required")
    by_rank = {}
    for rank in ranks:
        index = rank.get("rank")
        if type(index) is not int or index not in range(4) or index in by_rank:
            raise NCCLError("Rank identities are missing, duplicated, or invalid")
        by_rank[index] = rank
    for index, device in enumerate(devices):
        rank = by_rank[index]
        if (rank.get("local_rank") != index or rank.get("world_size") != 4 or rank.get("backend") != "nccl"
                or normalized_uuid(rank.get("device_uuid")) != normalized_uuid(device["uuid"])):
            raise NCCLError("Rank/device bindings differ from the approved inventory")
        for field in ("passed", "all_reduce_passed", "all_gather_passed", "broadcast_passed", "barrier_passed"):
            if rank.get(field) is not True:
                raise NCCLError("A rank did not pass every NCCL collective")
        results = rank.get("all_reduce_results", [])
        if ([item.get("elements") for item in results] != list(ALL_REDUCE_SIZES)
                or any(item.get("passed") is not True or item.get("max_abs_error") != 0.0 for item in results)):
            raise NCCLError("All-reduce numerical receipts are incomplete or incorrect")
        if int(rank.get("total_memory_bytes", 0)) < MIN_MEMORY_MIB * 1024 * 1024:
            raise NCCLError("A rank reports insufficient physical device memory")
        if rank.get("process_group_destroyed") is not True:
            raise NCCLError("A rank did not cleanly destroy its process group")
    versions = [by_rank[index].get("runtime_versions") for index in range(4)]
    if not all(isinstance(value, dict) and value.get("torch") and value.get("torch_cuda") and value.get("nccl")
               for value in versions) or any(value != versions[0] for value in versions):
        raise NCCLError("Runtime/NCCL versions are missing or differ across ranks")


def worker(args):
    rank = int(os.environ.get("RANK", "-1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    world = int(os.environ.get("WORLD_SIZE", "0"))
    if world != 4 or rank != local_rank or rank not in range(4) or not args.execute:
        raise NCCLError("Worker requires explicit single-node four-rank torchrun")
    run_dir = args.run_dir.resolve()
    if ROOT.resolve() / "runs" not in run_dir.parents or not run_dir.is_dir():
        raise NCCLError("Worker evidence directory is absent or unsafe")
    record_path = run_dir / ("rank-" + str(rank) + ".json")
    if record_path.exists():
        raise NCCLError("Refusing to overwrite a rank result")
    record = {"schema_version": 1, "rank": rank, "local_rank": local_rank, "world_size": 4,
              "backend": "nccl", "status": "running", "passed": False, "all_reduce_passed": False,
              "all_gather_passed": False, "broadcast_passed": False, "barrier_passed": False,
              "all_reduce_results": [], "started_utc": timestamp(), "hostname": socket.gethostname()}
    save_json(record_path, record)
    dist, initialized = None, False
    try:
        import torch
        import torch.distributed as dist
        inventory = json.loads((run_dir / "inventory.json").read_text())
        validate_inventory(inventory)
        if sys.version_info[:2] != (3, 12) or torch.cuda.device_count() != 4 or not dist.is_nccl_available():
            raise NCCLError("Worker requires project Python3.12, exactly four CUDA devices, and NCCL support")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        prop = torch.cuda.get_device_properties(device)
        actual_uuid = getattr(prop, "uuid", None)
        if actual_uuid is None or normalized_uuid(actual_uuid) != normalized_uuid(inventory[local_rank]["uuid"]):
            raise NCCLError("Actual Torch CUDA UUID does not match inventory")
        if "H100" not in prop.name or prop.total_memory < MIN_MEMORY_MIB * 1024 * 1024:
            raise NCCLError("Worker did not bind a full-capacity H100")
        record.update({"device_index": local_rank, "device_uuid": inventory[local_rank]["uuid"],
                       "torch_device_uuid": str(actual_uuid), "device_name": prop.name,
                       "total_memory_bytes": prop.total_memory, "capability": list(torch.cuda.get_device_capability(device)),
                       "runtime_versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                                            "torch_cuda": torch.version.cuda, "nccl": list(torch.cuda.nccl.version())}})
        save_json(record_path, record)
        dist.init_process_group("nccl", init_method="env://", rank=rank, world_size=4,
                                timeout=timedelta(seconds=args.timeout_seconds), device_id=device)
        initialized = True
        for count in ALL_REDUCE_SIZES:
            tensor = torch.full((count,), float(rank + 1), device=device, dtype=torch.float32)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize(device)
            finite = bool(torch.isfinite(tensor).all().item())
            error = float((tensor - 10.0).abs().max().item()) if finite else None
            item = {"elements": count, "dtype": "float32", "expected_value": 10.0,
                    "max_abs_error": error, "passed": False}
            record["all_reduce_results"].append(item)
            torch.testing.assert_close(tensor, torch.full_like(tensor, 10.0), rtol=0, atol=0)
            item["passed"] = True
            save_json(record_path, record)
        record["all_reduce_passed"] = True
        source = torch.tensor([rank, local_rank, rank + 100], dtype=torch.int64, device=device)
        gathered = [torch.empty_like(source) for _ in range(4)]
        dist.all_gather(gathered, source)
        for peer, tensor in enumerate(gathered):
            torch.testing.assert_close(tensor, torch.tensor([peer, peer, peer + 100], dtype=torch.int64, device=device),
                                       rtol=0, atol=0)
        record["all_gather_passed"] = True
        tensor = torch.arange(256, dtype=torch.float32, device=device) if rank == 0 else torch.full(
            (256,), -1.0, dtype=torch.float32, device=device)
        dist.broadcast(tensor, src=0)
        torch.testing.assert_close(tensor, torch.arange(256, dtype=torch.float32, device=device), rtol=0, atol=0)
        record["broadcast_passed"] = True
        dist.barrier(device_ids=[local_rank])
        torch.cuda.synchronize(device)
        record.update({"barrier_passed": True, "passed": True, "status": "passed"})
    except Exception as exc:
        record.update({"status": "failed", "passed": False, "error_type": type(exc).__name__,
                       "error_summary": safe_text(exc)})
        (run_dir / ("rank-" + str(rank) + ".traceback.txt")).write_text(safe_text(traceback.format_exc(), None))
    finally:
        if dist is not None and dist.is_initialized():
            try:
                dist.destroy_process_group()
                record["process_group_destroyed"] = True
            except Exception as exc:
                record.update({"status": "failed", "passed": False, "process_group_destroyed": False,
                               "cleanup_error_type": type(exc).__name__})
        record["finished_utc"] = timestamp()
        save_json(record_path, record)
    print(json.dumps({"rank": rank, "status": record["status"]}, sort_keys=True), flush=True)
    return 0 if record["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--launcher-timeout-seconds", type=int, default=300)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.timeout_seconds <= 0 or (not args.worker and args.launcher_timeout_seconds <= args.timeout_seconds):
        parser.error("Positive timeouts required; launcher timeout must exceed collective timeout")
    if args.worker:
        if args.run_dir is None:
            parser.error("Internal worker requires --run-dir")
        return worker(args)
    report, run_dir = None, None
    try:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = checked_run_dir(args.run_dir or ROOT / "runs" / ("nccl-" + stamp))
        paths = configured_paths(ROOT)
        python = str(paths.python) if paths.python is not None else "<UF_PYTHON>"
        command = build_launch_command(python, run_dir, args.timeout_seconds)
        report = {"schema_version": 1, "check": "nccl_collectives", "mode": "execute" if args.execute else "dry-run",
                  "status": "planned", "passed": False, "gpu_checked": False, "gpu_execution_attempted": False,
                  "expected_gpus": 4, "world_size": 4, "backend": "nccl", "collectives_passed": False,
                  "command": command, "collective_timeout_seconds": args.timeout_seconds,
                  "launcher_timeout_seconds": args.launcher_timeout_seconds, "run_dir": str(run_dir),
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "scope": "single-node NCCL numeric/topology smoke; not training or a bandwidth benchmark"}
        if not args.execute:
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0
        run_dir.mkdir(parents=True, exist_ok=False)
        report.update({"status": "running", "started_utc": timestamp(), "hostname": socket.gethostname()})
        save_json(run_dir / "report.json", report)
        (run_dir / "controller.log").write_text("Inventory gate precedes any Torch import/torchrun.\n")
        if paths.python is None or not paths.python.is_file():
            raise NCCLError("Prepared project UF_PYTHON is absent; no system/base fallback")
        devices = select_devices(query_inventory(), os.environ.get("CUDA_VISIBLE_DEVICES"))
        report["observed_devices"] = devices
        validate_inventory(devices)
        save_json(run_dir / "inventory.json", devices)
        report["topology"] = capture_topology(run_dir, devices)
        report["config_sha256"] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                    for name in ("configs/upstreams.lock.json", "configs/environment.observed.json")
                                    if (ROOT / name).is_file()}
        child = runtime_environment(paths)
        child.update({"CUDA_VISIBLE_DEVICES": ",".join(item["uuid"] for item in devices),
                      "TORCH_NCCL_BLOCKING_WAIT": "1", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
                      "NCCL_DEBUG_FILE": str(run_dir / "nccl.%h.%p.log")})
        child.setdefault("NCCL_DEBUG", "INFO")
        report["gpu_execution_attempted"] = True
        save_json(run_dir / "report.json", report)
        print("[launch] four-rank NCCL smoke; evidence: " + str(run_dir), flush=True)
        code = launch_job(command, run_dir, child, args.launcher_timeout_seconds)
        report["launcher_returncode"] = code
        ranks = [json.loads(path.read_text()) for path in sorted(run_dir.glob("rank-*.json"))]
        report["ranks"] = ranks
        if code != 0:
            raise NCCLError("Torchrun failed; inspect persistent launcher/rank/NCCL logs")
        validate_rank_reports(ranks, devices)
        report.update({"status": "passed", "passed": True, "gpu_checked": True, "collectives_passed": True,
                       "runtime_versions": ranks[0]["runtime_versions"], "finished_utc": timestamp()})
        save_json(run_dir / "report.json", report)
        print("[passed] " + str(run_dir / "report.json"))
        return 0
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        if report is not None and run_dir is not None and run_dir.is_dir():
            report.update({"status": "failed", "passed": False, "collectives_passed": False,
                           "finished_utc": timestamp(), "error_type": type(exc).__name__, "error_summary": safe_text(exc)})
            save_json(run_dir / "report.json", report)
            with (run_dir / "controller.log").open("a") as log:
                log.write(type(exc).__name__ + ": " + safe_text(exc) + "\n")
        print(json.dumps({"check": "nccl_collectives", "status": "failed", "error": safe_text(exc)}, sort_keys=True),
              file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        if report is not None and run_dir is not None and run_dir.is_dir():
            report.update({"status": "interrupted", "passed": False, "finished_utc": timestamp()})
            save_json(run_dir / "report.json", report)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
