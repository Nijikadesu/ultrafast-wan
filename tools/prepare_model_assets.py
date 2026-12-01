#!/usr/bin/env python3
"""Prepare the pinned public Wan teacher files on CPU; default is a dry-run.

The controller uses only the standard library. Hugging Face is imported only by
the managed project interpreter after --execute. No model is loaded and no GPU
check is performed. Existing endpoint, proxy, login and HF cache settings remain
unchanged; the public download explicitly uses token=False.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
from ultrafast_wan.environment import EnvironmentError, configured_paths, runtime_environment

REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
FILE_COUNT = 19
TOTAL_SIZE = 28928887859
RECEIPT = ".ultrafast-wan-assets.json"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def inside(path, root):
    return path == root or root in path.parents


def read_manifest(path):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or manifest.get("repo") != REPO
            or manifest.get("revision") != REVISION or manifest.get("license") != "apache-2.0"):
        raise EnvironmentError("The manifest must identify the audited public Wan teacher revision and license")
    files = manifest.get("files", [])
    if (not isinstance(files, list) or len(files) != FILE_COUNT or manifest.get("file_count") != FILE_COUNT
            or manifest.get("total_size_bytes") != TOTAL_SIZE):
        raise EnvironmentError("The audited manifest must contain exactly 19 files / 28,928,887,859 bytes")
    names = set()
    for item in files:
        if not isinstance(item, dict):
            raise EnvironmentError("Every manifest file must be an object")
        name = item.get("path", "")
        if not isinstance(name, str):
            raise EnvironmentError("Every manifest file path must be a string")
        relative = PurePosixPath(name)
        if (not name or not relative.parts or relative.is_absolute() or str(relative) != name or ".." in relative.parts
                or "\\" in name or any(character in name for character in "*?[]")
                or any(ord(character) < 32 for character in name) or name in names):
            raise EnvironmentError("The model manifest contains an unsafe or duplicate file path")
        if not isinstance(item.get("size"), int) or item["size"] < 0:
            raise EnvironmentError("Every model file must have a nonnegative exact byte size")
        if not re.fullmatch(r"[0-9a-f]{40}", item.get("blob_id", "")):
            raise EnvironmentError("Every model file must include its official Git blob SHA1")
        if "lfs_sha256" in item and (not re.fullmatch(r"[0-9a-f]{64}", item["lfs_sha256"])
                                     or item.get("lfs_size") != item["size"]):
            raise EnvironmentError("LFS entries must include their exact SHA256 and matching byte size")
        names.add(name)
    if sum(item["size"] for item in files) != TOTAL_SIZE:
        raise EnvironmentError("Manifest file sizes do not sum to the audited total")
    return manifest, hashlib.sha256(raw).hexdigest()


def checked_target(value):
    lexical = Path(value).expanduser()
    if not lexical.is_absolute():
        lexical = ROOT / lexical
    target = lexical.resolve()
    if ROOT not in target.parents:
        raise EnvironmentError("Model target must be a directory inside the project")
    for ancestor in (lexical, *lexical.parents):
        if ancestor.is_symlink():
            raise EnvironmentError("Model target may not traverse symlinks")
        if ancestor == ROOT:
            break
    if target.exists() and not target.is_dir():
        raise EnvironmentError("Model target is not a directory")
    return target


def inspect_existing(target, manifest, manifest_hash):
    if not target.exists():
        return
    entries = list(target.rglob("*"))
    if any(entry.is_symlink() for entry in entries):
        raise EnvironmentError("Existing model target contains symlinks; review before preparing assets")
    receipt = target / RECEIPT
    if not receipt.is_file():
        if entries:
            raise EnvironmentError("Refusing a nonempty model target without this tool's same-revision receipt")
        return
    try:
        previous = json.loads(receipt.read_text())
    except (OSError, ValueError) as exc:
        raise EnvironmentError("Existing model receipt is unreadable; review it before continuing") from exc
    if not isinstance(previous, dict):
        raise EnvironmentError("Existing model receipt must be a JSON object; review it before continuing")
    if (previous.get("repo") != manifest["repo"] or previous.get("revision") != manifest["revision"]
            or previous.get("manifest_sha256") != manifest_hash):
        raise EnvironmentError("Refusing to mix different repositories, revisions or manifests in one target")
    allowed = {item["path"] for item in manifest["files"]}
    for entry in entries:
        if entry.is_dir():
            continue
        name = entry.relative_to(target).as_posix()
        if name != RECEIPT and name not in allowed and not name.startswith(".cache/huggingface/"):
            raise EnvironmentError("Existing model target contains an unlisted file; review it before continuing")


def checked_workspace_path(value, workspace, label):
    path = Path(value).expanduser()
    if not path.is_absolute() or not inside(path.resolve(), workspace):
        raise EnvironmentError(label + " must resolve inside WORKSPACE_ROOT")
    return path.resolve()


def download_environment(paths, target):
    if paths.workspace is None or paths.python is None or not paths.python.is_file():
        raise EnvironmentError("Execute requires the managed workspace project Python; no system/base fallback")
    if not inside(ROOT, paths.workspace) or not inside(target, paths.workspace):
        raise EnvironmentError("The project and model target must be inside WORKSPACE_ROOT")
    child = runtime_environment(paths)
    child["PYTHONDONTWRITEBYTECODE"] = "1"
    # Keep temporary writes in the workspace without changing HOME or HF cache
    # settings. An explicit outside-workspace TMPDIR is rejected, not replaced.
    child.setdefault("TMPDIR", str(paths.workspace / ".workspace-env" / "tmp"))
    xdg = child.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    hf_home = child.get("HF_HOME", str(Path(xdg) / "huggingface"))
    old_hub = child.get("HUGGINGFACE_HUB_CACHE", str(Path(hf_home) / "hub"))
    locations = {"HF_HOME": hf_home, "HF_HUB_CACHE": child.get("HF_HUB_CACHE", old_hub),
                 "HF_ASSETS_CACHE": child.get("HF_ASSETS_CACHE", str(Path(hf_home) / "assets")),
                 "HF_XET_CACHE": child.get("HF_XET_CACHE", str(Path(hf_home) / "xet")),
                 "XDG_CACHE_HOME": xdg, "TMPDIR": child["TMPDIR"]}
    if "HUGGINGFACE_HUB_CACHE" in child:
        locations["HUGGINGFACE_HUB_CACHE"] = child["HUGGINGFACE_HUB_CACHE"]
    checked = {key: checked_workspace_path(value, paths.workspace, key) for key, value in locations.items()}
    return child, checked


DOWNLOAD = r'''
import json, sys
from pathlib import Path
try:
    from huggingface_hub import __version__, constants, snapshot_download
    request = json.loads(sys.argv[1])
    workspace = Path(request["workspace"]).resolve()
    for name in ("HF_HOME", "HF_HUB_CACHE", "HF_ASSETS_CACHE", "HF_XET_CACHE"):
        location = Path(getattr(constants, name)).expanduser().resolve()
        if location != workspace and workspace not in location.parents:
            raise RuntimeError("Hugging Face write location is outside the managed workspace")
    snapshot_download(repo_id=request["repo"], revision=request["revision"],
                      allow_patterns=request["files"], local_dir=request["target"],
                      cache_dir=request["cache"], max_workers=2, token=False)
except Exception as exc:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    print("UF_MODEL_DOWNLOAD_ERROR=" + json.dumps({"error_type": type(exc).__name__,
          "http_status": status if isinstance(status, int) else None}))
    sys.exit(2)
print("UF_MODEL_DOWNLOAD=" + json.dumps({"huggingface_hub": __version__, "max_workers": 2}))
'''


def verify_files(target, files):
    verified = []
    for item in files:
        path = target / item["path"]
        if not path.is_file() or path.is_symlink() or target not in path.resolve().parents:
            raise EnvironmentError("A required model file is absent or escaped the target: " + item["path"])
        if path.stat().st_size != item["size"]:
            raise EnvironmentError("Model file byte size does not match the manifest: " + item["path"])
        algorithm = "sha256" if "lfs_sha256" in item else "git-blob-sha1"
        digest = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1()
        if algorithm == "git-blob-sha1":
            digest.update(("blob " + str(item["size"]) + "\0").encode("ascii"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        expected = item.get("lfs_sha256", item["blob_id"])
        if digest.hexdigest() != expected:
            raise EnvironmentError("Model file content hash does not match the manifest: " + item["path"])
        verified.append({"path": item["path"], "size": item["size"], "algorithm": algorithm,
                         "digest": digest.hexdigest()})
        print("[verified] " + item["path"], flush=True)
    return verified


def save_receipt(target, receipt):
    # Both the temporary and final receipt stay in the already checked target.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", prefix=".uf-assets-receipt-", dir=str(target), delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        os.replace(str(temporary), str(target / RECEIPT))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--configs-only", action="store_true", help="Prepare only JSON/tokenizer files; partial teacher assets")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs" / "wan_teacher_assets.json")
    parser.add_argument("--target", type=Path, default=Path(os.environ.get("UF_MODEL_PATH", str(
        ROOT / "artifacts/models/Wan2.1-T2V-1.3B-Diffusers"))))
    args = parser.parse_args(argv)
    manifest, manifest_hash = read_manifest(args.manifest)
    target = checked_target(args.target)
    inspect_existing(target, manifest, manifest_hash)
    files = [item for item in manifest["files"] if not args.configs_only
             or item["path"].endswith(".json") or item["path"].startswith("tokenizer/")]
    plan = {"mode": "execute" if args.execute else "dry-run", "repo": manifest["repo"],
            "revision": manifest["revision"], "manifest": str(args.manifest.resolve()), "manifest_sha256": manifest_hash,
            "target": str(target), "full_file_count": FILE_COUNT, "full_total_size_bytes": TOTAL_SIZE,
            "full_total_size_gb": round(TOTAL_SIZE / 1e9, 2), "selected_file_count": len(files),
            "selected_size_bytes": sum(item["size"] for item in files), "files": [item["path"] for item in files],
            "configs_only": args.configs_only, "max_workers": 2, "token": False, "gpu_checked": False,
            "note": "CPU file preparation and hashes only; no model load or GPU verification."}
    print(json.dumps(plan, indent=2, sort_keys=True), flush=True)
    if not args.execute:
        return 0
    paths = configured_paths(ROOT)
    child, locations = download_environment(paths, target)
    request = {"repo": manifest["repo"], "revision": manifest["revision"], "target": str(target),
               "files": [item["path"] for item in files], "workspace": str(paths.workspace),
               "cache": str(locations["HF_HUB_CACHE"])}
    # All path/revision gates run before any directory or receipt is created.
    target.mkdir(parents=True, exist_ok=True)
    locations["TMPDIR"].mkdir(parents=True, exist_ok=True)
    receipt = {**plan, "schema_version": 1, "status": "downloading", "started_utc": timestamp(),
               "scope": "configs-tokenizer-only" if args.configs_only else "complete-teacher-files",
               "model_loaded": False, "gpu_verified": False,
               "source_metadata_sha256": manifest.get("source_metadata_sha256")}
    save_receipt(target, receipt)
    try:
        # HF/CDN exceptions and retry logs can contain signed URLs. Capture
        # both streams, never echo/store them, and keep only controlled fields.
        result = subprocess.run([str(paths.python), "-c", DOWNLOAD, json.dumps(request)], cwd=ROOT,
                                env=child, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode:
            error_marker = "UF_MODEL_DOWNLOAD_ERROR="
            failures = [line[len(error_marker):] for line in result.stdout.splitlines() if line.startswith(error_marker)]
            if len(failures) == 1:
                failure = json.loads(failures[0])
                error_type = failure.get("error_type")
                if isinstance(error_type, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,100}", error_type):
                    receipt["download_error_type"] = error_type
                if isinstance(failure.get("http_status"), int):
                    receipt["http_status"] = failure["http_status"]
            receipt["download_returncode"] = result.returncode
            raise EnvironmentError("The managed Hugging Face download failed")
        marker = "UF_MODEL_DOWNLOAD="
        records = [line[len(marker):] for line in result.stdout.splitlines() if line.startswith(marker)]
        if len(records) != 1:
            raise EnvironmentError("The managed download subprocess returned no unique completion record")
        receipt["download_runtime"] = json.loads(records[0])
        inspect_existing(target, manifest, manifest_hash)
        receipt["verified_files"] = verify_files(target, files)
        receipt.update({"status": "partial_downloaded_verified" if args.configs_only else "downloaded_verified",
                        "finished_utc": timestamp(), "partial": args.configs_only,
                        "full_asset_hashes_verified": not args.configs_only})
    except (OSError, ValueError, EnvironmentError, subprocess.CalledProcessError) as exc:
        receipt.update({"status": "failed", "failed_utc": timestamp(), "error_type": type(exc).__name__,
                        "returncode": getattr(exc, "returncode", None), "full_asset_hashes_verified": False})
        save_receipt(target, receipt)
        raise EnvironmentError("CPU model preparation failed; review the retained same-revision receipt") from exc
    save_receipt(target, receipt)
    print("[receipt] " + str(target / RECEIPT))
    print("[status] " + receipt["status"] + "; GPU validation remains pending")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, EnvironmentError) as exc:
        print("error: " + str(exc), file=sys.stderr)
        sys.exit(2)
