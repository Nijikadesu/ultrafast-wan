#!/usr/bin/env python3
"""Reproduce FA2/FA3 wheel builds; default is a side-effect-free plan.

This tool builds wheels only. It does not install prerequisites or the produced
wheels, fetch Git checkouts, download model weights, or run GPU validation.
Only these explicit rebuild commands pass --no-cache-dir; the workspace pip
cache setting and native pip implementation remain unchanged. Use --component fa3 to build
the bounded H100 profile first rather than waiting for the larger FA2 build.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ultrafast_wan.environment import (
    EnvironmentError, configured_paths, runtime_environment, verify_checkout,
    verify_fa3_checkout, verify_wheel,
)

# Official PyPI release metadata, checked on 2026-11-30. The direct source URL
# and its hash make the FA2 source independent of a mutable package index.
FA2_VERSION = "2.8.1"
FA2_SDIST_SHA256 = "0ff003899fcb244f357905b04f622d5c9736887126dd6675f8f4bc52954e3923"
FA2_SDIST_URL = (
    "https://files.pythonhosted.org/packages/e8/6d/"
    "7066d160bdffa2f9da29a8c3957f266b17a03ca0b3bdc8fdae86d9881fe7/"
    "flash_attn-2.8.1.tar.gz"
)
FA2_SOURCE = "flash-attn @ " + FA2_SDIST_URL + "#sha256=" + FA2_SDIST_SHA256
FA3_DISABLED = (
    "FP16", "FP8", "SM80", "HDIM64", "HDIM96", "HDIM192", "HDIM256",
    "HDIMDIFF64", "HDIMDIFF192", "PAGEDKV", "APPENDKV", "LOCAL", "SOFTCAP", "PACKGQA",
)
FA3_PRESERVED = ("BACKWARD", "VARLEN", "SPLIT", "HDIM128", "CLUSTER")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def component_flags(component, jobs):
    flags = {"FLASH_ATTENTION_FORCE_BUILD": "TRUE", "FLASH_ATTENTION_SKIP_CUDA_BUILD": "FALSE",
             "FLASH_ATTENTION_TRITON_AMD_ENABLE": "FALSE", "BUILD_TARGET": "cuda",
             "MAX_JOBS": str(jobs), "NVCC_THREADS": "1"}
    if component == "fa2":
        flags["FLASH_ATTN_CUDA_ARCHS"] = "90"
    else:
        flags.update({"FLASH_ATTENTION_DISABLE_" + name: "TRUE" for name in FA3_DISABLED})
        flags.update({"FLASH_ATTENTION_DISABLE_" + name: "FALSE" for name in FA3_PRESERVED})
    return flags


def build_command(paths, component, output):
    python = str(paths.python) if paths.python else "<UF_ENV_PREFIX>/bin/python"
    source = FA2_SOURCE if component == "fa2" else str(ROOT / "third_party/flash-attention/hopper")
    return ["bash", str(ROOT / "scripts/with_cuda_toolchain.sh"), python, "-m", "pip", "wheel",
            "--no-deps", "--no-build-isolation", "--no-cache-dir", "--wheel-dir", str(output), source, "-v"]


PREREQUISITES = r'''
import importlib, importlib.metadata, json, os, subprocess, sys
import torch
packages = {}
for name in ("packaging", "ninja", "psutil", "setuptools", "wheel"):
    importlib.import_module(name)
    packages[name] = importlib.metadata.version(name)
if torch.version.cuda is None:
    raise RuntimeError("The project Torch build has no CUDA support")
versions = {}
build = os.environ["UF_BUILD_PREFIX"]
for name, command in {
    "nvcc": [build + "/bin/nvcc", "--version"],
    "gcc": [os.environ["CC"], "--version"],
    "g++": [os.environ["CXX"], "--version"],
    "cmake": [build + "/bin/cmake", "--version"],
    "ninja": [build + "/bin/ninja", "--version"],
}.items():
    versions[name] = subprocess.check_output(command, text=True).strip()
try:
    glibc = os.confstr("CS_GNU_LIBC_VERSION")
except (AttributeError, OSError, ValueError):
    glibc = None
print("UF_ATTN_BUILD_PREREQUISITES=" + json.dumps({
    "python": sys.version, "executable": sys.executable,
    "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
    "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
    "packages": packages, "toolchain": versions, "glibc": glibc,
}, sort_keys=True))
'''


def inspect_prerequisites(paths, build, child, torch_pin):
    if paths.python is None or not paths.python.is_file():
        raise EnvironmentError("Prepare the named project Python and pinned CUDA Torch first")
    if paths.tools is None or not build.is_absolute() or paths.tools not in build.parents:
        raise EnvironmentError("UF_BUILD_PREFIX must be an absolute managed tools environment path")
    required = ("nvcc", "x86_64-conda-linux-gnu-gcc", "x86_64-conda-linux-gnu-g++", "cmake", "ninja")
    if any(not os.access(str(build / "bin" / name), os.X_OK) for name in required):
        raise EnvironmentError("The managed CUDA build environment is incomplete")
    command = ["bash", str(ROOT / "scripts/with_cuda_toolchain.sh"), str(paths.python), "-c", PREREQUISITES]
    result = subprocess.run(command, cwd=ROOT, env=child, text=True, capture_output=True)
    if result.returncode:
        raise EnvironmentError("Build prerequisites failed: require pinned CUDA Torch, packaging, ninja, psutil, setuptools and wheel")
    marker = "UF_ATTN_BUILD_PREREQUISITES="
    records = [line[len(marker):] for line in result.stdout.splitlines() if line.startswith(marker)]
    if len(records) != 1:
        raise EnvironmentError("The managed build prerequisite probe returned no unique record")
    record = json.loads(records[0])
    if record["torch"].split("+")[0] != torch_pin:
        raise EnvironmentError("Installed Torch does not match the locked FastVideo dependency")
    return record


def save_manifest(path, manifest):
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def build_component(paths, component, output, jobs, reviewed, fa3_reviewed, prerequisites, child):
    output.mkdir(parents=True, exist_ok=True)
    command = build_command(paths, component, output)
    flags = component_flags(component, jobs)
    source = ({"kind": "pypi_sdist", "version": reviewed["flash_attn_pin"],
               "url": FA2_SDIST_URL, "sha256": FA2_SDIST_SHA256,
               "hash_enforcement": "pip source URL hash fragment"}
              if component == "fa2" else {"kind": "locked_git_hopper", **fa3_reviewed})
    manifest = {"schema_version": 1, "component": component, "status": "building", "started_utc": timestamp(),
                "fastvideo_commit": reviewed["commit"], "source": source,
                "command": command, "build_flags": flags,
                "prerequisites": prerequisites, "build_prefix": child["UF_BUILD_PREFIX"],
                "profile": "Hopper sm90 FA2" if component == "fa2" else "H100 BF16 head128 FA3",
                "gpu_validation": "not_run", "scope": "wheel build only; does not install its output"}
    record = output / "build-manifest.json"
    log = output / "build.log"
    manifest["log"] = str(log)
    save_manifest(record, manifest)
    build_env = dict(child)
    build_env.update(flags)
    # Public source versions are used by the installer metadata gates. Avoid an
    # inherited local-version suffix changing the resulting distribution version.
    build_env.pop("FLASH_ATTN_LOCAL_VERSION", None)
    try:
        print("[building] {} -> {}".format(component, log), flush=True)
        with log.open("w") as stream:
            subprocess.run(command, cwd=ROOT, env=build_env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        wheels = list(output.glob("*.whl"))
        if len(wheels) != 1:
            raise EnvironmentError("Expected exactly one wheel for " + component)
        expected_name = "flash-attn" if component == "fa2" else "flash-attn-3"
        expected_version = reviewed["flash_attn_pin"] if component == "fa2" else fa3_reviewed["version"]
        metadata = verify_wheel(wheels[0], expected_name, expected_version, component + " build output")
        with zipfile.ZipFile(wheels[0]) as archive:
            native = [name for name in archive.namelist() if name.endswith(".so")]
        if not native:
            raise EnvironmentError("Attention wheel has no native extension; do not report a native build")
        manifest.update({"status": "built_not_gpu_validated", "finished_utc": timestamp(),
                         "wheel": metadata, "wheel_sha256": sha256_file(wheels[0]), "native_extensions": native})
        save_manifest(record, manifest)
        print("[artifact] {}".format(wheels[0]), flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        manifest.update({"status": "failed", "finished_utc": timestamp(), "error_type": type(exc).__name__,
                         "returncode": getattr(exc, "returncode", None)})
        save_manifest(record, manifest)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("fa2", "fa3", "all"), default="all")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/wheels/attention-sm90/components")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    output = args.output.expanduser().resolve()
    if ROOT not in output.parents:
        parser.error("Wheel output must be inside the project")
    paths = configured_paths(ROOT)
    components = ("fa2", "fa3") if args.component == "all" else (args.component,)
    destinations = {component: (output / component).resolve() for component in components}
    if any(ROOT not in destination.parents for destination in destinations.values()):
        parser.error("Each component output must resolve inside the project; symlink escapes are refused")
    for component in components:
        print(json.dumps({"mode": "execute" if args.execute else "dry-run", "component": component,
                          "output": str(destinations[component]), "build_flags": component_flags(component, args.jobs),
                          "command": shlex.join(build_command(paths, component, destinations[component])),
                          "note": "No prerequisite installation, weight download, or GPU validation is performed."}, sort_keys=True))
    if not args.execute:
        return 0
    reviewed = verify_checkout(paths)
    if not reviewed.get("flash_attn_pin"):
        raise EnvironmentError("The locked FastVideo source has no exact FlashAttention-2 pin")
    if "fa2" in components and reviewed["flash_attn_pin"] != FA2_VERSION:
        raise EnvironmentError("The FastVideo FA2 pin changed; review the source archive and its hash before building")
    fa3_reviewed = verify_fa3_checkout(paths) if "fa3" in components else None
    for component in components:
        destination = destinations[component]
        if destination.exists() and list(destination.rglob("*.whl")):
            raise EnvironmentError("Output already contains a wheel; preserve it and choose a new --output")
    default_build = paths.tools / "conda-envs/ultrafast-wan-build" if paths.tools else Path("BUILD_PREFIX_NOT_CONFIGURED")
    build = Path(os.environ.get("UF_BUILD_PREFIX", str(default_build))).expanduser().resolve()
    child = runtime_environment(paths)
    child["UF_BUILD_PREFIX"] = str(build)
    child["MAX_JOBS"] = str(args.jobs)
    child["NVCC_THREADS"] = "1"
    prerequisites = inspect_prerequisites(paths, build, child, reviewed["torch_pin"])
    for component in components:
        build_component(paths, component, destinations[component], args.jobs, reviewed, fa3_reviewed, prerequisites, child)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        print("error:", exc, file=sys.stderr)
        sys.exit(2)
