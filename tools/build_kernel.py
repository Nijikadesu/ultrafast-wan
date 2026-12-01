#!/usr/bin/env python3
"""Build a local Hopper kernel wheel; default is a side-effect-free plan."""
import argparse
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
from ultrafast_wan.environment import configured_paths, verify_checkout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/wheels/kernel-sm90")
    args = parser.parse_args(argv)
    paths = configured_paths(ROOT)
    output = args.output.resolve()
    if ROOT not in output.parents:
        parser.error("Wheel output must be inside the project")
    build = Path(os.environ.get("UF_BUILD_PREFIX", str(paths.tools / "conda-envs/ultrafast-wan-build") if paths.tools else "BUILD_PREFIX_NOT_CONFIGURED"))
    python = str(paths.python) if paths.python else os.environ.get("UF_PYTHON", "UF_PYTHON_NOT_CONFIGURED")
    source = paths.fastvideo / "fastvideo-kernel"
    flags = "-DCUDA_TOOLKIT_INCLUDE=" + str(build / "targets/x86_64-linux/include") + " -DCUDAToolkit_INCLUDE_DIR=" + str(build / "targets/x86_64-linux/include") + " -DFASTVIDEO_KERNEL_BUILD_EXTENSION=ON -DCMAKE_CUDA_ARCHITECTURES=90a -DFASTVIDEO_KERNEL_BUILD_TK=OFF -DFASTVIDEO_KERNEL_BUILD_ULYSSES_A2A=OFF -DFASTVIDEO_KERNEL_BUILD_ATTN_QAT_INFER=OFF"
    commands = [
        [python, "-m", "uv", "pip", "install", "--python", python, "scikit-build-core>=0.10", "setuptools>=61", "wheel", "packaging", "psutil", "ninja"],
        [python, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(output), str(source), "-v"],
    ]
    print("[scope] Local glibc-compatible native Hopper wheel; optional TK VSA, Ulysses device A2A and FP4 QAT kernels disabled")
    print("[build-prefix]", build)
    print("[CMAKE_ARGS]", flags)
    for command in commands:
        print("[{}] {}".format("execute" if args.execute else "plan", shlex.join(command)), flush=True)
    if not args.execute:
        return 0
    reviewed = verify_checkout(paths)
    if paths.python is None or not paths.python.is_file():
        parser.error("Prepare the managed project Python and CUDA Torch first")
    required = ["nvcc", "x86_64-conda-linux-gnu-gcc", "x86_64-conda-linux-gnu-g++", "cmake", "ninja"]
    if any(not (build / "bin" / name).is_file() for name in required):
        parser.error("The managed build environment is incomplete")
    if output.exists() and list(output.glob("*.whl")):
        parser.error("Output already contains a wheel; preserve it and choose a new output directory")
    header = source / "include/cutlass"
    expected = subprocess.check_output(["git", "-C", str(paths.fastvideo), "ls-tree", "HEAD", "fastvideo-kernel/include/cutlass"], text=True).split()[2]
    actual = subprocess.check_output(["git", "-C", str(header), "rev-parse", "HEAD"], text=True).strip()
    if expected != actual:
        parser.error("Kernel CUTLASS does not match the parent gitlink")
    if subprocess.check_output(["git", "-C", str(header), "status", "--porcelain", "--ignore-submodules=all"], text=True).strip():
        parser.error("Review changes in the native kernel CUTLASS checkout")
    child = os.environ.copy()
    child.update({"CUDA_HOME": str(build), "CUDACXX": str(build / "bin/nvcc"),
                  "CC": str(build / "bin/x86_64-conda-linux-gnu-gcc"),
                  "CXX": str(build / "bin/x86_64-conda-linux-gnu-g++"),
                  "CUDAHOSTCXX": str(build / "bin/x86_64-conda-linux-gnu-g++"), "GPU_BACKEND": "CUDA",
                  "TORCH_CUDA_ARCH_LIST": "9.0a", "CMAKE_ARGS": flags,
                  "CMAKE_BUILD_PARALLEL_LEVEL": "2", "MAX_JOBS": "2", "NVCC_THREADS": "2",
                  "PATH": str(build / "bin") + os.pathsep + os.environ["PATH"],
                  "CUDA_INC_PATH": str(build / "targets/x86_64-linux/include"),
                  "CPATH": str(build / "targets/x86_64-linux/include") + (os.pathsep + os.environ["CPATH"] if os.environ.get("CPATH") else "")})
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "building", "fastvideo_commit": reviewed["commit"], "cutlass_commit": actual,
                "commands": commands, "toolchain": str(build), "cmake_args": flags, "architecture": "sm90a",
                "optional_kernels_disabled": ["TK", "ULYSSES_A2A", "ATTN_QAT_INFER"]}
    manifest["versions"] = {}
    for name, command in {"nvcc": [str(build / "bin/nvcc"), "--version"],
                          "gcc": [str(build / "bin/x86_64-conda-linux-gnu-gcc"), "--version"],
                          "cmake": [str(build / "bin/cmake"), "--version"],
                          "torch": [python, "-c", "import torch; print(torch.__version__)"],
                          "glibc": ["getconf", "GNU_LIBC_VERSION"]}.items():
        manifest["versions"][name] = subprocess.check_output(command, text=True, env=child).strip()
    record = output / "build-manifest.json"
    record.write_text(json.dumps(manifest, indent=2) + "\n")
    try:
        for command in commands:
            subprocess.run(command, cwd=ROOT, env=child, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        manifest.update({"status": "failed", "error_type": type(exc).__name__,
                         "returncode": getattr(exc, "returncode", None)})
        record.write_text(json.dumps(manifest, indent=2) + "\n")
        raise
    wheels = list(output.glob("fastvideo_kernel-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("Expected exactly one native wheel")
    with zipfile.ZipFile(wheels[0]) as archive:
        native = [name for name in archive.namelist() if name.startswith("fastvideo_kernel/_C/fastvideo_kernel_ops") and name.endswith(".so")]
    if not native:
        raise RuntimeError("Native build produced no extension; do not report native support")
    manifest.update({"status": "built_not_gpu_validated", "wheel": str(wheels[0]),
                     "sha256": hashlib.sha256(wheels[0].read_bytes()).hexdigest(), "native_extensions": native})
    record.write_text(json.dumps(manifest, indent=2) + "\n")
    print("[artifact]", wheels[0])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print("error:", exc, file=sys.stderr)
        sys.exit(2)
