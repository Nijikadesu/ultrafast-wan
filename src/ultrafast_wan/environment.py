"""Dependency-free environment planning and explicitly requested preflight checks.

The controller runs on the host Python; imports of GPU packages run only in the
project Conda interpreter. Importing this module never installs or probes GPUs.
"""
from __future__ import annotations

import argparse
import ast
from email.parser import Parser
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass

if not __package__:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultrafast_wan.source_checks import SourceCheckError, verify_source


class EnvironmentError(RuntimeError):
    """An environment gate failed; no fallback to the active/base environment."""


@dataclass(frozen=True)
class Paths:
    project: Path
    workspace: Path | None
    tools: Path | None
    prefix: Path | None
    python: Path | None
    fastvideo: Path
    name: str


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _repository_url(value: str) -> str:
    value = value.rstrip("/")
    return value[:-4] if value.endswith(".git") else value


def configured_paths(project: Path, env: dict[str, str] | None = None) -> Paths:
    env = dict(os.environ if env is None else env)
    project = project.expanduser().resolve()
    name = env.get("UF_ENV_NAME", "ultrafast-wan")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise EnvironmentError("UF_ENV_NAME must be a simple project environment name")
    if name.lower() in {"base", "root"}:
        raise EnvironmentError("The base/root environment may not be used")
    for variable in ("WORKSPACE_ROOT", "TOOLS_ROOT", "UF_ENV_PREFIX", "UF_PYTHON", "UF_FASTVIDEO_DIR"):
        if env.get(variable) and not Path(env[variable]).expanduser().is_absolute():
            raise EnvironmentError(f"{variable} must be an absolute path")
    workspace = Path(env["WORKSPACE_ROOT"]).resolve() if env.get("WORKSPACE_ROOT") else None
    tools = Path(env["TOOLS_ROOT"]).resolve() if env.get("TOOLS_ROOT") else None
    prefix = None
    python = None
    if tools is not None:
        if workspace is None or tools == workspace or not _inside(tools, workspace):
            raise EnvironmentError("TOOLS_ROOT must be a tools directory inside WORKSPACE_ROOT")
        expected = tools / "conda-envs" / name
        prefix = Path(env.get("UF_ENV_PREFIX", str(expected))).expanduser().resolve()
        if prefix != expected:
            raise EnvironmentError("UF_ENV_PREFIX must be TOOLS_ROOT/conda-envs/UF_ENV_NAME")
        if _inside(prefix, Path.home()):
            raise EnvironmentError("Choose a workspace outside HOME")
        manager = env.get("UF_CONDA_EXE") or env.get("CONDA_EXE") or shutil.which("conda", path=env.get("PATH", ""))
        if manager:
            executable = Path(manager).expanduser().resolve()
            if executable.parent.name in {"bin", "condabin"} and _inside(prefix, executable.parent.parent):
                raise EnvironmentError("Keep the project environment outside the Conda installation")
        # Reject symlinks rather than allowing an approved-looking path to escape.
        lexical = Path(env.get("UF_ENV_PREFIX", str(expected))).expanduser().absolute()
        for ancestor in (lexical, *lexical.parents):
            if ancestor.is_symlink():
                raise EnvironmentError("Environment paths may not traverse symlinks")
            if ancestor == workspace:
                break
        python = prefix / "bin" / "python"
        if env.get("UF_PYTHON") and Path(env["UF_PYTHON"]).absolute() != python:
            raise EnvironmentError("UF_PYTHON must be the named project environment interpreter")
    elif env.get("UF_ENV_PREFIX") or env.get("UF_PYTHON"):
        # common.sh supplies this exact portable placeholder on a CPU host.
        # It is never an executable installation target without workspace tools.
        placeholder = project / ".runtime" / "envs" / name
        if (Path(env.get("UF_ENV_PREFIX", str(placeholder))).absolute() != placeholder
                or Path(env.get("UF_PYTHON", str(placeholder / "bin" / "python"))).absolute()
                != placeholder / "bin" / "python"):
            raise EnvironmentError("Explicit environment paths require WORKSPACE_ROOT and TOOLS_ROOT")
    fastvideo = Path(env.get("UF_FASTVIDEO_DIR", str(project / "third_party" / "FastVideo"))).resolve()
    if fastvideo != project / "third_party" / "FastVideo":
        raise EnvironmentError("FastVideo must use the project's locked third_party/FastVideo checkout")
    return Paths(project, workspace, tools, prefix, python, fastvideo, name)


def locked_repository(project: Path, name: str, official_url: str) -> dict[str, str]:
    try:
        data = json.loads((project / "configs" / "upstreams.lock.json").read_text())
        entries = data["repositories"]
        selected = [entry for entry in entries if entry["name"].lower() == name.lower()]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EnvironmentError("Cannot read the upstream repository lock") from exc
    if data.get("schema_version") != 1 or len(selected) != 1:
        raise EnvironmentError(f"Expected exactly one {name} entry in lock schema 1")
    selected_entry = selected[0]
    if not re.fullmatch(r"[0-9a-f]{40}", selected_entry.get("commit", "")):
        raise EnvironmentError(f"{name} must be locked to a full lowercase Git commit SHA")
    if _repository_url(selected_entry.get("url", "")) != official_url:
        raise EnvironmentError(f"The {name} lock must identify the official repository")
    return selected_entry


def locked_fastvideo(project: Path) -> dict[str, str]:
    return locked_repository(project, "FastVideo", "https://github.com/hao-ai-lab/FastVideo")


def _read_command(argv: list[str], cwd: Path | None = None,
                  child_env: dict[str, str] | None = None) -> str:
    try:
        result = subprocess.run(argv, cwd=cwd, env=child_env, check=True, text=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        # Do not echo stderr: tool configuration can contain credentials/URLs.
        raise EnvironmentError(f"Read-only command failed: {Path(argv[0]).name}") from exc
    return result.stdout.strip()


def runtime_environment(paths: Paths) -> dict[str, str]:
    child_env = os.environ.copy()
    child_env["CONDA_REGISTER_ENVS"] = "false"
    default_build = (paths.tools / "conda-envs" / "ultrafast-wan-build" if paths.tools is not None
                     else paths.project / ".runtime" / "build")
    build_prefix = child_env.get("UF_BUILD_PREFIX") or str(default_build)
    child_env["UF_BUILD_PREFIX"] = build_prefix
    for variable, executable in (("CC", "x86_64-conda-linux-gnu-gcc"),
                                 ("CXX", "x86_64-conda-linux-gnu-g++")):
        compiler = Path(build_prefix) / "bin" / executable
        if compiler.is_file() and os.access(str(compiler), os.X_OK):
            child_env.setdefault(variable, str(compiler))
    if paths.workspace is not None:
        cache = paths.workspace / ".workspace-env" / "cache"
        for key, suffix in (("XDG_CACHE_HOME", ""), ("UV_CACHE_DIR", "uv"), ("TORCH_EXTENSIONS_DIR", "torch_extensions"),
                            ("CUDA_CACHE_PATH", "cuda"), ("TRITON_CACHE_DIR", "triton"),
                            ("FLASH_ATTENTION_HOME", "flash-attention"), ("CUTE_DSL_CACHE_DIR", "cute-dsl"),
                            ("TVM_FFI_CACHE_DIR", "tvm-ffi"), ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
                            ("MPLCONFIGDIR", "matplotlib")):
            child_env.setdefault(key, str(cache / suffix))
        child_env.setdefault("FLASHINFER_WORKSPACE_BASE", str(paths.workspace / ".workspace-env"))
    # Preserve HOME, CONDA_ENVS_PATH, pip cache, HF credentials and caches.
    return child_env


def verify_checkout(paths: Paths) -> dict[str, object]:
    lock = locked_fastvideo(paths.project)
    checkout = paths.fastvideo
    if not checkout.is_dir():
        raise EnvironmentError("Fetch the locked FastVideo checkout before installation/static preflight")
    try:
        source = verify_source(paths.project, checkout, lock, read_command=_read_command)
    except SourceCheckError as exc:
        raise EnvironmentError(str(exc)) from exc
    try:
        metadata = (checkout / "pyproject.toml").read_text()
    except OSError as exc:
        raise EnvironmentError("The locked checkout has no readable pyproject.toml") from exc
    torch_pins = re.findall(r'^\s*["\']torch==([^"\']+)["\']\s*,?\s*$', metadata, flags=re.MULTILINE)
    if len(torch_pins) != 1:
        raise EnvironmentError("Expected one exact upstream torch pin; review changed installation guidance")
    kernel_pins = sorted(set(re.findall(r'^[ \t]*["\']fastvideo-kernel==([^;"\'\s]+)', metadata, flags=re.MULTILINE)))
    if len(kernel_pins) != 1:
        raise EnvironmentError("Expected one exact upstream fastvideo-kernel pin; review changed installation guidance")
    backends = sorted(set(re.findall(r"UV_TORCH_BACKEND=(cu[0-9]+)", metadata)))
    if not backends:
        raise EnvironmentError("No CUDA backend guidance found in pinned pyproject; manual review required")
    flash_pins = re.findall(r"flash-attn==([0-9][0-9A-Za-z.+_-]*)", metadata)
    return {**source, "torch_pin": torch_pins[0], "kernel_pin": kernel_pins[0], "supported_backends": backends,
            "flash_attn_pin": flash_pins[0] if flash_pins else None,
            "upstream_lock_files": [name for name in ("uv.lock", "requirements.lock") if (checkout / name).is_file()]}


def verify_fa3_checkout(paths: Paths) -> dict[str, str]:
    lock = locked_repository(paths.project, "flash-attention", "https://github.com/Dao-AILab/flash-attention")
    checkout = paths.project / "third_party" / "flash-attention"
    if not (checkout / "hopper" / "setup.py").is_file():
        raise EnvironmentError("FA3 requires the locked flash-attention checkout with its hopper source")
    if Path(_read_command(["git", "-C", str(checkout), "rev-parse", "--show-toplevel"])).resolve() != checkout:
        raise EnvironmentError("flash-attention must be an independent locked checkout")
    if _read_command(["git", "-C", str(checkout), "rev-parse", "HEAD"]) != lock["commit"]:
        raise EnvironmentError("flash-attention HEAD does not match the upstream lock")
    origin = _read_command(["git", "-C", str(checkout), "remote", "get-url", "origin"])
    if _repository_url(origin) != _repository_url(lock["url"]):
        raise EnvironmentError("flash-attention origin does not match its locked official URL")
    parent_git = ["git", "-C", str(checkout)]
    # Inspect staged gitlinks explicitly, but do not enter unrelated working
    # submodules (for example ROCm dependencies) on an H100 installation.
    if (_read_command(parent_git + ["diff", "--cached", "--name-only", "--ignore-submodules=none", "HEAD", "--"])
            or _read_command(parent_git + ["status", "--porcelain", "--ignore-submodules=all"])):
        raise EnvironmentError("Review changes in flash-attention before building FA3")
    gitlink = _read_command(parent_git + ["ls-tree", "HEAD", "--", "csrc/cutlass"])
    matched = re.fullmatch(r"160000 commit ([0-9a-f]{40})\tcsrc/cutlass", gitlink)
    if matched is None:
        raise EnvironmentError("The locked flash-attention source has no exact CUTLASS gitlink")
    cutlass_commit = matched.group(1)
    cutlass = checkout / "csrc" / "cutlass"
    # Scope shared-filesystem Git trust to this exact required dependency and this subprocess.
    # Do not add global safe.directory entries or trust unrelated submodules.
    cutlass_git = ["git", "-c", "safe.directory=" + str(cutlass), "-C", str(cutlass)]
    if Path(_read_command(cutlass_git + ["rev-parse", "--show-toplevel"])).resolve() != cutlass:
        raise EnvironmentError("Initialize the locked csrc/cutlass submodule before building FA3")
    if _read_command(cutlass_git + ["rev-parse", "HEAD"]) != cutlass_commit:
        raise EnvironmentError("CUTLASS HEAD does not match flash-attention's locked gitlink")
    if (_read_command(cutlass_git + ["diff", "--cached", "--name-only", "--ignore-submodules=none", "HEAD", "--"])
            or _read_command(cutlass_git + ["status", "--porcelain", "--ignore-submodules=all"])):
        raise EnvironmentError("Review changes in the required CUTLASS source before building FA3")
    return {"commit": lock["commit"], "source": str(checkout / "hopper"), "cutlass_commit": cutlass_commit,
            "version": fa3_source_version(checkout / "hopper")}


def fa3_source_version(hopper: Path) -> str:
    """Read the pinned setup's literal public version without executing setup.py."""
    try:
        setup_tree = ast.parse((hopper / "setup.py").read_text())
        version_tree = ast.parse((hopper / "__init__.py").read_text())
    except (OSError, SyntaxError) as exc:
        raise EnvironmentError("Cannot inspect the pinned Hopper version source") from exc
    functions = [node for node in setup_tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "get_package_version"]
    reads_init = len(functions) == 1 and any(
        isinstance(node, ast.Constant) and node.value == "__init__.py" for node in ast.walk(functions[0]))
    setup_uses_version = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup"
        and any(keyword.arg == "version" and isinstance(keyword.value, ast.Call)
                and isinstance(keyword.value.func, ast.Name) and keyword.value.func.id == "get_package_version"
                for keyword in node.keywords) for node in ast.walk(setup_tree))
    if not reads_init or not setup_uses_version:
        raise EnvironmentError("Pinned Hopper setup version logic changed; review it before wheel installation")
    versions = []
    for node in version_tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "__version__"
                                                for target in node.targets):
            try:
                versions.append(ast.literal_eval(node.value))
            except (ValueError, TypeError) as exc:
                raise EnvironmentError("Hopper public version must be a literal string") from exc
    if len(versions) != 1 or not isinstance(versions[0], str) or not versions[0]:
        raise EnvironmentError("Hopper must declare exactly one literal public version")
    return versions[0]


def glibc_version() -> tuple[int, int] | None:
    """Report a positively identified Linux glibc; do not guess on other hosts."""
    if sys.platform != "linux":
        return None
    try:
        reported = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, OSError, ValueError):
        return None
    matched = re.fullmatch(r"glibc\s+(\d+)\.(\d+)(?:\.\d+)?", reported or "")
    return (int(matched.group(1)), int(matched.group(2))) if matched else None


def verify_wheel(wheel: Path, expected_name: str, expected_version: str | None,
                 argument: str) -> dict[str, str]:
    if not expected_version:
        raise EnvironmentError(f"{argument} requires an exact pinned {expected_name} dependency version")
    if not wheel.is_file() or wheel.suffix != ".whl":
        raise EnvironmentError(f"{argument} must identify an existing wheel file")
    try:
        with zipfile.ZipFile(wheel) as archive:
            metadata_files = [item for item in archive.infolist() if item.filename.endswith(".dist-info/METADATA")]
            if len(metadata_files) != 1 or metadata_files[0].file_size > 1024 * 1024:
                raise EnvironmentError("Wheel must contain one bounded dist-info/METADATA record")
            metadata = Parser().parsestr(archive.read(metadata_files[0]).decode("utf-8"))
    except (OSError, ValueError, UnicodeError, zipfile.BadZipFile, RuntimeError) as exc:
        raise EnvironmentError(f"Cannot read {expected_name} wheel metadata") from exc
    names = metadata.get_all("Name", [])
    versions = metadata.get_all("Version", [])
    normalized_name = re.sub(r"[-_.]+", "-", names[0]).lower() if len(names) == 1 else ""
    if normalized_name != expected_name or versions != [expected_version]:
        raise EnvironmentError(f"Wheel METADATA Name/Version does not match the pinned {expected_name} dependency")
    return {"path": str(wheel), "name": normalized_name, "version": expected_version}


def verify_kernel_wheel(wheel: Path, expected_version: str | None) -> dict[str, str]:
    return verify_wheel(wheel, "fastvideo-kernel", expected_version, "--kernel-wheel")


def installation_plan(paths: Paths, backend: str | None, attention: str,
                      reviewed: dict[str, object] | None,
                      kernel_wheel: Path | None = None,
                      fa2_wheel: Path | None = None, fa3_wheel: Path | None = None) -> list[list[str]]:
    prefix = str(paths.prefix) if paths.prefix else "<TOOLS_ROOT>/conda-envs/" + paths.name
    python = str(paths.python) if paths.python else prefix + "/bin/python"
    commands = []
    if paths.python is None or not paths.python.is_file():
        commands.append(["conda", "create", "--prefix", prefix, "python=3.12", "pip", "--yes"])
    commands.append([python, "-m", "pip", "install", "--no-user", "--disable-pip-version-check", "uv"])
    commands.append([python, "-m", "uv", "pip", "install", "--python", python,
                     "--torch-backend", backend or "<choose-from-pinned-upstream>",
                     "-e", str(paths.fastvideo)])
    if kernel_wheel is not None:
        # Keep the verified native artifact as a direct resolver input, so a
        # later full dependency install cannot silently select the PyPI wheel.
        commands[-1].append(str(kernel_wheel))
    if attention == "fa3" and (fa2_wheel is None or fa3_wheel is None):
        commands.append([python, "-m", "uv", "pip", "install", "--python", python,
                         "packaging", "ninja"])
    if attention in ("fa2", "fa3"):
        flash_pin = reviewed.get("flash_attn_pin") if reviewed else None
        if fa2_wheel is not None:
            commands.append([python, "-m", "uv", "pip", "install", "--python", python, str(fa2_wheel)])
        else:
            commands.append([python, "-m", "uv", "pip", "install", "--python", python,
                             "flash-attn==" + str(flash_pin or "<review-pinned-pyproject>"),
                             "--no-build-isolation"])
    if attention == "fa3":
        if fa3_wheel is not None:
            commands.append([python, "-m", "uv", "pip", "install", "--python", python, str(fa3_wheel)])
        else:
            commands.append([python, "-m", "uv", "pip", "install", "--python", python,
                             "--no-build-isolation", str(paths.project / "third_party" / "flash-attention" / "hopper")])
    return commands


def install(paths: Paths, args: argparse.Namespace) -> dict[str, object]:
    if getattr(args, "cpu", False):
        raise EnvironmentError("--cpu is available only for preflight")
    reviewed = None
    wheel_argument = getattr(args, "kernel_wheel", None)
    kernel_wheel = Path(wheel_argument).expanduser().resolve() if wheel_argument is not None else None
    fa2_argument = getattr(args, "fa2_wheel", None)
    fa3_argument = getattr(args, "fa3_wheel", None)
    fa2_wheel = Path(fa2_argument).expanduser().resolve() if fa2_argument is not None else None
    fa3_wheel = Path(fa3_argument).expanduser().resolve() if fa3_argument is not None else None
    if fa3_wheel is not None and args.attention != "fa3":
        raise EnvironmentError("--fa3-wheel requires --attention fa3")
    if fa2_wheel is not None and args.attention not in ("fa2", "fa3"):
        raise EnvironmentError("--fa2-wheel requires --attention fa2 or fa3")
    kernel_metadata = None
    fa2_metadata = None
    fa3_metadata = None
    if args.execute:
        if any(os.environ.get(key) for key in ("PIP_TARGET", "PIP_PREFIX", "PYTHONUSERBASE")):
            raise EnvironmentError("Pip installation redirects must be cleared before modifying the project environment")
        if paths.prefix is None or paths.python is None or paths.workspace is None:
            raise EnvironmentError("Source the workspace activation and configure workspace tools before --execute")
        reviewed = verify_checkout(paths)
        identified_glibc = glibc_version()
        if kernel_wheel is None and identified_glibc is not None and identified_glibc < (2, 34):
            raise EnvironmentError("glibc < 2.34 requires a source-built native fastvideo-kernel wheel via --kernel-wheel; do not relabel an incompatible wheel")
        if kernel_wheel is not None:
            kernel_metadata = verify_kernel_wheel(kernel_wheel, reviewed.get("kernel_pin"))
        if args.attention == "fa3":
            reviewed["fa3_source"] = verify_fa3_checkout(paths)
        if args.torch_backend not in reviewed["supported_backends"]:
            raise EnvironmentError("Choose --torch-backend explicitly from the pinned pyproject CUDA guidance")
        if args.attention in ("fa2", "fa3") and not reviewed["flash_attn_pin"]:
            raise EnvironmentError("No exact FlashAttention installation pin was found in the reviewed upstream")
        if fa2_wheel is not None:
            fa2_metadata = verify_wheel(fa2_wheel, "flash-attn", reviewed["flash_attn_pin"], "--fa2-wheel")
        if fa3_wheel is not None:
            fa3_metadata = verify_wheel(fa3_wheel, "flash-attn-3", reviewed["fa3_source"]["version"], "--fa3-wheel")
        if paths.prefix.exists() and not (paths.prefix / "conda-meta" / "history").is_file():
            raise EnvironmentError("Refusing to modify an existing path that is not a Conda environment")
        if paths.python.is_file():
            version = _read_command([str(paths.python), "-c", "import sys; print('.'.join(map(str, sys.version_info[:2])))"])
            if version != "3.12":
                raise EnvironmentError("The project environment exists with another Python version; review it explicitly")
    commands = installation_plan(paths, args.torch_backend, args.attention, reviewed, kernel_wheel, fa2_wheel, fa3_wheel)
    if args.execute:
        if not shutil.which("conda"):
            raise EnvironmentError("Conda is not available after workspace activation")
        child_env = runtime_environment(paths)
        for command in commands:
            try:
                subprocess.run(command, check=True, env=child_env, cwd=paths.fastvideo)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise EnvironmentError("Installation failed; inspect the tool output without changing upstream pins") from exc
    return {"mode": "executed" if args.execute else "dry-run", "action": "install",
            "checkout_verified": reviewed is not None, "upstream": reviewed,
            "commands": [shlex.join(command) for command in commands],
            "attention": args.attention,
            "kernel_wheel": kernel_metadata or ({"path": str(kernel_wheel), "verified": False} if kernel_wheel else None),
            "fa2_wheel": fa2_metadata or ({"path": str(fa2_wheel), "verified": False} if fa2_wheel else None),
            "fa3_wheel": fa3_metadata or ({"path": str(fa3_wheel), "verified": False} if fa3_wheel else None),
            "note": "Dry-run performs no installation, environment creation, download, or GPU probe."}


CPU_IMPORT_MODULES = ("torch", "numpy", "transformers", "diffusers", "datasets", "pyarrow", "av", "cv2", "yaml")

CPU_PROBE = r'''
import importlib, importlib.metadata, importlib.util, json, sys
result = {"python_version": list(sys.version_info[:3]), "imports": {}, "versions": {},
          "fastvideo_origin": None}
for name in ("torch", "numpy", "transformers", "diffusers", "datasets", "pyarrow", "av", "cv2", "yaml"):
    try:
        importlib.import_module(name)
        result["imports"][name] = True
    except Exception as exc:
        result["imports"][name] = False
        result.setdefault("import_error_types", {})[name] = type(exc).__name__
for distribution in json.loads(sys.argv[1]):
    try:
        result["versions"][distribution] = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        result["versions"][distribution] = None
try:
    spec = importlib.util.find_spec("fastvideo")
    result["fastvideo_origin"] = None if spec is None else spec.origin
except Exception as exc:
    result["fastvideo_spec_error_type"] = type(exc).__name__
print("UF_PROBE_JSON=" + json.dumps(result, sort_keys=True))
'''


PROBE = r'''
import importlib, importlib.metadata, json, os, sys
from pathlib import Path
os.environ["FASTVIDEO_FA4"] = "0"
os.environ["FASTVIDEO_ATTENTION_BACKEND"] = "TORCH_SDPA" if sys.argv[1] == "sdpa" else "FLASH_ATTN"
result = {"python_version": list(sys.version_info[:3]), "imports": {}, "versions": {},
          "attention_backend": sys.argv[1], "native_extension": None,
          "native_kernel_forward_passed": False, "native_kernel_scope": "forward_only",
          "native_kernel_max_abs_errors": {}, "native_kernel_gpu_checks": [],
          "native_kernel_tolerance": {"rtol": 1e-2, "atol": 1e-2}}
native_module_name = "fastvideo_kernel._C.fastvideo_kernel_ops"
modules = ["torch", "fastvideo", "transformers", "diffusers", "datasets", "pyarrow", "av",
           "fastvideo_kernel", native_module_name]
if sys.argv[1] in ("fa2", "fa3"):
    modules.append("flash_attn")
for name in modules:
    try:
        module = importlib.import_module(name)
        result["imports"][name] = True
        distribution = {"flash_attn": "flash-attn", "av": "av", "fastvideo_kernel": "fastvideo-kernel",
                        native_module_name: "fastvideo-kernel"}.get(name, name)
        version_key = "fastvideo-kernel" if distribution == "fastvideo-kernel" else name
        try:
            result["versions"][version_key] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            result["versions"][version_key] = (None if distribution in ("fastvideo-kernel", "flash-attn")
                                                else getattr(module, "__version__", None))
        if distribution == "flash-attn":
            # Keep the existing import-name receipt and expose the canonical
            # installed distribution name used by the pinned-version gate.
            result["versions"]["flash-attn"] = result["versions"][version_key]
    except Exception as exc:
        result["imports"][name] = False
        result.setdefault("import_error_types", {})[name] = type(exc).__name__
attention_module = None
no_pad_module = None
if sys.argv[1] == "fa3":
    try:
        result["versions"]["flash-attn-3"] = importlib.metadata.version("flash-attn-3")
    except importlib.metadata.PackageNotFoundError:
        result["versions"]["flash-attn-3"] = None
    # This exact FastVideo revision requires the standalone import layout.
    try:
        attention_module = importlib.import_module("flash_attn_interface")
        loader = importlib.import_module("fastvideo.attention.utils.flash_attn_default")
        result["fastvideo_fa_version"] = getattr(loader, "fa_version", None)
        if str(result["fastvideo_fa_version"]) != "3":
            attention_module = None
    except Exception as exc:
        result["import_error_types"] = {**result.get("import_error_types", {}), "fa3": type(exc).__name__}
    result["imports"]["fa3"] = attention_module is not None
    result["fa3_no_pad_imported"] = False
    result["attention_varlen_backward_passed"] = False
    try:
        no_pad_module = importlib.import_module("fastvideo.attention.utils.flash_attn_no_pad")
        result["fastvideo_varlen_fa_version"] = getattr(no_pad_module, "_FA_VARLEN_VERSION", None)
        result["fa3_no_pad_imported"] = str(result["fastvideo_varlen_fa_version"]) == "3"
    except Exception as exc:
        result["import_error_types"] = {**result.get("import_error_types", {}), "fa3_no_pad": type(exc).__name__}
    result["imports"]["fa3_no_pad"] = result["fa3_no_pad_imported"]
if result["imports"].get("torch"):
    import torch
    result["torch_cuda_build"] = torch.version.cuda
    result["cuda_available"] = torch.cuda.is_available()
    result["gpus"] = []
    if result["cuda_available"]:
        for index in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(index)
            result["gpus"].append({"index": index, "name": prop.name,
                                   "total_memory_bytes": prop.total_memory,
                                   "capability": list(torch.cuda.get_device_capability(index))})
    if result["imports"].get(native_module_name):
        try:
            ext = sys.modules[native_module_name]
            native_path = Path(ext.__file__).resolve()
            result["native_extension"] = str(native_path)
            if (not native_path.is_file() or native_path.suffix != ".so"
                    or Path(sys.prefix).resolve() not in native_path.parents):
                raise RuntimeError("Native extension is not an installed shared library in the project interpreter prefix")
            if result["cuda_available"] and len(result["gpus"]) == int(sys.argv[2]):
                for device in range(torch.cuda.device_count()):
                    # These bindings use the current CUDA stream, so explicitly
                    # select each device rather than only placing tensors on it.
                    with torch.cuda.device(device), torch.inference_mode():
                        generator = torch.Generator(device=f"cuda:{device}").manual_seed(0)
                        x = torch.randn((8, 1024), generator=generator, device=f"cuda:{device}",
                                        dtype=torch.bfloat16).contiguous()
                        weight = (1 + 0.1 * torch.randn((1024,), generator=generator, device=f"cuda:{device}")).to(torch.bfloat16)
                        bias = (0.1 * torch.randn((1024,), generator=generator, device=f"cuda:{device}")).to(torch.bfloat16)
                        eps = 1e-5
                        # Direct pybind CUDA entry points; FastRMSNorm and
                        # FastLayerNorm wrappers use Triton and are not used.
                        rms = ext.rms_norm_cuda(x, eps, weight, None)
                        layer = ext.layer_norm_cuda(x, eps, weight, bias, None)
                        torch.cuda.synchronize(device)
                        xf, wf, bf = x.float(), weight.float(), bias.float()
                        rms_ref = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * wf).to(torch.bfloat16)
                        layer_ref = torch.nn.functional.layer_norm(xf, (1024,), wf, bf, eps).to(torch.bfloat16)
                        pairs = (("rms_norm_cuda", rms, rms_ref), ("layer_norm_cuda", layer, layer_ref))
                        for name, actual, reference in pairs:
                            if (actual.shape != x.shape or actual.dtype != torch.bfloat16
                                    or not torch.isfinite(actual).all().item()):
                                raise RuntimeError("Native kernel output shape, dtype, or finiteness failed")
                        errors = {name: (actual.float() - reference.float()).abs().max().item()
                                  for name, actual, reference in pairs}
                        entry = {"index": device, "max_abs_errors": errors, "passed": False}
                        result["native_kernel_gpu_checks"].append(entry)
                        for name, actual, reference in pairs:
                            result["native_kernel_max_abs_errors"][name] = max(
                                result["native_kernel_max_abs_errors"].get(name, 0.0), errors[name])
                            torch.testing.assert_close(actual, reference, rtol=1e-2, atol=1e-2)
                        entry["passed"] = True
                        del x, weight, bias, rms, layer, xf, wf, bf, rms_ref, layer_ref, pairs
                result["native_kernel_forward_passed"] = True
        except Exception as exc:
            result["native_kernel_error_type"] = type(exc).__name__
    if sys.argv[1] == "sdpa":
        result["attention_api_available"] = hasattr(torch.nn.functional, "scaled_dot_product_attention")
    elif sys.argv[1] == "fa2":
        result["attention_api_available"] = result["imports"].get("flash_attn", False)
    else:
        result["attention_api_available"] = attention_module is not None
    result["attention_backward_passed"] = False
    if (result["cuda_available"] and len(result["gpus"]) == int(sys.argv[2])
            and result["attention_api_available"] and all(result["imports"].values())):
        try:
            for device in range(torch.cuda.device_count()):
                shape = (1, 12, 128, 128) if sys.argv[1] == "sdpa" else (1, 128, 12, 128)
                q, k, v = [torch.randn(shape, device=f"cuda:{device}", dtype=torch.bfloat16,
                                      requires_grad=True) for _ in range(3)]
                if sys.argv[1] == "sdpa":
                    out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                elif sys.argv[1] == "fa2":
                    out = importlib.import_module("flash_attn").flash_attn_func(q, k, v)
                else:
                    out = attention_module.flash_attn_func(q, k, v)
                if isinstance(out, tuple):
                    out = out[0]
                out.float().square().mean().backward()
                torch.cuda.synchronize(device)
                if not all(item.grad is not None and torch.isfinite(item.grad).all().item() for item in (q, k, v)):
                    raise RuntimeError("Nonfinite attention gradient")
                del q, k, v, out
            result["attention_backward_passed"] = True
        except Exception as exc:
            result["attention_error_type"] = type(exc).__name__
        if sys.argv[1] == "fa3" and no_pad_module is not None:
            try:
                # Exercise FastVideo's actual masked cross-attention wrapper,
                # whose resolver must have selected FA3 varlen. This also
                # exercises the FA2 padding helpers imported by that module.
                for device in range(torch.cuda.device_count()):
                    q = torch.randn((2, 64, 12, 128), device=f"cuda:{device}", dtype=torch.bfloat16,
                                    requires_grad=True)
                    k, v = [torch.randn((2, 80, 12, 128), device=f"cuda:{device}", dtype=torch.bfloat16,
                                        requires_grad=True) for _ in range(2)]
                    qmask = torch.ones((2, 64), device=f"cuda:{device}", dtype=torch.bool)
                    kmask = torch.ones((2, 80), device=f"cuda:{device}", dtype=torch.bool)
                    qmask[1, 48:] = False
                    kmask[1, 64:] = False
                    out = no_pad_module.flash_attn_varlen_qk_no_pad(
                        q, k, v, query_padding_mask=qmask, key_padding_mask=kmask,
                        causal=False, dropout_p=0.0)
                    out.float().square().mean().backward()
                    torch.cuda.synchronize(device)
                    if not all(item.grad is not None and torch.isfinite(item.grad).all().item() for item in (q, k, v)):
                        raise RuntimeError("Nonfinite varlen attention gradient")
                    del q, k, v, qmask, kmask, out
                result["attention_varlen_backward_passed"] = True
            except Exception as exc:
                result["attention_varlen_error_type"] = type(exc).__name__
print("UF_PROBE_JSON=" + json.dumps(result, sort_keys=True))
'''


def _validate_versions(probe: dict[str, object], torch_pin: str,
                       package_pins: dict[str, str] | None = None) -> list[str]:
    errors = []
    installed_torch = str(probe.get("versions", {}).get("torch", "")).split("+")[0]
    if installed_torch != torch_pin:
        errors.append("Installed torch does not match the pinned upstream dependency")
    for package, expected_version in (package_pins or {}).items():
        installed_version = probe.get("versions", {}).get(package)
        if not isinstance(installed_version, str) or not installed_version:
            errors.append(f"Installed {package} version is missing")
        elif installed_version != expected_version:
            errors.append(f"Installed {package} does not match pinned version {expected_version}")
    return errors


def validate_cpu_probe(probe: dict[str, object], paths: Paths, torch_pin: str,
                       package_pins: dict[str, str]) -> list[str]:
    errors = []
    if tuple(probe.get("python_version", [])[:2]) != (3, 12):
        errors.append("Project Python is not 3.12")
    imports = probe.get("imports", {})
    if any(imports.get(name) is not True for name in CPU_IMPORT_MODULES):
        errors.append("Required CPU package imports failed")
    errors.extend(_validate_versions(probe, torch_pin, package_pins))
    origin = probe.get("fastvideo_origin")
    expected_origin = paths.fastvideo / "fastvideo" / "__init__.py"
    if (not isinstance(origin, str) or not Path(origin).is_absolute()
            or Path(origin).resolve() != expected_origin.resolve()):
        errors.append("FastVideo editable import origin does not match the locked checkout")
    return errors


def validate_probe(probe: dict[str, object], expected_gpus: int, torch_pin: str,
                   package_pins: dict[str, str] | None = None) -> list[str]:
    errors = []
    if tuple(probe.get("python_version", [])[:2]) != (3, 12):
        errors.append("Project Python is not 3.12")
    imports = probe.get("imports", {})
    if not imports or not all(imports.values()):
        errors.append("Required package imports failed")
    errors.extend(_validate_versions(probe, torch_pin, package_pins))
    if not probe.get("cuda_available"):
        errors.append("CUDA is unavailable")
    devices = probe.get("gpus", [])
    if len(devices) != expected_gpus:
        errors.append(f"Expected exactly {expected_gpus} visible GPUs")
    if any("H100" not in str(device.get("name", "")) for device in devices):
        errors.append("Visible GPUs do not all match the H100 project target")
    if not probe.get("attention_api_available"):
        errors.append("Selected attention API is unavailable")
    if not probe.get("attention_backward_passed"):
        errors.append("Selected attention forward/backward smoke failed")
    if not probe.get("native_kernel_forward_passed"):
        errors.append("Native kernel direct RMSNorm/LayerNorm forward smoke failed")
    if probe.get("attention_backend") == "fa3":
        if not probe.get("fa3_no_pad_imported") or str(probe.get("fastvideo_varlen_fa_version")) != "3":
            errors.append("FastVideo no-pad module did not import with FA3 varlen selected")
        if not probe.get("attention_varlen_backward_passed"):
            errors.append("FA3 masked varlen forward/backward smoke failed")
    return errors


def preflight(paths: Paths, args: argparse.Namespace) -> dict[str, object]:
    cpu = getattr(args, "cpu", False)
    if cpu and args.static:
        raise EnvironmentError("--cpu and --static are separate preflight modes")
    if not args.execute and not args.static:
        if cpu:
            return {"mode": "dry-run", "action": "preflight", "scope": "cpu-readiness-only",
                    "gpu_checked": False, "checks_planned": ["locked checkout and dependency metadata",
                    "named Conda Python 3.12 and CPU package imports", "pinned installed distribution versions",
                    "FastVideo editable import origin from the project directory"],
                    "note": "Use --cpu --execute for CPU readiness; GPU G1 checks remain a separate preflight."}
        return {"mode": "dry-run", "action": "preflight", "checks_planned": [
            "locked checkout and dependency metadata", "named Conda Python and imports",
            f"exactly {args.expected_gpus} visible H100 GPUs", "CUDA and selected attention API",
            "native kernel direct BF16 RMSNorm/LayerNorm forward against Torch references"],
            "note": "Use --static for read-only checkout checks, or --execute for actual environment/GPU checks."}
    reviewed = verify_checkout(paths)
    if args.attention == "fa3":
        reviewed["fa3_source"] = verify_fa3_checkout(paths)
    package_pins = {"fastvideo-kernel": reviewed["kernel_pin"]}
    if args.attention in ("fa2", "fa3"):
        if not reviewed.get("flash_attn_pin"):
            raise EnvironmentError("Preflight requires the exact upstream FA2 dependency pin")
        package_pins["flash-attn"] = reviewed["flash_attn_pin"]
    if args.attention == "fa3":
        package_pins["flash-attn-3"] = reviewed["fa3_source"]["version"]
    report = {"mode": "static" if args.static else ("cpu-executed" if cpu else "executed"),
              "action": "preflight", "upstream": reviewed,
              "expected_versions": {"torch": reviewed["torch_pin"], **package_pins}}
    if args.static:
        report["gpu_checked"] = False
        report["environment_present"] = paths.python is not None and paths.python.is_file()
        return report
    if paths.python is None or not paths.python.is_file():
        raise EnvironmentError("The named Conda interpreter is absent; no fallback to system/base Python")
    if cpu:
        deferred_imports = ["fastvideo", "fastvideo_kernel", "fastvideo_kernel._C.fastvideo_kernel_ops"]
        if args.attention in ("fa2", "fa3"):
            deferred_imports.append("flash_attn")
        if args.attention == "fa3":
            deferred_imports.extend(["flash_attn_interface", "fastvideo.attention.utils.flash_attn_default",
                                     "fastvideo.attention.utils.flash_attn_no_pad"])
        report.update({"scope": "cpu-readiness-only", "gpu_checked": False,
                       "attention_backend": args.attention, "deferred_imports": deferred_imports,
                       "deferred_checks": ["GPU-linked FastVideo, native kernel and attention imports",
                                           "CUDA availability and H100 device checks",
                                           "Native kernel forward and attention forward/backward GPU smoke"],
                       "note": "Passing CPU readiness does not pass the separate GPU G1 gate."})
        command = [str(paths.python), "-c", CPU_PROBE, json.dumps(report["expected_versions"], sort_keys=True)]
    else:
        command = [str(paths.python), "-c", PROBE, args.attention, str(args.expected_gpus)]
    raw = _read_command(command, cwd=paths.project if cpu else paths.fastvideo,
                        child_env=runtime_environment(paths))
    records = [line[len("UF_PROBE_JSON="):] for line in raw.splitlines() if line.startswith("UF_PROBE_JSON=")]
    if len(records) != 1:
        raise EnvironmentError("The project environment did not return a valid probe record")
    try:
        probe = json.loads(records[0])
    except ValueError as exc:
        raise EnvironmentError("The environment probe record is malformed") from exc
    errors = (validate_cpu_probe(probe, paths, str(reviewed["torch_pin"]), package_pins) if cpu
              else validate_probe(probe, args.expected_gpus, str(reviewed["torch_pin"]), package_pins=package_pins))
    report["probe"] = probe
    report["errors"] = errors
    report["passed"] = not errors
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "preflight"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--execute", action="store_true", help="Explicitly run the selected operation")
    parser.add_argument("--static", action="store_true", help="Read-only checkout checks on a CPU host (preflight only)")
    parser.add_argument("--cpu", action="store_true", help="Check CPU readiness only; --execute runs CPU imports (preflight only)")
    parser.add_argument("--torch-backend", help="Choose a CUDA backend supported by the exact upstream revision")
    parser.add_argument("--kernel-wheel", type=Path, help="Use a verified native fastvideo-kernel wheel as a direct dependency")
    parser.add_argument("--fa2-wheel", type=Path, help="Install a local FA2 wheel matching FastVideo's exact pin")
    parser.add_argument("--fa3-wheel", type=Path, help="Install a local FA3 wheel matching the locked Hopper public version")
    parser.add_argument("--attention", choices=("sdpa", "fa2", "fa3"), default="fa3")
    parser.add_argument("--expected-gpus", type=int, default=4)
    args = parser.parse_args(argv)
    if args.expected_gpus < 1:
        parser.error("--expected-gpus must be positive; use --static for CPU-only checks")
    if args.static and (args.action != "preflight" or args.execute):
        parser.error("--static is a separate read-only preflight mode; do not combine it with --execute")
    if args.cpu and (args.action != "preflight" or args.static):
        parser.error("--cpu is a separate preflight mode; do not combine it with install or --static")
    try:
        paths = configured_paths(args.project_root)
        result = install(paths, args) if args.action == "install" else preflight(paths, args)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 1 if result.get("passed") is False else 0
    except EnvironmentError as exc:
        print(json.dumps({"action": args.action, "passed": False, "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
