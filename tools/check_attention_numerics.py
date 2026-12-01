#!/usr/bin/env python3
"""One-off BF16 attention numerical acceptance; no model load or benchmark.

Run only with the activated workspace and its project Python. --execute opts
into GPU work; --output must be a new JSON path under PROJECT_ROOT/runs.
Tolerances are fixed here before execution and have no CLI override.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import traceback

SEED = 2026
SHAPE = {"batch": 2, "query_length": 64, "key_length": 80, "heads": 4, "head_dim": 128}
TOLERANCES = {"output": {"rtol": 2e-2, "atol": 1e-2}, "gradient": {"rtol": 3e-2, "atol": 1e-2}}
CASES = ("fa2_fixed", "fa3_fixed", "fastvideo_fa3_masked_varlen")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def inside(path, root):
    return path == root or root in path.parents


def safe_text(value, limit=None):
    # No environment dump; redact unexpected network URLs in dependency errors.
    value = re.sub(r"https?://[^\s\"'<>]+", "<redacted_url>", str(value))
    value = re.sub(r"(?i)(authorization|hf_token|access_token|api_key)\s*[=:]\s*[^\s,;]+", r"\1=<redacted>", value)
    return value if limit is None else value[:limit]


def save_json(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=str(path.parent), prefix=".attention-reference-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def output_paths(value):
    project_value = os.environ.get("PROJECT_ROOT")
    workspace_value = os.environ.get("WORKSPACE_ROOT")
    if not project_value or not workspace_value:
        raise RuntimeError("Activate the workspace and project runtime before execution")
    project, workspace = Path(project_value).resolve(), Path(workspace_value).resolve()
    if not inside(project, workspace):
        raise RuntimeError("PROJECT_ROOT must be inside WORKSPACE_ROOT")
    output = Path(value).expanduser().resolve()
    runs = project / "runs"
    if runs not in output.parents or output.suffix != ".json":
        raise RuntimeError("--output must be a JSON file inside PROJECT_ROOT/runs")
    trace = output.with_name(output.stem + ".traceback.txt")
    if output.exists() or output.is_symlink() or trace.exists() or trace.is_symlink():
        raise RuntimeError("Preserve existing results and choose a new --output path")
    return output, trace, workspace


def configure_runtime(workspace):
    if sys.version_info[:2] != (3, 12) or not inside(Path(sys.prefix).resolve(), workspace):
        raise RuntimeError("Use the managed project Python 3.12 interpreter")
    expected_prefix = os.environ.get("UF_ENV_PREFIX")
    if expected_prefix and Path(expected_prefix).resolve() != Path(sys.prefix).resolve():
        raise RuntimeError("The running interpreter is not UF_ENV_PREFIX")
    expected_python = os.environ.get("UF_PYTHON")
    if expected_python and Path(expected_python).resolve() != Path(sys.executable).resolve():
        raise RuntimeError("The running interpreter is not UF_PYTHON")
    os.environ.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "FASTVIDEO_FA4": "0", "FASTVIDEO_ATTENTION_BACKEND": "FLASH_ATTN",
                       "PYTHONDONTWRITEBYTECODE": "1"})
    sys.dont_write_bytecode = True
    cache = workspace / ".workspace-env" / "cache"
    defaults = {"XDG_CACHE_HOME": cache, "TORCHINDUCTOR_CACHE_DIR": cache / "torchinductor",
                "TORCH_EXTENSIONS_DIR": cache / "torch_extensions", "CUDA_CACHE_PATH": cache / "cuda",
                "TRITON_CACHE_DIR": cache / "triton", "FLASH_ATTENTION_HOME": cache / "flash-attention",
                "FLASHINFER_WORKSPACE_BASE": workspace / ".workspace-env", "CUTE_DSL_CACHE_DIR": cache / "cute-dsl",
                "TVM_FFI_CACHE_DIR": cache / "tvm-ffi", "MPLCONFIGDIR": cache / "matplotlib",
                "TMPDIR": workspace / ".workspace-env" / "tmp"}
    for name, value in defaults.items():
        if not os.environ.get(name):
            os.environ[name] = str(value)
        path = Path(os.environ[name]).expanduser()
        if not path.is_absolute() or not inside(path.resolve(), workspace):
            raise RuntimeError("A runtime cache or temporary path is outside the workspace: " + name)
    # Preserve inherited HF cache/endpoint/login/proxy settings. Check any
    # explicit cache paths; offline mode prevents model/network acquisition.
    for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_ASSETS_CACHE", "HF_XET_CACHE"):
        if os.environ.get(name):
            path = Path(os.environ[name]).expanduser()
            if not path.is_absolute() or not inside(path.resolve(), workspace):
                raise RuntimeError("An inherited HF cache path is outside the workspace: " + name)
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)


def reference_fp32(torch, q, k, v, query_mask=None, key_mask=None):
    qf, kf, vf = (tensor.float().transpose(1, 2) for tensor in (q, k, v))
    logits = torch.matmul(qf, kf.transpose(-2, -1)) * (SHAPE["head_dim"] ** -0.5)
    if key_mask is not None:
        logits = logits.masked_fill(~key_mask[:, None, None, :], float("-inf"))
    probabilities = torch.softmax(logits, dim=-1)
    out = torch.matmul(probabilities, vf).transpose(1, 2).contiguous()
    if query_mask is not None:
        out = out.masked_fill(~query_mask[:, :, None, None], 0.0)
    return out


def max_abs(torch, actual, reference):
    return float((actual.float() - reference.float()).abs().max().item())


def run_case(torch, name, actual_function, inputs, base_dout, qmask, kmask, case):
    masked = name == "fastvideo_fa3_masked_varlen"
    q_actual, k_actual, v_actual = [tensor.detach().clone().requires_grad_(True) for tensor in inputs]
    q_reference, k_reference, v_reference = [tensor.detach().clone().requires_grad_(True) for tensor in inputs]
    dout = base_dout.clone()
    if masked:
        dout.masked_fill_(~qmask[:, :, None, None], 0)
    case.update({"status": "running", "query_mask_lengths": [64, 48] if masked else [64, 64],
                 "key_mask_lengths": [80, 64] if masked else [80, 80],
                 "invalid_query_dout_zero": masked, "output_comparison": "valid_queries_only" if masked else "all_queries",
                 "max_abs_errors": {}})
    if masked:
        actual = actual_function(q_actual, k_actual, v_actual, query_padding_mask=qmask,
                                 key_padding_mask=kmask, causal=False, dropout_p=0.0)
    elif name == "fa2_fixed":
        actual = actual_function(q_actual, k_actual, v_actual, dropout_p=0.0, causal=False,
                                 softmax_scale=1.0 / math.sqrt(SHAPE["head_dim"]))
    else:
        # The pinned FA3 fixed-length API has no dropout_p argument.
        actual = actual_function(q_actual, k_actual, v_actual, causal=False,
                                 softmax_scale=1.0 / math.sqrt(SHAPE["head_dim"]))
    if isinstance(actual, tuple):
        actual = actual[0]
    output_shape = (SHAPE["batch"], SHAPE["query_length"], SHAPE["heads"], SHAPE["head_dim"])
    if tuple(actual.shape) != output_shape or actual.dtype != torch.bfloat16:
        raise AssertionError("Actual output shape or dtype differs from the declared BF16 shape")
    if not torch.isfinite(actual).all().item():
        raise AssertionError("Actual attention output contains nonfinite values")
    reference = reference_fp32(torch, q_reference, k_reference, v_reference,
                               qmask if masked else None, kmask if masked else None)
    if not torch.isfinite(reference).all().item():
        raise AssertionError("Float32 reference output contains nonfinite values")
    # Both autograd calls receive the identical BF16 grad_output. Reference
    # arithmetic remains FP32; this final cast matches the actual BF16 output
    # boundary and propagates the same incoming values back through FP32 math.
    actual_grads = torch.autograd.grad(actual, (q_actual, k_actual, v_actual), grad_outputs=dout)
    reference_grads = torch.autograd.grad(reference.to(torch.bfloat16),
                                        (q_reference, k_reference, v_reference), grad_outputs=dout)
    torch.cuda.synchronize()
    if masked:
        valid = qmask[:, :, None, None].expand_as(actual)
        actual_values, reference_values = actual[valid], reference[valid]
    else:
        actual_values, reference_values = actual, reference
    errors = case["max_abs_errors"]
    errors["output"] = max_abs(torch, actual_values, reference_values)
    for label, actual_grad, reference_grad, original in zip(("q_gradient", "k_gradient", "v_gradient"),
                                                          actual_grads, reference_grads, inputs):
        if tuple(actual_grad.shape) != tuple(original.shape) or actual_grad.dtype != torch.bfloat16:
            raise AssertionError(label + " has an incorrect shape or dtype")
        if not torch.isfinite(actual_grad).all().item() or not torch.isfinite(reference_grad).all().item():
            raise AssertionError(label + " contains nonfinite values")
        errors[label] = max_abs(torch, actual_grad, reference_grad)
    torch.testing.assert_close(actual_values.float(), reference_values.float(), **TOLERANCES["output"])
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual_grad.float(), reference_grad.float(), **TOLERANCES["gradient"])
    case.update({"status": "passed", "output_shape": list(actual.shape), "output_finite": True,
                 "qkv_gradients_finite": True})


def execute(report, trace_path):
    report["packages"] = {}
    for name in ("torch", "flash-attn", "flash-attn-3", "fastvideo", "fastvideo-kernel"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    report["tf32"] = {"matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
                      "cudnn_allowed": bool(torch.backends.cudnn.allow_tf32),
                      "float32_matmul_precision": torch.get_float32_matmul_precision()}
    if report["tf32"]["matmul_allowed"] or report["tf32"]["cudnn_allowed"]:
        raise RuntimeError("TF32 must be disabled for the explicit FP32 reference")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the activated project runtime")
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    property_ = torch.cuda.get_device_properties(device)
    report["hardware"] = {"device_index": 0, "name": property_.name, "total_memory_bytes": property_.total_memory,
                          "capability": list(torch.cuda.get_device_capability(device)),
                          "torch_cuda_build": torch.version.cuda, "visible_gpu_count": torch.cuda.device_count()}
    fa2 = importlib.import_module("flash_attn")
    fa3 = importlib.import_module("flash_attn_interface")
    loader = importlib.import_module("fastvideo.attention.utils.flash_attn_default")
    no_pad = importlib.import_module("fastvideo.attention.utils.flash_attn_no_pad")
    report["resolvers"] = {"fixed": str(getattr(loader, "fa_version", None)),
                           "varlen": str(getattr(no_pad, "_FA_VARLEN_VERSION", None))}
    if report["resolvers"] != {"fixed": "3", "varlen": "3"}:
        raise RuntimeError("Both FastVideo fixed and masked-varlen resolvers must select FA3")
    try:
        no_pad.flash_attn_varlen_qk_no_pad(None, None, None, None, None, dropout_p=0.1)
    except ValueError as exc:
        if "dropout_p=0.0" not in str(exc):
            raise
        report["fa3_nonzero_dropout_rejected"] = True
    else:
        raise RuntimeError("FA3 nonzero dropout must be rejected explicitly")
    report["module_origins"] = {"flash_attn": fa2.__file__, "flash_attn_interface": fa3.__file__,
                                "fastvideo_default": loader.__file__, "fastvideo_no_pad": no_pad.__file__}
    generator = torch.Generator(device=device).manual_seed(SEED)
    q_shape = (SHAPE["batch"], SHAPE["query_length"], SHAPE["heads"], SHAPE["head_dim"])
    kv_shape = (SHAPE["batch"], SHAPE["key_length"], SHAPE["heads"], SHAPE["head_dim"])
    inputs = [torch.randn(shape, generator=generator, device=device, dtype=torch.bfloat16)
              for shape in (q_shape, kv_shape, kv_shape)]
    dout = torch.randn(q_shape, generator=generator, device=device, dtype=torch.bfloat16)
    qmask = torch.ones((2, 64), device=device, dtype=torch.bool)
    kmask = torch.ones((2, 80), device=device, dtype=torch.bool)
    qmask[1, 48:] = False
    kmask[1, 64:] = False
    functions = (fa2.flash_attn_func, fa3.flash_attn_func, no_pad.flash_attn_varlen_qk_no_pad)
    failed = False
    for name, function in zip(CASES, functions):
        case = {"name": name}
        report["cases"].append(case)
        print("[case] " + name, flush=True)
        try:
            run_case(torch, name, function, inputs, dout, qmask, kmask, case)
        except Exception as exc:
            failed = True
            case.update({"status": "failed", "error_type": type(exc).__name__, "error_summary": safe_text(exc, 1200)})
            with trace_path.open("a") as stream:
                stream.write("\n=== " + name + " ===\n" + safe_text(traceback.format_exc()))
            # A failed numerical assertion leaves CUDA usable. Stop on other
            # failures so an invalid/poisoned CUDA context is not reused.
            if not isinstance(exc, AssertionError):
                raise
        print("[case-status] " + name + ": " + case["status"], flush=True)
    report["status"] = "failed" if failed else "passed"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    report = {"schema_version": 1, "status": "planned", "seed": SEED, "shape": SHAPE,
              "tolerances": TOLERANCES, "dtype": "bfloat16", "reference_arithmetic": "float32_explicit_QK_softmax_V",
              "reference_output_compared_before_bf16_rounding": True,
              "reference_backward_output_boundary": "bfloat16", "grad_output_dtype": "bfloat16",
              "same_bf16_inputs_and_grad_output_for_actual_and_reference": True,
              "same_base_inputs_for_all_cases": True, "causal": False, "dropout": 0.0,
              "softmax_scale": SHAPE["head_dim"] ** -0.5, "cases_planned": list(CASES), "cases": [],
              "is_benchmark": False, "model_loaded": False, "weights_required": False,
              "threshold_policy": "fixed before execution; no result-dependent tolerance changes",
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if not args.execute:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    output, trace_path, workspace = output_paths(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report.update({"status": "running", "started_utc": timestamp(), "output": str(output),
                   "traceback_file": str(trace_path), "python_version": list(sys.version_info[:3]),
                   "python_executable": sys.executable})
    save_json(output, report)
    try:
        configure_runtime(workspace)
        execute(report, trace_path)
    except Exception as exc:
        report.update({"status": "failed", "error_type": type(exc).__name__, "error_summary": safe_text(exc, 1200)})
        with trace_path.open("a") as stream:
            stream.write("\n=== script failure ===\n" + safe_text(traceback.format_exc()))
    report["finished_utc"] = timestamp()
    save_json(output, report)
    print("[status] " + report["status"] + "; not a benchmark; no model loaded", flush=True)
    print("[result] " + str(output), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print("error: " + safe_text(exc, 1200), file=sys.stderr)
        raise SystemExit(2)
