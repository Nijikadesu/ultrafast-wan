#!/usr/bin/env python3
"""Validate converted Wan assets offline, then seal their own asset manifest."""
import argparse
import ast
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from convert_wan_assets import ROOT, NATIVE, OUTPUT, REFERENCE, EVIDENCE, LOCK, sha256, write_json, t5_key, checked_source


def reload_component(name):
    import torch
    torch.set_num_threads(4)
    if name == "text_encoder":
        from transformers import UMT5EncoderModel, AutoTokenizer
        cls = UMT5EncoderModel
    elif name == "transformer":
        from diffusers import WanTransformer3DModel
        cls = WanTransformer3DModel
    else:
        from diffusers import AutoencoderKLWan
        cls = AutoencoderKLWan
    kwargs = {"local_files_only": True, "low_cpu_mem_usage": True, "output_loading_info": True}
    kwargs["dtype" if name == "text_encoder" else "torch_dtype"] = torch.bfloat16 if name == "text_encoder" else torch.float32
    model, info = cls.from_pretrained(OUTPUT / name, **kwargs)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"{name} reload {key}: {info[key]}")
    if any(p.is_meta for p in model.parameters()):
        raise ValueError("Reload left meta tensors")
    # Transformers 5 returns sets for some loading diagnostics.
    serializable_info = {key: sorted(value) if isinstance(value, set) else value for key, value in info.items()}
    result = {"component": name, "from_pretrained": True, "loading_info": serializable_info, "no_meta_parameters": True}
    if name == "text_encoder":
        tokenizer = AutoTokenizer.from_pretrained(OUTPUT / "tokenizer", local_files_only=True)
        native_tokenizer = AutoTokenizer.from_pretrained(NATIVE / "google/umt5-xxl", local_files_only=True)
        prompts = ["A red panda plays a guitar.", "一只熊猫。", ""]
        encoded = tokenizer(prompts, padding=True, return_tensors="pt")
        native_encoded = native_tokenizer(prompts, padding=True, return_tensors="pt")
        for key in ("input_ids", "attention_mask"):
            if not torch.equal(encoded[key], native_encoded[key]):
                raise ValueError("Native/Diffusers tokenizer mismatch: " + key)
        with torch.no_grad():
            out = model(**encoded).last_hidden_state
        if not torch.isfinite(out).all():
            raise ValueError("Non-finite UMT5 CPU forward")
        result.update({"tokenizer_equivalence_prompts": prompts, "cpu_forward_shape": list(out.shape), "cpu_forward_finite": True})
    write_json(EVIDENCE / f"reload-{name}.json", result)
    print("RELOADED", name, flush=True)


def validate_t5_mapping():
    import torch
    import math
    import logging
    from accelerate import init_empty_weights
    from transformers import UMT5Config
    from transformers.models.umt5.modeling_umt5 import UMT5Block
    torch.set_num_threads(4)
    lock = json.loads(LOCK.read_text())
    source = checked_source(lock, "wan_t5")
    tree = ast.parse(source.read_text())
    # The high-level wrapper has a CUDA-evaluating default argument; only the
    # CPU model definitions are needed for this numerical comparison.
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name != "T5EncoderModel"]
    ns = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "math": math, "logging": logging}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), ns)
    original = torch.load(NATIVE / "models_t5_umt5-xxl-enc-bf16.pth", weights_only=True, mmap=True, map_location="cpu")
    config = UMT5Config.from_pretrained(OUTPUT / "text_encoder", local_files_only=True)
    config.is_decoder = False
    config._attn_implementation = "eager"
    results = []
    # Check all 24 real blocks in FP32 to isolate mapping semantics from BF16 rounding.
    for index in range(24):
        prefix = f"blocks.{index}."
        weights = {k[len(prefix):]: v.float() for k, v in original.items() if k.startswith(prefix)}
        mapped = {t5_key(prefix + k).removeprefix(f"encoder.block.{index}."): v for k, v in weights.items()}
        with init_empty_weights():
            native = ns["T5SelfAttention"](4096, 4096, 10240, 64, 32, shared_pos=False, dropout=0.0)
            converted = UMT5Block(config, layer_idx=index)
        native.load_state_dict(weights, strict=True, assign=True)
        converted.load_state_dict(mapped, strict=True, assign=True)
        native.eval(); converted.eval()
        torch.manual_seed(2026 + index)
        x = torch.randn(2, 8, 4096)
        mask = torch.tensor([[1]*8, [1]*5+[0]*3])
        additive = (1.0 - mask[:, None, None, :].float()) * torch.finfo(torch.float32).min
        with torch.no_grad():
            a = native(x, mask=mask)
            b = converted(x, attention_mask=additive)
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
        results.append({"block": index, "max_abs_error": (a-b).abs().max().item()})
        del native, converted, weights, mapped
        gc.collect()
    write_json(EVIDENCE / "umt5-numerical.json", {"scope": "all 24 real UMT5 blocks; CPU FP32; masked and unmasked batch", "seed": 2026,
        "rtol": 1e-4, "atol": 1e-4, "passed": True, "results": results})
    print("UMT5 numerical mapping passed", flush=True)


def seal():
    conversion = json.loads((EVIDENCE / "conversion.json").read_text())
    validation = {n: json.loads((EVIDENCE / f"reload-{n}.json").read_text()) for n in ("transformer", "vae", "text_encoder")}
    validation["umt5_numerical"] = json.loads((EVIDENCE / "umt5-numerical.json").read_text())
    for name in ("transformer", "vae", "text_encoder"):
        result = validation[name]
        if result.get("from_pretrained") is not True or result.get("no_meta_parameters") is not True:
            raise ValueError("Missing successful component reload evidence")
        if any(result["loading_info"].get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Component reload evidence contains errors")
    if validation["text_encoder"].get("cpu_forward_finite") is not True or validation["umt5_numerical"].get("passed") is not True:
        raise ValueError("Missing successful UMT5 numerical evidence")
    lock = json.loads(LOCK.read_text())
    provenance = {"source_lock_sha256": sha256(LOCK), "converter_sha256": sha256(ROOT / "tools/convert_wan_assets.py"),
        "validator_sha256": sha256(Path(__file__)), "native_revision": lock["native_revision"],
        "diffusers_revision": lock["diffusers"]["revision"], "dtype_policy": "preserve-native",
        "validation": validation, "executor": conversion["executor"],
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "diffusers", "transformers", "safetensors", "accelerate")}}
    manifest = {"schema_version": 1, "repo": lock["native_repo"], "revision": lock["native_revision"],
        "artifact_type": "native-to-diffusers-conversion", "conversion": provenance, "files": []}
    for path in sorted(OUTPUT.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlink in converted output")
        if path.is_file() and path.name != ".ultrafast-wan-assets.json":
            manifest["files"].append({"path": path.relative_to(OUTPUT).as_posix(), "size": path.stat().st_size, "sha256": sha256(path)})
    manifest["file_count"] = len(manifest["files"])
    manifest["total_size_bytes"] = sum(f["size"] for f in manifest["files"])
    manifest_path = ROOT / "configs/wan_converted_assets.json"
    if manifest_path.exists():
        raise ValueError("Refusing to replace an existing pinned conversion manifest")
    write_json(manifest_path, manifest)
    receipt = {"schema_version": 1, "status": "converted_verified", "partial": False, "configs_only": False,
        "scope": "complete-teacher-files", "full_asset_hashes_verified": True,
        "repo": manifest["repo"], "revision": manifest["revision"], "manifest_sha256": sha256(manifest_path),
        "conversion": provenance, "verified_files": [{"path": f["path"], "size": f["size"], "algorithm": "sha256", "digest": f["sha256"]} for f in manifest["files"]]}
    write_json(OUTPUT / ".ultrafast-wan-assets.json", receipt)
    write_json(EVIDENCE / "validation.json", {"passed": True, "manifest_sha256": sha256(manifest_path), "conversion": provenance,
        "file_count": manifest["file_count"], "total_size_bytes": manifest["total_size_bytes"],
        "scope": "offline CPU asset conversion/reload/UMT5 checks; no GPU training or video generation"})
    print("SEALED", manifest["file_count"], manifest["total_size_bytes"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--seal-only", action="store_true", help="Seal after all separate --check executions have succeeded")
    parser.add_argument("--check", choices=["transformer", "vae", "text_encoder", "umt5"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.execute:
        print("[plan] Offline component reload, UMT5 CPU forward/numerics, hash output and seal converted manifest")
        return
    if args.check:
        validate_t5_mapping() if args.check == "umt5" else reload_component(args.check)
        return
    if (OUTPUT / ".ultrafast-wan-assets.json").exists():
        raise ValueError("Already sealed; preserve receipt")
    if args.seal_only:
        seal()
        return
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    for name in ("transformer", "vae", "text_encoder", "umt5"):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--check", name, "--execute"], env=env, check=True)
    seal()


if __name__ == "__main__":
    main()
