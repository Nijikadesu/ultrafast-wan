#!/usr/bin/env python3
"""Offline, dtype-preserving conversion of the pinned native Wan 1.3B assets.

Default is a non-mutating plan. Run with the managed runtime Python. The official
Diffusers script is hash-checked and its mapping functions are reused unchanged;
its network downloads and CLI are never executed.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "artifacts/models/Wan2.1-T2V-1.3B"
REFERENCE = ROOT / "artifacts/conversion-source/wan-reference-configs"
OUTPUT = ROOT / "artifacts/models/Wan2.1-T2V-1.3B-Diffusers"
EVIDENCE = ROOT / "runs/wan-conversion"
LOCK = ROOT / "configs/wan_conversion.lock.json"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def t5_key(key):
    if key == "token_embedding.weight":
        return "shared.weight"
    if key == "norm.weight":
        return "encoder.final_layer_norm.weight"
    match = re.fullmatch(r"blocks\.(\d+)\.(.+)", key)
    if not match or not 0 <= int(match[1]) < 24:
        raise ValueError("Unexpected native UMT5 key: " + key)
    suffixes = {
        "norm1.weight": "layer.0.layer_norm.weight",
        "norm2.weight": "layer.1.layer_norm.weight",
        "ffn.gate.0.weight": "layer.1.DenseReluDense.wi_0.weight",
        "ffn.fc1.weight": "layer.1.DenseReluDense.wi_1.weight",
        "ffn.fc2.weight": "layer.1.DenseReluDense.wo.weight",
        "pos_embedding.embedding.weight": "layer.0.SelfAttention.relative_attention_bias.weight",
    }
    for projection in "qkvo":
        suffixes[f"attn.{projection}.weight"] = f"layer.0.SelfAttention.{projection}.weight"
    if match[2] not in suffixes:
        raise ValueError("Unexpected native UMT5 key: " + key)
    return f"encoder.block.{match[1]}." + suffixes[match[2]]


def checked_source(lock, name):
    spec = lock[name]
    path = ROOT / spec["local_path"]
    if path.is_symlink() or sha256(path) != spec["sha256"]:
        raise ValueError("Conversion source checksum mismatch: " + name)
    return path


def official_namespace(lock):
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLWan, WanTransformer3DModel
    from safetensors.torch import load_file
    from typing import Any, Dict, Tuple

    path = checked_source(lock, "diffusers")
    names = {"TRANSFORMER_KEYS_RENAME_DICT", "TRANSFORMER_SPECIAL_KEYS_REMAP",
             "get_transformer_config", "update_state_dict_", "load_sharded_safetensors",
             "convert_transformer", "convert_vae"}
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
             or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
    class LocalTorch:
        @staticmethod
        def load(path, **kwargs):
            return torch.load(path, map_location="cpu", mmap=True, **kwargs)
    ns = {"torch": LocalTorch, "init_empty_weights": init_empty_weights,
          "AutoencoderKLWan": AutoencoderKLWan, "WanTransformer3DModel": WanTransformer3DModel,
          "Dict": Dict, "Any": Any, "Tuple": Tuple, "pathlib": __import__("pathlib"),
          "load_file": load_file, "snapshot_download": lambda *a, **k: str(NATIVE),
          "hf_hub_download": lambda *a, **k: str(NATIVE / "Wan2.1_VAE.pth")}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def save_shards(state, directory, prefix):
    """Small shards; preserve every tensor's bytes and verify after reopening."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    groups, current, size = [], {}, 0
    for key, tensor in state.items():
        nbytes = tensor.numel() * tensor.element_size()
        if current and size + nbytes > 512 * 1024 * 1024:
            groups.append(current)
            current, size = {}, 0
        current[key] = tensor
        size += nbytes
    if current:
        groups.append(current)
    weight_map = {}
    for index, group in enumerate(groups, 1):
        name = f"{prefix}-{index:05d}-of-{len(groups):05d}.safetensors"
        path = directory / name
        save_file(group, str(path), metadata={"format": "pt"})
        with safe_open(path, framework="pt", device="cpu") as saved:
            for key, tensor in group.items():
                other = saved.get_tensor(key)
                if tensor.dtype != other.dtype or not torch.equal(tensor, other):
                    raise ValueError("Saved tensor differs: " + key)
                weight_map[key] = name
        print("Verified shard", directory.name, name, flush=True)
    write_json(directory / f"{prefix}.safetensors.index.json", {
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in state.values())},
        "weight_map": weight_map})


def component(name, lock):
    import torch
    from accelerate import init_empty_weights
    from transformers import UMT5Config, UMT5EncoderModel
    torch.set_num_threads(4)
    directory = OUTPUT / name
    directory.mkdir()
    if name == "text_encoder":
        original = torch.load(NATIVE / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", mmap=True, weights_only=True)
        state = {t5_key(k): v for k, v in original.items()}
        if len(state) != len(original):
            raise ValueError("Duplicate UMT5 mapping")
        config = UMT5Config.from_pretrained(REFERENCE / name, local_files_only=True)
        with init_empty_weights():
            model = UMT5EncoderModel(config)
        strict_state = {**state, "encoder.embed_tokens.weight": state["shared.weight"]}
        model.load_state_dict(strict_state, strict=True, assign=True)
        # The duplicate embedding is tied on reload; serialize it only once.
        config.torch_dtype = torch.bfloat16
        config.save_pretrained(directory)
        prefix = "model"
    else:
        ns = official_namespace(lock)
        model = ns["convert_transformer"]("Wan-T2V-1.3B") if name == "transformer" else ns["convert_vae"]()
        state = model.state_dict()
        # Preserve the already-pinned pipeline configuration, including rope limits.
        shutil.copy2(REFERENCE / name / "config.json", directory / "config.json")
        prefix = "diffusion_pytorch_model"
    save_shards(state, directory, prefix)
    write_json(EVIDENCE / f"{name}.json", {"component": name, "strict_state_load": True,
        "tensor_count": len(state), "dtypes": sorted({str(t.dtype) for t in state.values()}),
        "saved_tensor_equality": True, "dtype_policy": "preserve-native"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--component", choices=["transformer", "vae", "text_encoder"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.execute:
        print("[plan] Verify pinned native files/configs and official conversion sources")
        print("[plan] Offline CPU conversion, strict state loading, dtype-preserving shards and tensor equality")
        print("[plan] Output:", OUTPUT)
        print("[plan] No downloads, model imports, GPU execution or writes without --execute")
        return
    lock = json.loads(LOCK.read_text())
    for key in ("diffusers", "wan_t5"):
        checked_source(lock, key)
    for path in (NATIVE, REFERENCE, OUTPUT, EVIDENCE):
        if ROOT not in path.resolve().parents or any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError("Asset paths must stay inside the project without symlinks")
    if args.component:
        component(args.component, lock)
        return
    if OUTPUT.exists():
        raise ValueError("Refusing existing conversion output; preserve/review it before rerunning")
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    for item in lock["native_files"]:
        path = NATIVE / item["path"]
        if path.is_symlink() or path.stat().st_size != item["size"] or sha256(path) != item["sha256"]:
            raise ValueError("Native checksum mismatch: " + item["path"])
        print("Verified source", item["path"], flush=True)
    reference_manifest = json.loads((ROOT / "configs/wan_teacher_assets.json").read_text())
    for item in reference_manifest["files"]:
        if item["path"].endswith(".safetensors") or item["path"].endswith(".index.json"):
            continue
        path = REFERENCE / item["path"]
        data = path.read_bytes()
        expected = item.get("lfs_sha256", item["blob_id"])
        digest = hashlib.sha256(data).hexdigest() if "lfs_sha256" in item else hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if len(data) != item["size"] or digest != expected or path.is_symlink():
            raise ValueError("Reference configuration mismatch: " + item["path"])
    OUTPUT.mkdir()
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
           "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4"}
    for name in ("transformer", "vae", "text_encoder"):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--component", name, "--execute"], env=env, check=True)
    for name in ("tokenizer", "scheduler"):
        shutil.copytree(REFERENCE / name, OUTPUT / name)
    shutil.copy2(REFERENCE / "model_index.json", OUTPUT / "model_index.json")
    shutil.copy2(NATIVE / "LICENSE.txt", OUTPUT / "LICENSE.txt")
    write_json(EVIDENCE / "conversion.json", {"status": "converted_pending_validation", "executor": socket.gethostname(),
        "utc": datetime.now(timezone.utc).isoformat(), "source_lock_sha256": sha256(LOCK),
        "tool_sha256": sha256(Path(__file__)), "output": str(OUTPUT),
        "components": [json.loads((EVIDENCE / f"{n}.json").read_text()) for n in ("transformer", "vae", "text_encoder")]})
    print("Conversion complete; separate reload validation and manifest sealing remain.", flush=True)


if __name__ == "__main__":
    main()
