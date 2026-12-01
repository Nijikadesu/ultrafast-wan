#!/usr/bin/env python3
"""Read-only CPU audit of the pinned Wan text-only training reader.

Only world/rank lookup and metadata-cache discovery are adapted for this CPU
process. The trainer factory, dataset class, sampler, parquet row reader,
tensor decoder, padding/collator, and StatefulDataLoader execute real upstream
code. Package initializers that load the video/GPU stack are bypassed explicitly.
No process group, model, GPU operation, or data-root cache write is permitted.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import traceback
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

EXPECTED_ROWS, TEXT_LENGTH, HIDDEN_DIM = 8, 512, 4096
SOURCE_FILES = ["fastvideo/train/models/wan/wan.py", "fastvideo/train/utils/dataloader.py",
                "fastvideo/dataset/parquet_dataset_map_style.py", "fastvideo/dataset/utils.py",
                "fastvideo/dataset/dataloader/schema.py", "fastvideo/dataset/dataloader/record_schema.py",
                "fastvideo/models/wan/pipeline_config.py", "fastvideo/pipelines/preprocess/preprocess_pipeline_text.py"]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def safe_text(value):
    return re.sub(r"https?://[^\s\"'<>]+", "<redacted_url>", str(value))


def save_report(path, report):
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def snapshot(root):
    return {str(path.relative_to(root)): [path.stat().st_size, path.stat().st_mtime_ns]
            for path in root.rglob("*") if path.is_file()}


def namespace(name, directory):
    module = ModuleType(name)
    module.__path__ = [str(directory)]
    module.__package__ = name
    module.__file__ = str(directory / "__init__.py")
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    module.__spec__.submodule_search_locations = module.__path__
    sys.modules[name] = module
    return module


def bootstrap_cpu_reader(upstream):
    """Load actual data code without running unrelated GPU package initializers."""
    if "fastvideo" in sys.modules:
        raise RuntimeError("Use a fresh project Python process for the isolated CPU reader audit")
    packages = ("fastvideo", "fastvideo.dataset", "fastvideo.dataset.dataloader", "fastvideo.train", "fastvideo.train.utils")
    for name in packages:
        namespace(name, upstream.joinpath(*name.split(".")))
    # This symbol is imported but never used in the pinned parquet map module.
    platforms = ModuleType("fastvideo.platforms")
    platforms.current_platform = SimpleNamespace(device_type="cpu", device_name="CPU")
    sys.modules["fastvideo.platforms"] = platforms
    distributed = namespace("fastvideo.distributed", upstream / "fastvideo/distributed")
    group = SimpleNamespace(world_size=1, rank=0, rank_in_group=0,
                            barrier=lambda: None, broadcast_object=lambda value, src=0: value)
    for name, function in {"get_world_size": lambda: 1, "get_sp_world_size": lambda: 1,
                           "get_world_rank": lambda: 0, "get_world_group": lambda: group,
                           "model_parallel_is_initialized": lambda: False}.items():
        setattr(distributed, name, function)
    # Logging may query the rank; prevent that query from importing CUDA group
    # coordination. The same CPU-only accessors serve both import spellings.
    sys.modules["fastvideo.distributed.parallel_state"] = distributed
    map_module = importlib.import_module("fastvideo.dataset.parquet_dataset_map_style")
    sys.modules["fastvideo.dataset"].build_parquet_map_style_dataloader = map_module.build_parquet_map_style_dataloader
    schema_module = importlib.import_module("fastvideo.dataset.dataloader.schema")
    utils_module = importlib.import_module("fastvideo.dataset.utils")
    config_module = importlib.import_module("fastvideo.train.utils.training_config")
    trainer_module = importlib.import_module("fastvideo.train.utils.dataloader")
    return map_module, schema_module, utils_module, config_module, trainer_module, list(packages)


def iter_parquet_rows(paths, columns):
    """Stream one decoded row at a time, retaining bounded CPU memory."""
    import pyarrow.parquet as pq
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1, columns=columns):
            yield from batch.to_pylist()


def audit(project, data_root, prompts_path, report, expected_rows=EXPECTED_ROWS):
    sys.path.insert(0, str(project / "src"))
    from ultrafast_wan.environment import configured_paths, runtime_environment
    from ultrafast_wan.source_checks import verify_source
    paths = configured_paths(project)
    if (sys.version_info[:2] != (3, 12) or paths.prefix is None
            or Path(sys.prefix).resolve() != paths.prefix.resolve()):
        raise RuntimeError("Run with the prepared project UF_PYTHON 3.12 interpreter")
    os.environ.update(runtime_environment(paths))
    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "FASTVIDEO_ATTENTION_BACKEND": "TORCH_SDPA",
                       "FASTVIDEO_FA4": "0", "FASTVIDEO_LOGGING_LEVEL": "ERROR", "PYTHONDONTWRITEBYTECODE": "1"})
    sys.dont_write_bytecode = True
    lock = json.loads((project / "configs/upstreams.lock.json").read_text())
    repo = next(item for item in lock["repositories"] if item["name"] == "FastVideo")
    upstream = project / "third_party/FastVideo"
    report["source_provenance"] = verify_source(project, upstream, repo)
    spec = importlib.util.find_spec("fastvideo")
    if spec is None or Path(spec.origin).resolve() != upstream / "fastvideo/__init__.py":
        raise RuntimeError("Installed FastVideo editable origin does not match the locked checkout")
    report["source_file_sha256"] = {name: sha256_file(upstream / name) for name in SOURCE_FILES}
    if not data_root.is_dir():
        raise RuntimeError("The completed preprocessor data root is absent")
    before = snapshot(data_root)
    parquet_files = sorted(data_root.rglob("*.parquet"))
    if not parquet_files or any(path.is_symlink() or data_root not in path.resolve().parents for path in parquet_files):
        raise RuntimeError("No safe completed parquet files were found inside --data-root")
    prompts = [line.strip() for line in prompts_path.read_text().splitlines() if line.strip()]
    if len(prompts) != expected_rows or len(set(prompts)) != expected_rows:
        raise RuntimeError("Prompt count/uniqueness differs from --expected-rows")
    expected_captions = {"text_text_prompt_" + str(index): caption for index, caption in enumerate(prompts)}
    import torch
    import pyarrow.parquet as pq
    torch.set_num_threads(2)
    torch.set_default_device("cpu")

    def forbid_cuda(*args, **kwargs):
        raise RuntimeError("CUDA initialization is forbidden in this CPU data-reader audit")

    with patch.object(torch.cuda, "_lazy_init", side_effect=forbid_cuda):
        map_module, schema_module, utils_module, config_module, trainer_module, bypassed = bootstrap_cpu_reader(upstream)
        schema = schema_module.pyarrow_schema_text_only
        lengths = []
        for path in parquet_files:
            parquet = pq.ParquetFile(path)
            if not set(schema.names).issubset(parquet.schema_arrow.names):
                raise RuntimeError("A parquet shard lacks the actual text-only schema columns")
            lengths.append(parquet.metadata.num_rows)
        if sum(lengths) != expected_rows:
            raise RuntimeError("Parquet total row count differs from --expected-rows")
        file_names = tuple(str(path) for path in parquet_files)
        seen_ids, seen_captions, payload_hashes, decoded_indices = set(), set(), set(), {}
        report["rows"] = []
        dtype_counts = Counter()
        for index, row in enumerate(iter_parquet_rows(parquet_files, schema.names)):
            identifier, caption = row.get("id"), row.get("caption")
            if (not isinstance(identifier, str) or identifier in seen_ids or not isinstance(caption, str)
                    or not caption.strip() or caption in seen_captions or expected_captions.get(identifier) != caption):
                raise RuntimeError("Caption/id uniqueness or exact input-prompt alignment failed")
            shape, payload = row.get("text_embedding_shape"), row.get("text_embedding_bytes")
            if (not isinstance(shape, (list, tuple)) or len(shape) != 2
                    or any(type(value) is not int for value in shape)
                    or not 0 < shape[0] <= TEXT_LENGTH or shape[1] != HIDDEN_DIM):
                raise RuntimeError("Stored embeddings must have shape [1..512,4096]")
            dtype = utils_module._normalize_tensor_dtype(row.get("text_embedding_dtype"))
            if dtype not in ("float32", "float16", "bfloat16"):
                raise RuntimeError("Unexpected serialized floating-point dtype")
            expected_bytes = math.prod(shape) * (4 if dtype == "float32" else 2)
            if not isinstance(payload, bytes) or len(payload) != expected_bytes:
                raise RuntimeError("Embedding payload byte count disagrees with its shape/dtype")
            tensor = utils_module._decode_tensor_bytes(payload, shape, dtype)
            if tensor.device.type != "cpu" or not torch.isfinite(tensor).all().item() or not torch.count_nonzero(tensor).item():
                raise RuntimeError("A decoded CPU embedding is nonfinite or entirely zero")
            payload_sha = hashlib.sha256(payload).hexdigest()
            if payload_sha in payload_hashes:
                raise RuntimeError("Distinct prompts produced identical serialized embeddings")
            nonzero_rows = torch.any(tensor != 0, dim=1)
            active_indices = torch.nonzero(nonzero_rows, as_tuple=False).flatten()
            zero_suffix = shape[0] - int(active_indices[-1].item()) - 1
            report["rows"].append({"id": identifier, "caption_sha256": hashlib.sha256(caption.encode()).hexdigest(),
                                   "stored_shape": list(shape), "dtype": dtype, "payload_bytes": len(payload),
                                   "payload_sha256": payload_sha, "finite": True, "nonzero": True,
                                   "all_zero_suffix_rows": zero_suffix, "max_abs": float(tensor.float().abs().max().item())})
            seen_ids.add(identifier)
            seen_captions.add(caption)
            payload_hashes.add(payload_sha)
            dtype_counts[dtype] += 1
            decoded_indices[identifier] = index
        if len(dtype_counts) != 1:
            raise RuntimeError("Smoke embeddings have inconsistent serialized dtypes")
        train_config = json.loads((project / "configs/train/day1_smoke.json").read_text())
        data_kwargs = dict(train_config["training"]["data"])
        data_kwargs["data_path"] = str(data_root)
        packing = data_kwargs.get("cross_sample_sequence_packing")
        if isinstance(packing, dict):
            data_kwargs["cross_sample_sequence_packing"] = config_module.CrossSampleSequencePackingConfig(**packing)
        data_config = config_module.DataConfig(**data_kwargs)
        if (data_config.preprocessed_data_type != "text_only" or data_config.train_batch_size != 1
                or data_config.dataloader_num_workers != 0 or data_config.training_cfg_rate != 0.0
                or data_config.native_shape_bucketing or data_config.fixed_sequence_capacities
                or data_config.cross_sample_sequence_packing.enabled):
            raise RuntimeError("Audit requires the current unpacked, CFG-dropout-free text-only microbatch-one smoke config")

        def readonly_metadata(path, **kwargs):
            if Path(path).resolve() != data_root:
                raise RuntimeError("Trainer factory requested an unexpected dataset root")
            return file_names, tuple(lengths)

        # This sole dataset-function substitution avoids writing map_style_cache
        # and requiring a distributed barrier. No tensor/row/collate code changes.
        with patch.object(map_module, "get_parquet_files_and_length", side_effect=readonly_metadata):
            loader = trainer_module.build_parquet_t2v_train_dataloader(
                data_config, text_len=TEXT_LENGTH, parquet_schema=schema)
            loader.pin_memory = False  # CPU audit only: no accelerator allocation.
            batch = next(iter(loader))
        if not isinstance(batch, dict) or not isinstance(batch.get("info_list"), list) or len(batch["info_list"]) != 1:
            raise RuntimeError("Actual trainer loader did not return a microbatch-one metadata dictionary")
        identifier = batch["info_list"][0]["id"]
        original_row = map_module.read_row_from_parquet_file(
            file_names, decoded_indices[identifier], lengths, columns=schema.names)
        original = utils_module._decode_tensor_bytes(
            original_row["text_embedding_bytes"], original_row["text_embedding_shape"],
            utils_module._normalize_tensor_dtype(original_row["text_embedding_dtype"]))
        embedding, mask = batch["text_embedding"], batch["text_attention_mask"]
        if tuple(embedding.shape) != (1, TEXT_LENGTH, HIDDEN_DIM) or tuple(mask.shape) != (1, TEXT_LENGTH):
            raise RuntimeError("Actual trainer batch embedding/mask shape is incorrect")
        if (embedding.device.type != "cpu" or mask.device.type != "cpu" or embedding.dtype != original.dtype
                or not torch.isfinite(embedding).all().item() or not torch.isfinite(mask).all().item()):
            raise RuntimeError("Actual trainer batch device/dtype/finiteness failed")
        stored_length = original.shape[0]
        expected_mask = (torch.arange(TEXT_LENGTH) < stored_length).to(mask.dtype)
        if not torch.equal(mask[0], expected_mask):
            raise RuntimeError("Actual collator mask differs from the stored-length padding contract")
        if (not torch.equal(embedding[0, :stored_length], original)
                or torch.count_nonzero(embedding[0, stored_length:]).item()):
            raise RuntimeError("Actual collator changed embedding values or produced nonzero added padding")
        if batch["info_list"][0]["caption"] != expected_captions[identifier]:
            raise RuntimeError("Actual trainer collator misaligned metadata and embeddings")
        report["trainer_reader"] = {"factory": trainer_module.build_parquet_t2v_train_dataloader.__module__ + ".build_parquet_t2v_train_dataloader",
                                    "dataset": type(loader.dataset).__module__ + "." + type(loader.dataset).__name__,
                                    "loader": type(loader).__module__ + "." + type(loader).__name__,
                                    "collator": loader.collate_fn.__module__ + "." + loader.collate_fn.__name__,
                                    "batch_shape": list(embedding.shape), "batch_dtype": str(embedding.dtype),
                                    "mask_shape": list(mask.shape), "mask_dtype": str(mask.dtype),
                                    "mask_sum": float(mask.sum().item()), "batch_id": identifier,
                                    "values_bitwise_equal_to_decoded_row": True, "real_batches_read": 1,
                                    "cpu_world_rank_adapter": {"world_size": 1, "sp_world_size": 1, "rank": 0},
                                    "metadata_cache_discovery_adapter": "readonly scanned file paths/row counts; no pickle cache read/write",
                                    "package_initializers_bypassed": bypassed,
                                    "platform_adapter": "CPU-only unused current_platform import", "pin_memory": False}
    if snapshot(data_root) != before:
        raise RuntimeError("Dataset files changed during the audit; wait for preprocessing to finish and investigate writes")
    report.update({"status": "passed", "row_count": expected_rows, "dtype_counts": dict(dtype_counts),
                   "parquet_files": [{"path": str(path), "rows": length, "sha256": sha256_file(path)}
                                     for path, length in zip(parquet_files, lengths)],
                   "data_root_unchanged": True,
                   "mask_contract": "Generated from stored tensor length, not recovered tokenizer attention mask; stored L=512 yields all ones despite zero suffix.",
                   "limitations": ["No model/online UMT5 numerical equivalence test", "No GPU or distributed sampler/cache synchronization validation",
                                   "Does not establish whether the upstream zero-padding/mask convention matches online conditioning semantics"]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", "--output-json", "--outputJSON", dest="output", required=True, type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_ROWS)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.expected_rows < 1:
        parser.error("--expected-rows must be positive")
    report = {"status": "planned", "gpu_checked": False, "is_training": False, "model_loaded": False,
              "expected_rows": args.expected_rows, "max_text_length": TEXT_LENGTH, "hidden_dimension": HIDDEN_DIM,
              "script_sha256": sha256_file(Path(__file__)), "scope": "CPU actual trainer reader/collator audit"}
    if not args.execute:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    project = Path(os.environ["PROJECT_ROOT"]).resolve()
    data_root, output = args.data_root.expanduser().resolve(), args.output.expanduser().resolve()
    if project not in data_root.parents or (project / "runs") not in output.parents or output.suffix != ".json":
        raise RuntimeError("Data root must be inside the project and output JSON inside project/runs")
    if output.exists():
        raise RuntimeError("Preserve existing results and select a new output JSON path")
    output.parent.mkdir(parents=True, exist_ok=True)
    report.update({"status": "running", "started_utc": timestamp(), "data_root": str(data_root),
                   "python_version": list(sys.version_info[:3])})
    save_report(output, report)
    try:
        audit(project, data_root, args.prompts or project / "data/prompts/smoke_train.txt", report, args.expected_rows)
    except Exception as exc:
        report.update({"status": "failed", "error_type": type(exc).__name__, "error_summary": safe_text(exc)[:1200]})
        trace = output.with_name(output.stem + ".traceback.txt")
        trace.write_text(safe_text(traceback.format_exc()))
        report["traceback_file"] = str(trace)
    report["finished_utc"] = timestamp()
    save_report(output, report)
    print("[status] " + report["status"] + "; CPU reader only; no training or GPU validation")
    print("[result] " + str(output))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print("error: " + safe_text(exc)[:1200], file=sys.stderr)
        raise SystemExit(2)
