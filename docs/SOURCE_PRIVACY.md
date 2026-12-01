# Source privacy and dependency reconstruction

`main` contains source, configuration templates, public upstream locks and sanitized documentation. Private workspace paths and machine names belong in ignored local settings, not in shared files. Before using commands in the manuals, set `WORKSPACE_ROOT` to your local workspace and `PROJECT_ROOT` to this checkout. Shell entry points derive the project path from their own location and use the workspace environment or parent directory. `UF_WORKSPACE_ACTIVATION` can override the shared activation script path.

Generated model weights, embeddings, datasets, run logs, checkpoints, videos, local connection settings and backup bundles are ignored. `configs/wan_converted_assets.json` is a generated local manifest, produced by the conversion validation/sealing workflow; it contains execution provenance and is deliberately not tracked. Existing local files and their hashes are preserved. A fresh checkout must complete model preparation/validation before executing model workflows; offline plans do not establish asset readiness.

## Third-party source index

Third-party source is not vendored or committed as a nested repository. `configs/upstreams.lock.json` is the dependency index: canonical public repository URLs, exact commits, required submodules and checksum-pinned compatibility patches. It is used by the existing fetch and source verification tools. This lock-based layout preserves patched checkout verification without converting existing working dependencies into Git submodules.

```bash
python3 tools/upstreams.py list --all
python3 tools/upstreams.py fetch --help
```

Fetch defaults to a plan; actual acquisition requires `--execute`. Use the repository's environment preparation instructions for selecting required dependencies and submodules, and apply locked patches through `tools/apply_source_patches.py --execute`. Do not commit generated contents of `third_party/`.

## Clean history boundary

The sanitized `main` begins with a new root commit; earlier private commits are not included in its ancestry. The old local history is recoverable from an ignored bundle under `runs/privacy-cleanup/`. Reflogs and unreachable objects can also retain old commits locally. They are not part of a normal push of `main`; this cleanup is not a secure erasure of the local disk. Do not upload the recovery bundle or the entire workspace.

The configured public author identity is retained. This operation does not publish the repository or push any refs.
