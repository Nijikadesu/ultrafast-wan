#!/usr/bin/env python3
"""Plan or explicitly apply only hash-locked local upstream compatibility patches."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
from ultrafast_wan.source_checks import SourceCheckError, apply_locked_patches


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="FastVideo")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    lock = json.loads((ROOT / "configs/upstreams.lock.json").read_text())
    repositories = [repo for repo in lock["repositories"] if repo["name"] == args.repo]
    if lock.get("schema_version") != 1 or len(repositories) != 1:
        parser.error("Select exactly one repository from source lock schema 1")
    repo = repositories[0]
    if not repo["name"] or not all(character.isalnum() or character in "_.-" for character in repo["name"]):
        parser.error("Repository name must be a simple locked checkout name")
    checkout = ROOT / "third_party" / repo["name"]
    if checkout.is_symlink() or checkout.resolve() != checkout:
        parser.error("Source checkout path may not escape third_party")
    print(json.dumps(apply_locked_patches(ROOT, checkout, repo, execute=args.execute), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, SourceCheckError) as exc:
        print("error: " + str(exc), file=sys.stderr)
        sys.exit(2)
