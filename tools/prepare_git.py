#!/usr/bin/env python3
"""Plan/create a project-local Git config overlay for older shared-FS Git."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include", dest="include", default=os.environ.get("GIT_CONFIG_GLOBAL"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Regenerate this project-owned overlay after reviewing lock changes")
    args = parser.parse_args(argv)
    target = ROOT / "configs/local-git/git/config"
    if not args.include:
        parser.error("Pass the existing workspace Git config with --include")
    include = Path(args.include).expanduser().resolve()
    if include == target or not include.is_file():
        parser.error("The included existing workspace config must exist and must not be this overlay")
    repos = json.loads((ROOT / "configs/upstreams.lock.json").read_text())["repositories"]
    safe = [ROOT] + [ROOT / "third_party" / r["name"] for r in repos]
    for repo in repos:
        for relative in repo.get("required_submodules", []):
            path = ROOT / "third_party" / repo["name"] / relative
            if ROOT not in path.resolve().parents:
                parser.error("A required submodule escapes the project")
            safe.append(path)
    text = "# Local overlay; existing identity/settings are included unchanged.\n[include]\n\tpath = " + json.dumps(str(include)) + "\n[safe]\n"
    text += "".join("\tdirectory = " + json.dumps(str(path)) + "\n" for path in safe)
    print("[{}] {} includes existing {} and {} exact trust paths".format("write" if args.execute else "plan", target, include, len(safe)))
    if args.execute:
        if target.is_symlink() or ROOT not in target.resolve().parents:
            parser.error("Refusing a symlinked config destination")
        if target.exists() and target.read_text() != text and not args.refresh:
            parser.error("Existing local overlay differs; review it instead of overwriting")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
