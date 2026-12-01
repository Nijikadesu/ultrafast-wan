#!/usr/bin/env python3
"""Inspect or explicitly fetch source checkouts; never install dependencies."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
from ultrafast_wan.source_checks import SourceCheckError, verify_source


def load_lock(root=ROOT):
    data = json.loads((root / "configs/upstreams.lock.json").read_text(encoding="utf-8"))
    names = set()
    for repo in data["repositories"]:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", repo["name"]) or repo["name"] in names:
            raise ValueError("Invalid or duplicate repository name")
        names.add(repo["name"])
        if not re.fullmatch(r"[0-9a-f]{40}", repo["commit"]):
            raise ValueError("Every upstream must have an immutable 40-character commit")
        if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git", repo["url"]):
            raise ValueError("Only canonical public GitHub clone URLs are supported")
    return data["repositories"]


def destination(root, name):
    base = root.resolve() / "third_party"
    if base.resolve() != base:
        raise ValueError("Dependency third_party directory may not traverse symlinks")
    dest = base / name
    if dest.is_symlink() or dest.resolve().parent != base:
        raise ValueError("Dependency destination must be a direct non-symlink child of third_party")
    return dest


def git_output(dest, *args):
    return subprocess.check_output(["git", "-C", str(dest)] + list(args), text=True).strip()


def inspect(repo, root=ROOT):
    dest = destination(root, repo["name"])
    if not dest.exists():
        return "missing"
    if not (dest / ".git").exists():
        return "not-a-checkout"
    try:
        verify_source(root, dest, repo)
    except SourceCheckError as exc:
        return exc.code
    return "verified"


def fetch(repo, execute=False, root=ROOT, submodules=False):
    dest = destination(root, repo["name"])
    state = inspect(repo, root)
    if state in ("verified", "patch-missing"):
        print("[{}] {} {}".format("verified" if state == "verified" else "base-verified-patches-pending",
                                 repo["name"], repo["commit"]))
        if state == "patch-missing":
            print("[next] python3 tools/apply_source_patches.py --repo {} --execute".format(repo["name"]))
        if not submodules:
            return
    elif state != "missing":
        raise ValueError("Refusing to overwrite {}: {}".format(dest, state))
    commands = [] if state in ("verified", "patch-missing") else [
        ["git", "init", str(dest)],
        ["git", "-C", str(dest), "remote", "add", "origin", repo["url"]],
        ["git", "-C", str(dest), "fetch", "--depth", "1", "origin", repo["commit"]],
        ["git", "-C", str(dest), "checkout", "--detach", repo["commit"]],
    ]
    if submodules:
        command = ["git", "-C", str(dest), "submodule", "update", "--init", "--recursive", "--depth", "1"]
        if repo.get("required_submodules"):
            command += ["--"] + repo["required_submodules"]
        commands.append(command)
    for cmd in commands:
        print("[{}] {}".format("execute" if execute else "plan", " ".join(shlex.quote(x) for x in cmd)), flush=True)
        if execute:
            env = os.environ.copy()
            env["GIT_LFS_SKIP_SMUDGE"] = "1"
            subprocess.run(cmd, check=True, env=env)
    if execute:
        final_state = inspect(repo, root)
        if final_state not in ("verified", "patch-missing"):
            raise ValueError("Post-fetch verification failed: " + final_state)
        if final_state == "patch-missing":
            print("[patches-pending] Base checkout fetched; run tools/apply_source_patches.py --repo {} --execute".format(repo["name"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "status", "fetch"])
    parser.add_argument("--repo", action="append", default=[], help="Repeat for selected repository names; default: required repos")
    parser.add_argument("--all", action="store_true", help="Include optional reference sources")
    parser.add_argument("--execute", action="store_true", help="Actually fetch code; default prints commands")
    parser.add_argument("--strict", action="store_true", help="Make status fail if a selected checkout is not verified")
    parser.add_argument("--submodules", action="store_true", help="Initialize submodules at the pinned parent commit (fetch only)")
    args = parser.parse_args(argv)
    repos = load_lock()
    known = {r["name"] for r in repos}
    if set(args.repo) - known:
        parser.error("Unknown repository: " + ", ".join(sorted(set(args.repo) - known)))
    selected = [r for r in repos if (r["name"] in args.repo if args.repo else (args.all or r["required"]))]
    failed = False
    for repo in selected:
        if args.action == "list":
            print("{} {} {}".format(repo["name"], repo["commit"], repo["url"]))
        elif args.action == "status":
            state = inspect(repo)
            print("{}: {}".format(repo["name"], state))
            failed = failed or state != "verified"
        else:
            fetch(repo, args.execute, submodules=args.submodules)
    return 1 if args.strict and failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, subprocess.CalledProcessError, OSError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        sys.exit(2)
