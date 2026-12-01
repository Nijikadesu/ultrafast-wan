"""Standard-library checks for pinned upstreams and exact declared patch bytes."""
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import subprocess


class SourceCheckError(RuntimeError):
    def __init__(self, message, code="source-invalid"):
        super().__init__(message)
        self.code = code


def repository_url(value):
    value = value.rstrip("/")
    return value[:-4] if value.endswith(".git") else value


def _environment(child_env):
    result = dict(os.environ if child_env is None else child_env)
    result["GIT_OPTIONAL_LOCKS"] = "0"
    return result


def _git(checkout, arguments, child_env):
    try:
        return subprocess.run(["git", "-C", str(checkout)] + list(arguments), env=_environment(child_env),
                              check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        # Remote URLs/configuration can carry credentials: never echo stderr.
        raise SourceCheckError("Pinned source Git command failed", "git-failed") from exc


def declared_patches(project, repo):
    """Return checked public metadata; read no source checkout and write nothing."""
    return [record for record, _, _ in _patch_files(project, repo)]


def _patch_files(project, repo):
    project = Path(project).resolve()
    specifications = repo.get("patches", [])
    if not isinstance(specifications, list):
        raise SourceCheckError("Declared source patches must be a list", "patch-invalid")
    result, seen = [], set()
    for specification in specifications:
        if not isinstance(specification, dict) or not isinstance(specification.get("path"), str):
            raise SourceCheckError("Declared source patch needs a project-relative path", "patch-invalid")
        name = specification["path"]
        relative = PurePosixPath(name)
        if (not relative.parts or relative.parts[0] != "patches" or relative.is_absolute()
                or str(relative) != name or ".." in relative.parts or "\\" in name
                or any(ord(character) < 32 for character in name) or name in seen):
            raise SourceCheckError("Declared patch path must be a safe unique child of patches/", "patch-path-invalid")
        digest = specification.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise SourceCheckError("Declared source patch needs an exact SHA256", "patch-invalid")
        path = project
        for part in relative.parts:
            path = path / part
            if path.is_symlink():
                raise SourceCheckError("Declared patch paths may not traverse symlinks", "patch-path-invalid")
        if project not in path.resolve().parents or not path.is_file():
            raise SourceCheckError("Declared source patch file is missing or unsafe", "patch-path-invalid")
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise SourceCheckError("Declared source patch cannot be read", "patch-invalid") from exc
        if hashlib.sha256(content).hexdigest() != digest:
            raise SourceCheckError("Declared source patch SHA256 does not match the lock", "patch-sha-mismatch")
        if not content.startswith(b"diff --git ") or not content.endswith(b"\n"):
            raise SourceCheckError("Declared patch must be a canonical full-index Git diff", "patch-invalid")
        record = {"path": name, "sha256": digest}
        if "purpose" in specification:
            if not isinstance(specification["purpose"], str):
                raise SourceCheckError("Declared source patch purpose must be text", "patch-invalid")
            record["purpose"] = specification["purpose"]
        result.append((record, path, content))
        seen.add(name)
    return result


def verify_source(project, checkout, repo, *, require_patches=True, read_command=None, child_env=None):
    """Allow only the locked HEAD/origin plus its exact canonical declared diff.

    With multiple patch files their ordered concatenation must be the canonical
    full-index diff against HEAD. Combining overlapping patches into one audited
    patch avoids ambiguity. Ignored runtime/build files retain Git's old policy;
    untracked files visible to status are always rejected.
    """
    project = Path(project).resolve()
    name = repo.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
        raise SourceCheckError("Source lock needs a safe repository name", "lock-invalid")
    lexical = Path(checkout).absolute()
    expected_checkout = project / "third_party" / name
    checkout = lexical.resolve()
    if checkout != expected_checkout or lexical.is_symlink():
        raise SourceCheckError("Pinned source checkout may not escape its project third_party slot", "source-path-invalid")
    if not checkout.is_dir():
        raise SourceCheckError("Pinned source checkout is missing", "missing")
    commit, origin = repo.get("commit"), repo.get("url")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit) or not isinstance(origin, str):
        raise SourceCheckError("Source lock needs its immutable commit and origin", "lock-invalid")
    patches = _patch_files(project, repo)

    def read(arguments):
        if read_command is not None:
            return read_command(["git", "-C", str(checkout)] + arguments, child_env=_environment(child_env)).strip()
        return _git(checkout, arguments, child_env).decode("utf-8").strip()

    if Path(read(["rev-parse", "--show-toplevel"])).resolve() != checkout:
        raise SourceCheckError("Source is not an independent Git checkout", "not-a-checkout")
    head = read(["rev-parse", "HEAD"])
    if head != commit:
        raise SourceCheckError("Source HEAD does not match configs/upstreams.lock.json", "revision-mismatch")
    remote = read(["remote", "get-url", "origin"])
    if repository_url(remote) != repository_url(origin):
        raise SourceCheckError("Source origin does not match its locked official URL", "origin-mismatch")
    status = read(["status", "--porcelain"])
    public_patches = [record for record, _, _ in patches]
    report = {"commit": head, "origin": remote, "declared_patches": public_patches, "applied_patches": []}
    if not patches:
        if status:
            raise SourceCheckError("Source checkout has changes; review them before source operations", "dirty")
        return report
    if any("?" in line[:2] for line in status.splitlines()):
        raise SourceCheckError("Source checkout has untracked files outside the declared patches", "dirty")
    # Keep this raw: stripping a newline, decoding, or normalizing whitespace
    # would weaken the exact approved-patch byte comparison.
    actual = _git(checkout, ["diff", "--binary", "--full-index", "--no-ext-diff", "HEAD"], child_env)
    expected = b"".join(content for _, _, content in patches)
    if actual == expected:
        report["applied_patches"] = public_patches
        return report
    if not actual and not status:
        if not require_patches:
            return report
        raise SourceCheckError("Required declared source patches are not applied; use apply_source_patches.py --execute", "patch-missing")
    raise SourceCheckError("Source diff is not exactly the declared patch bytes; preserve and review extra changes", "dirty")


def apply_locked_patches(project, checkout, repo, execute=False):
    patches = _patch_files(project, repo)
    plan = {"mode": "execute" if execute else "dry-run", "repository": repo.get("name"),
            "commit": repo.get("commit"), "declared_patches": [record for record, _, _ in patches],
            "applied_patches": [], "checkout": str(checkout),
            "note": "Apply only declared patches; never fetch, reset, stage, commit, or install."}
    if not execute:
        return plan
    state = verify_source(project, checkout, repo, require_patches=False)
    if state["applied_patches"] == state["declared_patches"]:
        return {**plan, **state, "status": "already-applied" if patches else "verified-clean"}
    arguments = [str(path) for _, path, _ in patches]
    _git(checkout, ["apply", "--check"] + arguments, None)
    _git(checkout, ["apply"] + arguments, None)
    state = verify_source(project, checkout, repo)
    return {**plan, **state, "status": "applied"}
