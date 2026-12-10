"""Safe, explicit GitHub source selection for the YOLO Kaggle notebook."""
from __future__ import annotations

import io
import os
import re
import importlib.metadata
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from vn_tsd.pipelines.yolo.progress import message, reported, run_streamed

REPOSITORY_URL = "https://github.com/taitrn/VN-Road-Sign-Detection.git"


@reported("Dependency installation")
def install_dependencies(repo, *, quiet=False):
    """Install declared extras while retaining an existing torch/torchvision pair.

    This bootstrap helper uses only the standard library, before project extras
    are installed. Incompatible existing versions fail resolution instead of
    silently replacing Kaggle's CUDA wheels.
    """
    started = time.monotonic()
    retained = {}
    for name in ("torch", "torchvision"):
        try:
            retained[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    with tempfile.TemporaryDirectory(prefix="yolo-install-") as temporary:
        constraint = Path(temporary) / "constraints.txt"
        constraint.write_text("".join(f"{name}=={version}\n" for name, version in retained.items()), encoding="utf-8")
        command = [sys.executable, "-m", "pip", "install", "-e", ".[detect,dev]"]
        if retained:
            command += ["--constraint", str(constraint)]
        buffer = io.StringIO() if quiet else None
        try:
            kwargs = dict(cwd=repo, check=True, label="pip install")
            if buffer is not None:
                kwargs["stream"] = buffer
            run_streamed(command, **kwargs)
        except subprocess.CalledProcessError:
            if buffer is not None and buffer.getvalue():
                sys.stdout.write(buffer.getvalue())
                sys.stdout.flush()
            raise RuntimeError("Dependency installation failed. Check Internet access and the pinned requirements. "
                               "The existing torch/torchvision pair was constrained; use a compatible Kaggle image "
                               "rather than replacing its CUDA wheels implicitly.") from None
    for name, version in retained.items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError(f"{name} changed during installation; restart with a compatible environment")
    if quiet:
        kept = ", ".join(f"{k}={v}" for k, v in retained.items()) or "none"
        message(f"[Dependencies] Ready in {time.monotonic() - started:.1f}s (retained: {kept})")
    return dict(status="completed", extras=["detect", "dev"], retained=retained)


def _bootstrap_git(command, *, timeout=600, check=True):
    label = "GitHub source " + next((part for part in command if part in ("clone", "fetch", "ls-remote")), command[1])
    return run_streamed(command, timeout=timeout, check=check, label=label, sanitize=False)


def _git(path, *arguments):
    result = subprocess.run(["git", "-C", str(path), *arguments], text=True,
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"Git {' '.join(arguments[:2])} failed; verify the repository, branch, and revision")
    return result.stdout.strip()


@reported("Source revision verification")
def checkout_source(destination, *, url=REPOSITORY_URL, branch="yolo", commit=None, fetch_latest=False):
    """Clone a new checkout or select a cached revision without pulling or resetting.

    Fetch missing requested revisions only after verifying a clean, matching
    checkout. Never pull/reset or substitute another commit for the pin.
    """
    destination = Path(destination).resolve()
    if not branch or branch.startswith("-") or (commit and not re.fullmatch(r"[0-9a-fA-F]{40}", commit)):
        raise ValueError("Use an explicit branch and optional full 40-character commit SHA")
    cloned = False
    if not destination.exists():
        available = run_streamed(["git", "ls-remote", "--exit-code", "--heads", url,
                                  f"refs/heads/{branch}"], check=False, label="Check remote branch", timeout=120)
        if available.returncode:
            raise RuntimeError(f"Remote branch {branch!r} is unavailable; publish it manually before Kaggle training")
        run_streamed(["git", "clone", "--progress", "--branch", branch, "--single-branch", "--", url,
                      str(destination)], check=True, label="Clone repository")
        cloned = True
    if not (destination / ".git").exists():
        raise ValueError("Existing source directory is not a Git checkout")
    if _git(destination, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Source checkout is dirty; preserve changes and choose another directory")
    if _git(destination, "remote", "get-url", "origin").rstrip("/").removesuffix(".git") != url.rstrip("/").removesuffix(".git"):
        raise ValueError("Source origin differs from the requested repository")
    ref = f"refs/remotes/origin/{branch}^{{commit}}"
    def resolve():
        tip = _git(destination, "rev-parse", "--verify", ref)
        return tip, _git(destination, "rev-parse", "--verify", f"{commit or tip}^{{commit}}")
    def fetch():
        arguments = ["git", "-C", str(destination), "fetch", "--progress", "--no-tags"]
        if _git(destination, "rev-parse", "--is-shallow-repository") == "true":
            arguments.append("--unshallow")
        run_streamed([*arguments, "origin", f"refs/heads/{branch}:refs/remotes/origin/{branch}"],
                     label="Fetch requested source revision", timeout=180)
    if fetch_latest and not cloned and not commit:
        fetch()
    try:
        branch_sha, actual = resolve()
    except RuntimeError:
        fetch()
        branch_sha, actual = resolve()  # Missing/unreachable pins still fail; never fall back.
    ancestor = subprocess.run(["git", "-C", str(destination), "merge-base", "--is-ancestor", actual, branch_sha])
    if ancestor.returncode == 1 and commit:
        fetch()
        branch_sha, actual = resolve()
        ancestor = subprocess.run(["git", "-C", str(destination), "merge-base", "--is-ancestor", actual, branch_sha])
    if ancestor.returncode:
        raise ValueError("Selected commit is not in the cached requested branch")
    if _git(destination, "rev-parse", "HEAD") != actual:
        _git(destination, "checkout", "--detach", actual)
    return dict(url=url, branch=branch, commit=actual, dirty=False)
