"""Safe, explicit GitHub source selection for the YOLO Kaggle notebook."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPOSITORY_URL = "https://github.com/taitrn/VN-Road-Sign-Detection.git"


def _git(path, *arguments):
    result = subprocess.run(["git", "-C", str(path), *arguments], text=True,
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"Git {' '.join(arguments[:2])} failed; verify the repository, branch, and revision")
    return result.stdout.strip()


def checkout_source(destination, *, url=REPOSITORY_URL, branch="yolo", commit=None):
    """Clone a new checkout or select a cached revision without pulling or resetting.

    Existing dirty trees, foreign remotes, and uncached revisions are rejected.
    A new clone must contain the requested SHA on the selected branch.
    """
    destination = Path(destination).resolve()
    if not branch or branch.startswith("-") or (commit and not re.fullmatch(r"[0-9a-fA-F]{40}", commit)):
        raise ValueError("Use an explicit branch and optional full 40-character commit SHA")
    if not destination.exists():
        available = subprocess.run(["git", "ls-remote", "--exit-code", "--heads", url,
                                    f"refs/heads/{branch}"], capture_output=True, text=True)
        if available.returncode:
            raise RuntimeError(f"Remote branch {branch!r} is unavailable; publish it manually before Kaggle training")
        subprocess.run(["git", "clone", "--branch", branch, "--single-branch", "--", url,
                        str(destination)], check=True)
    if not (destination / ".git").exists():
        raise ValueError("Existing source directory is not a Git checkout")
    if _git(destination, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Source checkout is dirty; preserve changes and choose another directory")
    if _git(destination, "remote", "get-url", "origin").rstrip("/").removesuffix(".git") != url.rstrip("/").removesuffix(".git"):
        raise ValueError("Source origin differs from the requested repository")
    branch_sha = _git(destination, "rev-parse", "--verify", f"refs/remotes/origin/{branch}^{{commit}}")
    selected = commit or branch_sha
    actual = _git(destination, "rev-parse", "--verify", f"{selected}^{{commit}}")
    ancestor = subprocess.run(["git", "-C", str(destination), "merge-base", "--is-ancestor", actual, branch_sha])
    if ancestor.returncode:
        raise ValueError("Selected commit is not in the cached requested branch")
    if _git(destination, "rev-parse", "HEAD") != actual:
        _git(destination, "checkout", "--detach", actual)
    return dict(url=url, branch=branch, commit=actual, dirty=False)
