import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import yolo_source
from vn_tsd.pipelines.yolo.tracking import tracking_preflight, tracking_settings


def test_tracking_runtime_env_shared_precedence(cache_cfg, monkeypatch):
    monkeypatch.setenv("WANDB_BASE_URL", "https://api.wandb.ai")
    monkeypatch.setenv("WANDB_ENTITY", "explicit-env")
    cache_cfg["runtime_cfg"]["wandb_entity"] = "explicit-runtime"
    resolved = tracking_settings(cache_cfg)
    assert resolved == dict(base_url="https://api.wandb.ai", entity="explicit-runtime", project="BTL")
    cache_cfg["runtime_cfg"]["wandb_base_url"] = "https://explicit.invalid/"
    assert tracking_settings(cache_cfg)["base_url"] == "https://explicit.invalid"


def test_tracking_preflight_never_prints_credentials(cache_cfg, monkeypatch):
    import sys
    sentinel = "fixture-sensitive-value"
    def fail(**kwargs):
        raise ValueError(sentinel)
    monkeypatch.setenv("WANDB_API_KEY", sentinel)
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=fail))
    with pytest.raises(RuntimeError, match="authentication/connectivity") as caught:
        tracking_preflight(cache_cfg)
    assert sentinel not in str(caught.value)
    monkeypatch.delenv("WANDB_API_KEY")
    with pytest.raises(ValueError, match="Kaggle Secrets"):
        tracking_preflight(cache_cfg)


@pytest.mark.parametrize("url", ["invalid", "https://user:key@example.invalid", "https://example.invalid?key=value"])
def test_tracking_rejects_credential_urls(cache_cfg, url):
    cache_cfg["runtime_cfg"]["wandb_base_url"] = url
    with pytest.raises(ValueError, match="endpoint"):
        tracking_settings(cache_cfg)


def test_source_clean_cached_revision_and_dirty_preservation(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    sha = "a" * 40
    calls = []
    def git(path, *args):
        calls.append(args)
        if args[0] == "status":
            return ""
        if args[0] == "remote":
            return yolo_source.REPOSITORY_URL
        return sha
    monkeypatch.setattr(yolo_source, "_git", git)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert yolo_source.checkout_source(tmp_path, commit=sha)["commit"] == sha
    assert not any(args[0] in ("pull", "reset", "fetch", "checkout") for args in calls)
    monkeypatch.setattr(yolo_source, "_git", lambda *a: " M user.py")
    with pytest.raises(ValueError, match="dirty"):
        yolo_source.checkout_source(tmp_path)


def test_unpublished_branch_does_not_clone(tmp_path, monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=2)
    monkeypatch.setattr(yolo_source, "run_streamed", run)
    with pytest.raises(RuntimeError, match="publish it manually"):
        yolo_source.checkout_source(tmp_path / "new")
    assert len(calls) == 1 and "ls-remote" in calls[0]
    assert not (tmp_path / "new").exists()


def test_foreign_checkout_and_nonbranch_revision_rejected(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    sha = "a" * 40
    def git(path, *args):
        if args[0] == "status":
            return ""
        if args[0] == "remote":
            return "https://example.invalid/foreign.git"
        return sha
    monkeypatch.setattr(yolo_source, "_git", git)
    with pytest.raises(ValueError, match="origin differs"):
        yolo_source.checkout_source(tmp_path)
    monkeypatch.setattr(yolo_source, "_git", lambda p, *a: yolo_source.REPOSITORY_URL if a[0] == "remote" else "" if a[0] == "status" else sha)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    with pytest.raises(ValueError, match="not in the cached"):
        yolo_source.checkout_source(tmp_path, commit=sha)


def test_notebook_clean_compiles_and_uses_cli_helpers():
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/04_train_yolo26m.ipynb").read_text(encoding="utf-8"))
    sources = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            source = "".join(cell["source"])
            compile(source, f"cell-{index}", "exec")
            sources.append(source)
    source = "\n".join(sources)
    for expected in (yolo_source.REPOSITORY_URL, 'BRANCH = "yolo"', "checkout_source", "install_dependencies",
                     "KaggleWorkflow", "workflow.pretrained()", "workflow.tracking()", "workflow.execute()"):
        assert expected in source
    assert "git push" not in source and "torch.nn" not in source
