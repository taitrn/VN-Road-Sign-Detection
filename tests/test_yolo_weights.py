from pathlib import Path

import pytest

from vn_tsd.data.dataset_contract import file_hash
from vn_tsd.pipelines.yolo import weights


@pytest.fixture
def weight_validation(monkeypatch):
    def validate(path, *, expected_sha256=None):
        path = Path(path)
        if not path.is_file() or not path.read_bytes().startswith(b"publisher-fixture"):
            raise ValueError("Invalid fixture")
        digest = file_hash(path)
        if expected_sha256 and expected_sha256 != digest:
            raise ValueError("Wrong hash")
        return dict(path=str(path.resolve()), sha256=digest, bytes=path.stat().st_size)
    monkeypatch.setattr(weights, "validate_pretrained", validate)
    return validate


def test_configured_valid_weights_reused_without_download(tmp_path, monkeypatch, weight_validation):
    path = tmp_path / "explicit.pt"
    path.write_bytes(b"publisher-fixture-explicit")
    monkeypatch.setattr(weights, "_download", lambda path: pytest.fail("Valid weights must not download"))
    first = weights.acquire_pretrained(path, input_root=tmp_path / "inputs")
    second = weights.acquire_pretrained(path, input_root=tmp_path / "inputs")
    assert first == second and first["acquisition"] == "configured"


def test_input_models_precede_download_cache(tmp_path, monkeypatch, weight_validation):
    attached = tmp_path / "inputs/models/publisher/1/yolo26m.pt"
    attached.parent.mkdir(parents=True)
    attached.write_bytes(b"publisher-fixture-input")
    cached = tmp_path / "cache.pt"
    cached.write_bytes(b"publisher-fixture-cache")
    monkeypatch.setattr(weights, "_download", lambda path: pytest.fail("Attached weights must not download"))
    result = weights.acquire_pretrained(tmp_path / "working/yolo26m.pt", input_root=tmp_path / "inputs", cached_paths=[cached])
    assert result["path"] == str(attached.resolve()) and result["acquisition"] == "kaggle-input"


def test_distinct_valid_attachments_are_not_silently_selected(tmp_path, weight_validation):
    for directory, value in (("a", b"publisher-fixture-a"), ("b", b"publisher-fixture-b")):
        path = tmp_path / directory / "yolo26m.pt"
        path.parent.mkdir()
        path.write_bytes(value)
    with pytest.raises(ValueError, match="Multiple different"):
        weights.acquire_pretrained(tmp_path / "missing.pt", input_root=tmp_path)


def test_cache_reused_before_network(tmp_path, monkeypatch, weight_validation):
    cached = tmp_path / "cache/yolo26m.pt"
    cached.parent.mkdir()
    cached.write_bytes(b"publisher-fixture-cache")
    result = weights.acquire_pretrained(tmp_path / "destination.pt", input_root=tmp_path / "absent",
                                        cached_paths=[cached], allow_download=False)
    assert result["acquisition"] == "download-cache"


def test_missing_weights_download_atomically_and_invalid_file_preserved(tmp_path, monkeypatch, weight_validation):
    destination = tmp_path / "working/yolo26m.pt"
    destination.parent.mkdir()
    destination.write_bytes(b"truncated-previous-download")
    calls = []
    def download(path):
        calls.append(path)
        assert path != destination and path.name == "yolo26m.pt"
        path.write_bytes(b"publisher-fixture-downloaded")
        return path
    monkeypatch.setattr(weights, "_download", download)
    result = weights.acquire_pretrained(destination, input_root=tmp_path / "inputs")
    downloaded = Path(result["path"])
    assert len(calls) == 1 and downloaded.read_bytes() == b"publisher-fixture-downloaded"
    assert result["sha256"] == file_hash(downloaded) and result["bytes"] == downloaded.stat().st_size
    assert result["publisher_url"].endswith("/v8.4.0/yolo26m.pt")
    assert destination.read_bytes() == b"truncated-previous-download"
    assert downloaded != destination and downloaded.name.startswith("yolo26m.publisher-")
    assert weights.acquire_pretrained(destination)["acquisition"] == "download-cache"
    assert len(calls) == 1


def test_missing_default_destination_is_created_without_model_fallback(tmp_path, monkeypatch, weight_validation):
    destination = tmp_path / "working/yolo26m.pt"
    def download(path):
        path.write_bytes(b"publisher-fixture-new")
        return path
    monkeypatch.setattr(weights, "_download", download)
    result = weights.acquire_pretrained(destination, input_root=tmp_path / "inputs")
    assert result["path"] == str(destination.resolve()) and destination.read_bytes() == b"publisher-fixture-new"


def test_invalid_download_not_promoted_and_missing_internet_actionable(tmp_path, monkeypatch, weight_validation):
    destination = tmp_path / "yolo26m.pt"
    destination.write_bytes(b"preserve-invalid-old-file")
    def partial(path):
        path.write_bytes(b"partial")
        return path
    monkeypatch.setattr(weights, "_download", partial)
    with pytest.raises(RuntimeError, match="Enable Kaggle Internet"):
        weights.acquire_pretrained(destination, input_root=tmp_path / "absent")
    assert destination.read_bytes() == b"preserve-invalid-old-file"
    assert not list(tmp_path.glob(".yolo26m-download-*"))
    monkeypatch.setattr(weights, "_download", lambda path: (_ for _ in ()).throw(ConnectionError("offline")))
    with pytest.raises(RuntimeError, match="no alternate architecture or random weights"):
        weights.acquire_pretrained(destination, input_root=tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="Attach official"):
        weights.acquire_pretrained(destination, input_root=tmp_path / "absent", allow_download=False)


def test_publisher_download_api_is_used_without_model_construction(tmp_path, monkeypatch):
    import sys
    import types
    calls = []
    fake = types.ModuleType("ultralytics.utils.downloads")
    def download(path, **kwargs):
        calls.append((path, kwargs))
        return str(path)
    fake.attempt_download_asset = download
    monkeypatch.setitem(sys.modules, "ultralytics.utils.downloads", fake)
    destination = tmp_path / "yolo26m.pt"
    assert weights._download(destination) == destination
    assert calls == [(destination, dict(repo="ultralytics/assets", release="v8.4.0", retry=2))]


def test_incomplete_checkpoint_and_bad_expected_hash_rejected(tmp_path):
    path = tmp_path / "yolo26m.pt"
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="incomplete"):
        weights.validate_pretrained(path)
    with pytest.raises(ValueError, match="64-character"):
        weights.acquire_pretrained(path, expected_sha256="invalid")
