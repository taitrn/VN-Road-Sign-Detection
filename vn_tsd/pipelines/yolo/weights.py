"""Publisher YOLO26m acquisition with validation and atomic download promotion."""
from __future__ import annotations

import os
import pickle
import re
import tempfile
import uuid
from pathlib import Path

from vn_tsd.data.dataset_contract import file_hash
from vn_tsd.pipelines.yolo.progress import Progress, reported

PUBLISHER_REPOSITORY = "ultralytics/assets"
PUBLISHER_RELEASE = "v8.4.0"
PUBLISHER_FILENAME = "yolo26m.pt"
OFFICIAL_YOLO26M_SHA256 = "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7"


@reported("Verify pretrained checkpoint")
def validate_pretrained(path, *, expected_sha256=None):
    """Validate the existing publisher builder contract, without downloading."""
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size < 100_000:
        raise ValueError("Checkpoint is missing, empty, or incomplete")
    digest = file_hash(path)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ValueError("Pretrained checkpoint SHA-256 differs from the configured identity")
    import torch
    from vn_tsd.pipelines.yolo.model import build_yolo26m
    model = build_yolo26m(dict(model=dict(pretrained=True, weights=str(path)),
                              runtime_cfg=dict(yolo_pretrained=str(path))))
    if any(not torch.isfinite(v).all() for v in model.model.state_dict().values() if v.is_floating_point()):
        raise ValueError("Pretrained checkpoint contains nonfinite weights")
    return dict(path=str(path), sha256=digest, bytes=path.stat().st_size,
                architecture="YOLO26m", classes=80, initialization="publisher-pretrained",
                verification="architecture, COCO head, finite weights; local publisher origin requires a trusted attachment or expected SHA-256")


def _download(path):
    # Pinned SDK v8.4.202 supports this release asset API. No model is constructed
    # for download; construction below is deliberate checkpoint validation.
    from ultralytics.utils.downloads import attempt_download_asset
    return Path(attempt_download_asset(path, repo=PUBLISHER_REPOSITORY,
                                       release=PUBLISHER_RELEASE, retry=2))


@reported("Pretrained weight acquisition")
def acquire_pretrained(destination, *, input_root="/kaggle/input", cached_paths=(),
                       expected_sha256=None, allow_download=True):
    """Prefer configured weights, attached Models/Inputs, cached weights, then publisher."""
    destination = Path(destination).expanduser().resolve()
    if expected_sha256 and not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("PRETRAINED_SHA256 must contain a full 64-character SHA-256")
    rejected = []

    def inspect(path, origin):
        try:
            result = validate_pretrained(path, expected_sha256=expected_sha256)
            return dict(result, acquisition=origin, rejected_candidates=list(rejected))
        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError, KeyError, AttributeError, TypeError) as error:
            rejected.append(dict(path=str(path), reason=f"{type(error).__name__}: {error}"[:300]))
            return None

    if destination.exists():
        result = inspect(destination, "configured")
        if result:
            return result
    root = Path(input_root)
    attached = []
    for path in sorted(root.rglob(PUBLISHER_FILENAME)) if root.is_dir() else []:
        result = inspect(path, "kaggle-input")
        if result:
            attached.append(result)
    if len({record["sha256"] for record in attached}) > 1:
        raise ValueError("Multiple different valid YOLO26m attachments found; set PRETRAINED to the intended checkpoint")
    if attached:
        return attached[0]
    preserved_downloads = sorted(destination.parent.glob(f"{destination.stem}.publisher-*{destination.suffix}"))
    for path in [*cached_paths, *preserved_downloads]:
        path = Path(path).expanduser().resolve()
        if path != destination and path.is_file():
            result = inspect(path, "download-cache")
            if result:
                return result
    if not allow_download:
        raise FileNotFoundError("No valid publisher YOLO26m weights found. Attach official YOLO26m via Add Input/Models, "
                                "set PRETRAINED, or enable Internet and automatic download")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix=".yolo26m-download-", dir=destination.parent) as temporary:
            with Progress("Download publisher weights"):
                downloaded = _download(Path(temporary) / PUBLISHER_FILENAME).resolve()
            if not downloaded.is_relative_to(Path(temporary).resolve()):
                raise ValueError("Publisher download did not return the requested temporary file")
            record = validate_pretrained(downloaded, expected_sha256=expected_sha256)
            target = destination
            if destination.exists():
                # An invalid configured path might belong to a historical run.
                # Keep both its bytes and location intact; resolve a new weight file.
                target = destination.with_name(f"{destination.stem}.publisher-{uuid.uuid4().hex}{destination.suffix}")
            os.replace(downloaded, target)
    except Exception as error:
        raise RuntimeError(f"Official YOLO26m acquisition or validation failed ({type(error).__name__}). Check the expected SHA-256. Enable Kaggle Internet "
                           "or attach official yolo26m.pt through Inputs/Models and use a writable destination under /kaggle/working; "
                           "no alternate architecture or random weights were used") from None
    return dict(record, path=str(target), acquisition="publisher-download",
                publisher_url=f"https://github.com/{PUBLISHER_REPOSITORY}/releases/download/{PUBLISHER_RELEASE}/{PUBLISHER_FILENAME}",
                rejected_candidates=rejected)
