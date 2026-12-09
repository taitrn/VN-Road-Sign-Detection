"""Read-only validation and identities for the shared processed detection cache."""
from __future__ import annotations

import csv
import copy
import hashlib
import io
import json
import math
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from vn_tsd.utils.io import load_yaml, save_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_class_names(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["class_id"]) for row in rows] != list(range(52)):
        raise ValueError("Class table must contain ordered IDs 0..51")
    names = [row["name_vi"] for row in rows]
    if any(not name.strip() for name in names):
        raise ValueError("Class names must be nonempty")
    return names


def parse_labels(path: str | Path, size: int = 640) -> list[dict[str, Any]]:
    """Return zero-based labels and pixel-edge xyxy boxes; empty labels are valid."""
    path = Path(path)
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            if len(fields) != 5 or not fields[0].isdigit():
                raise ValueError("expected integer class and four coordinates")
            label = int(fields[0])
            cx, cy, width, height = map(float, fields[1:])
            if not 0 <= label < 52 or not all(math.isfinite(v) for v in (cx, cy, width, height)):
                raise ValueError("invalid class or nonfinite coordinates")
            xyxy = [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2]
            if width <= 0 or height <= 0 or min(xyxy) < -1e-5 or max(xyxy) > 1 + 1e-5:
                raise ValueError("nonpositive or out-of-bounds box")
            xyxy = [min(1.0, max(0.0, v)) * size for v in xyxy]
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        boxes.append(dict(class_id=label, xyxy=xyxy,
                          area=(xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])))
    return boxes


@dataclass
class ProcessedCache:
    root: Path
    names: list[str]
    records: dict[str, list[dict[str, Any]]]
    identity: dict[str, Any]

    def ground_truth(self, split: str) -> dict[str, Any]:
        images, annotations = [], []
        for record in self.records[split]:
            images.append(dict(id=record["image_id"], file_name=record["path"].name,
                               width=640, height=640))
            for box in record["boxes"]:
                x1, y1, x2, y2 = box["xyxy"]
                annotations.append(dict(id=len(annotations) + 1, image_id=record["image_id"],
                                        category_id=box["class_id"], bbox=[x1, y1, x2-x1, y2-y1],
                                        area=box["area"], iscrowd=0))
        return dict(info={}, images=images, annotations=annotations,
                    categories=[dict(id=i, name=name) for i, name in enumerate(self.names)])


_VERIFIED_CACHE_MEMO: dict[tuple[str, tuple[str, ...], str], ProcessedCache] = {}


def _dataset_fingerprint(root: Path, class_table: str | Path, splits: tuple[str, ...]) -> tuple[str, int] | None:
    """Fast metadata + directory stat fingerprint; returns None if structure requires full check."""
    try:
        table_path = Path(class_table)
        if not table_path.is_absolute():
            table_path = REPO_ROOT / table_path
        if not (root / "data.yaml").is_file() or not (root / "meta.json").is_file() or not table_path.is_file():
            return None
        parts: list[Any] = [
            file_hash(root / "data.yaml"),
            file_hash(root / "meta.json"),
            file_hash(table_path),
        ]
        total_images = 0
        for split in splits:
            img_dir = root / "images" / split
            lbl_dir = root / "labels" / split
            if not img_dir.is_dir() or not lbl_dir.is_dir():
                return None
            imgs = []
            with os.scandir(img_dir) as it:
                for entry in it:
                    if entry.is_symlink() or entry.is_dir():
                        return None
                    ext = os.path.splitext(entry.name)[1].lower()
                    if ext in EXTENSIONS:
                        st = entry.stat()
                        imgs.append((entry.name, st.st_size, st.st_mtime_ns))
            lbls = []
            with os.scandir(lbl_dir) as it:
                for entry in it:
                    if entry.is_symlink() or entry.is_dir():
                        return None
                    if entry.name.lower().endswith(".txt"):
                        st = entry.stat()
                        lbls.append((entry.name, st.st_size, st.st_mtime_ns))
            imgs.sort()
            lbls.sort()
            total_images += len(imgs)
            parts.append((split, imgs, lbls))
        return content_hash(parts), total_images
    except OSError:
        return None


def _slice_cache(full: ProcessedCache, splits: tuple[str, ...]) -> ProcessedCache:
    ident = copy.deepcopy(full.identity)
    ident["splits"] = {s: ident["splits"][s] for s in splits}
    return ProcessedCache(
        root=full.root,
        names=list(full.names),
        records={s: copy.deepcopy(full.records[s]) for s in splits},
        identity=ident,
    )


def save_verified_cache(cache: ProcessedCache, destination: str | Path, class_table: str | Path = "configs/classes.csv") -> Path:
    """Persist a pre-verified full-dataset cache for child processes in the same Kaggle session."""
    dest = Path(destination).resolve()
    fp = _dataset_fingerprint(cache.root, class_table, tuple(cache.records.keys()))
    if fp is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as stream:
            pickle.dump(dict(root=str(cache.root), splits=tuple(cache.records.keys()), fingerprint=fp[0], cache=cache), stream)
    return dest


def load_cache(cfg: dict[str, Any], splits: tuple[str, ...] = SPLITS) -> ProcessedCache:
    """Validate every requested image/label without writing to the source cache."""
    raw_root = cfg.get("data", {}).get("root")
    if not isinstance(raw_root, (str, Path)) or not str(raw_root).strip():
        raise ValueError("data.root must point to the processed cache")
    root = Path(raw_root).expanduser().resolve()
    if not splits or any(split not in SPLITS for split in splits):
        raise ValueError("Expected train, val, or test splits")
    class_table = cfg.get("data", {}).get("class_table", "configs/classes.csv")
    fp_req = _dataset_fingerprint(root, class_table, splits)
    if fp_req is not None and fp_req[1] > 64:
        memo_key = (str(root), tuple(splits), fp_req[0])
        if memo_key in _VERIFIED_CACHE_MEMO:
            return _slice_cache(_VERIFIED_CACHE_MEMO[memo_key], splits)
        fp_all = _dataset_fingerprint(root, class_table, SPLITS) if tuple(splits) != SPLITS else fp_req
        if fp_all is not None:
            all_key = (str(root), SPLITS, fp_all[0])
            if all_key in _VERIFIED_CACHE_MEMO:
                return _slice_cache(_VERIFIED_CACHE_MEMO[all_key], splits)
        env_cache = os.environ.get("YOLO_VERIFIED_DATASET_CACHE", "").strip()
        if env_cache and Path(env_cache).is_file():
            try:
                with Path(env_cache).open("rb") as stream:
                    saved = pickle.load(stream)
                if saved.get("root") == str(root):
                    saved_splits = tuple(saved.get("splits", ()))
                    if saved_splits == tuple(splits) and saved.get("fingerprint") == fp_req[0]:
                        _VERIFIED_CACHE_MEMO[memo_key] = saved["cache"]
                        return _slice_cache(saved["cache"], splits)
                    if fp_all is not None and saved_splits == SPLITS and saved.get("fingerprint") == fp_all[0]:
                        _VERIFIED_CACHE_MEMO[(str(root), SPLITS, fp_all[0])] = saved["cache"]
                        return _slice_cache(saved["cache"], splits)
            except Exception:
                pass
    data = load_yaml(root / "data.yaml")
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8-sig"))
    if not isinstance(meta, dict):
        raise ValueError("meta.json must contain an object")
    if meta.get("target_image_size") != [640, 640] or meta.get("num_classes") != 52:
        raise ValueError("Expected 640x640 cache and 52 classes")
    names = read_class_names(cfg.get("data", {}).get("class_table", "configs/classes.csv"))
    yaml_names = data.get("names")
    if isinstance(yaml_names, dict):
        indexed = {int(key): value for key, value in yaml_names.items()}
        if len(indexed) != len(yaml_names) or set(indexed) != set(range(52)):
            raise ValueError("data.yaml class IDs must be 0..51")
        yaml_names = [indexed[i] for i in range(52)]
    if data.get("nc") != 52 or yaml_names != names:
        raise ValueError("data.yaml nc/names do not match the ordered class table")
    records, identities, seen = {}, {}, {}
    for split in splits:
        declared = data.get(split)
        if not isinstance(declared, str) or declared.replace("\\", "/") != f"images/{split}":
            raise ValueError(f"Split {split} must point to images/{split} under data.root")
        image_dir, label_dir = root / "images" / split, root / "labels" / split
        for directory in (image_dir, label_dir):
            if not directory.is_dir() or not directory.resolve().is_relative_to(root):
                raise ValueError(f"Missing or external split directory: {directory}")
            if any(child.is_dir() for child in directory.iterdir()):
                raise ValueError(f"Split directories must be flat: {directory}")
        images = sorted((p for p in image_dir.iterdir() if p.suffix.lower() in EXTENSIONS),
                        key=lambda p: p.name)
        labels = [p for p in label_dir.iterdir() if p.suffix.lower() == ".txt"]
        if not images or len({p.stem for p in images}) != len(images):
            raise ValueError(f"Empty split or duplicate image stem: {split}")
        if len({p.stem for p in labels}) != len(labels) or {p.stem for p in images} != {p.stem for p in labels}:
            raise ValueError(f"Missing, orphan, or duplicate labels in split {split}")
        label_map = {p.stem: p for p in labels}
        split_records, manifest = [], []
        for image_id, image in enumerate(images, 1):
            label = label_map[image.stem]
            if not image.resolve().is_relative_to(root) or not label.resolve().is_relative_to(root):
                raise ValueError("Image/label symlinks must remain inside the source cache")
            image_bytes = image.read_bytes()
            with Image.open(io.BytesIO(image_bytes)) as decoded:
                if decoded.size != (640, 640):
                    raise ValueError(f"Expected 640x640 image: {image}")
                decoded.convert("RGB").load()
            boxes = parse_labels(label)
            image_digest, label_digest = hashlib.sha256(image_bytes).hexdigest(), file_hash(label)
            if image_digest in seen and seen[image_digest] != split:
                raise ValueError("Byte-identical images across splits")
            seen[image_digest] = split
            split_records.append(dict(path=image, label_path=label, image_id=image_id, boxes=boxes))
            manifest.append(dict(image=image.relative_to(root).as_posix(),
                                 label=label.relative_to(root).as_posix(),
                                 image_sha256=image_digest, label_sha256=label_digest))
        records[split] = split_records
        identities[split] = dict(count=len(images), annotations=sum(len(r["boxes"]) for r in split_records),
                                 manifest=manifest, sha256=content_hash(manifest))
    identity = dict(root=str(root), names=names, class_map_sha256=content_hash(names),
                    data_yaml_sha256=file_hash(root / "data.yaml"), meta_sha256=file_hash(root / "meta.json"),
                    splits=identities, byte_hash_check="does not establish scene isolation")
    result = ProcessedCache(root, names, records, identity)
    if fp_req is not None and fp_req[1] > 64:
        _VERIFIED_CACHE_MEMO[(str(root), tuple(splits), fp_req[0])] = result
    return result


def stage_training_cache(cache: ProcessedCache, staging: str | Path) -> Path:
    """Copy only images/labels into a fresh writable run-owned cache for Ultralytics."""
    import shutil
    staging = Path(staging).resolve()
    if staging.is_relative_to(cache.root) or cache.root.is_relative_to(staging):
        raise ValueError("Training staging must be separate from the source cache")
    if staging.exists():
        raise FileExistsError(f"Refusing to reuse dataset staging: {staging}")
    staging.mkdir(parents=True)
    for split, records in cache.records.items():
        (staging / "images" / split).mkdir(parents=True)
        (staging / "labels" / split).mkdir(parents=True)
        for record, expected in zip(records, cache.identity["splits"][split]["manifest"]):
            for key, folder, digest_key in (("path", "images", "image_sha256"), ("label_path", "labels", "label_sha256")):
                source = record[key]
                destination = staging / folder / split / source.name
                shutil.copy2(source, destination)
                if file_hash(destination) != expected[digest_key]:
                    raise ValueError(f"Dataset changed during staging: {source}")
    save_yaml(dict(path=staging.as_posix(), train="images/train", val="images/val", test="images/test",
                   nc=52, names=cache.names), staging / "data.yaml")
    return staging / "data.yaml"
