from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vn_tsd.data.preprocess_online import describe_online_preprocess, resolve_online_preprocess
from vn_tsd.eval.metrics import evaluate_torchvision, summarize
from vn_tsd.pipelines.base import BasePipeline
from vn_tsd.pipelines.faster_rcnn.model import NUM_FOREGROUND_CLASSES
from vn_tsd.runtime.batch import per_rank_batch, world_size
from vn_tsd.runtime.pack import zip_run_dir
from vn_tsd.runtime.run_dir import with_run_hash
from vn_tsd.runtime.train_log import (
    history_row,
    log_early_stop,
    log_epoch,
    note_loss,
    train_bar,
)
from vn_tsd.utils.io import save_yaml
from vn_tsd.utils.seed import set_seed

if TYPE_CHECKING:
    import torch

try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    _TorchDataset = object  # type: ignore[assignment,misc]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _require_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python-headless (`cv2`) is required for Faster R-CNN dataset loading."
        ) from exc
    return cv2


def detection_collate_fn(
    batch: list[tuple["torch.Tensor", dict[str, "torch.Tensor"]]],
) -> tuple[list["torch.Tensor"], list[dict[str, "torch.Tensor"]]]:
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def _clip_and_filter_boxes(
    boxes: np.ndarray,
    labels: np.ndarray,
    width: int,
    height: int,
    min_side: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    if boxes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    clipped = boxes.copy().astype(np.float32)
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0.0, float(width))
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0.0, float(height))

    bw = clipped[:, 2] - clipped[:, 0]
    bh = clipped[:, 3] - clipped[:, 1]
    keep = (bw >= min_side) & (bh >= min_side)
    return clipped[keep], labels[keep]


def _apply_letterbox(
    image: np.ndarray,
    boxes: np.ndarray,
    target_hw: tuple[int, int],
    pad_value: int = 114,
) -> tuple[np.ndarray, np.ndarray]:
    """Aspect-ratio-preserving resize + symmetric padding (never touches disk cache)."""
    target_h, target_w = target_hw
    h, w = image.shape[:2]
    if h == target_h and w == target_w:
        return image, boxes

    cv2 = _require_cv2()
    scale = min(target_w / max(w, 1), target_h / max(h, 1))
    new_w = min(target_w, max(1, int(round(w * scale))))
    new_h = min(target_h, max(1, int(round(h * scale))))

    if (new_w, new_h) != (w, h):
        interp = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    else:
        resized = image

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )

    if boxes.shape[0] == 0:
        return padded, boxes

    sx = new_w / max(w, 1)
    sy = new_h / max(h, 1)
    out_boxes = boxes.copy().astype(np.float32)
    out_boxes[:, [0, 2]] = out_boxes[:, [0, 2]] * sx + left
    out_boxes[:, [1, 3]] = out_boxes[:, [1, 3]] * sy + top
    return padded, out_boxes


def _apply_scale_translate_jitter(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    jitter: float,
    pad_value: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if jitter <= 0.0:
        return image, boxes, labels

    cv2 = _require_cv2()
    h, w = image.shape[:2]
    scale = float(rng.uniform(max(0.5, 1.0 - jitter), 1.0 + jitter))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    max_dx = int(round(abs(w - new_w) + jitter * w * 0.5))
    max_dy = int(round(abs(h - new_h) + jitter * h * 0.5))
    dx = int(rng.integers(-max_dx, max_dx + 1)) if max_dx > 0 else 0
    dy = int(rng.integers(-max_dy, max_dy + 1)) if max_dy > 0 else 0

    canvas = np.full((h, w, 3), pad_value, dtype=np.uint8)
    src_x1 = max(0, -dx)
    src_y1 = max(0, -dy)
    src_x2 = min(new_w, w - dx)
    src_y2 = min(new_h, h - dy)

    dst_x1 = max(0, dx)
    dst_y1 = max(0, dy)
    dst_x2 = dst_x1 + max(0, src_x2 - src_x1)
    dst_y2 = dst_y1 + max(0, src_y2 - src_y1)

    if dst_x2 > dst_x1 and dst_y2 > dst_y1:
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = resized[src_y1:src_y2, src_x1:src_x2]

    if boxes.shape[0] == 0:
        return canvas, boxes, labels

    sx = new_w / max(w, 1)
    sy = new_h / max(h, 1)
    out_boxes = boxes.copy().astype(np.float32)
    out_boxes[:, [0, 2]] = out_boxes[:, [0, 2]] * sx + dx
    out_boxes[:, [1, 3]] = out_boxes[:, [1, 3]] * sy + dy
    out_boxes, out_labels = _clip_and_filter_boxes(out_boxes, labels, w, h)
    if out_boxes.shape[0] == 0:
        # Preserve original sample if random translation pushed every target off-canvas.
        return image, boxes, labels
    return canvas, out_boxes, out_labels


def _apply_color_jitter(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """In-memory photometric jitter (brightness, contrast, saturation, hue) on RGB uint8 image."""
    cv2 = _require_cv2()
    img = image.astype(np.float32)

    alpha = float(rng.uniform(0.85, 1.15))
    beta = float(rng.uniform(-18.0, 18.0))
    img = np.clip(img * alpha + beta, 0.0, 255.0).astype(np.uint8)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(-6.0, 6.0))) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.8, 1.2)), 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


class RoadSignDetectionDataset(_TorchDataset):
    """Reads read-only offline cache (YOLO txt labels) and produces torchvision Faster R-CNN targets."""

    def __init__(
        self,
        data_root: str | Path,
        split: str,
        cfg: dict[str, Any],
        seed: int = 42,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.cfg = cfg
        self.base_seed = int(seed)
        self._worker_rngs: dict[int, np.random.Generator] = {}

        self.images_dir = self.data_root / "images" / split
        self.labels_dir = self.data_root / "labels" / split
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"Split images directory not found: {self.images_dir}")

        self.image_paths = sorted(
            p for p in self.images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not self.image_paths:
            raise RuntimeError(f"No images found in {self.images_dir}")

        self.num_fg_classes = int(cfg.get("data", {}).get("num_classes", NUM_FOREGROUND_CLASSES))
        preprocess_cfg = cfg.get("preprocess", {})
        image_size = preprocess_cfg.get("image_size", [640, 640])
        self.target_hw = (int(image_size[0]), int(image_size[1]))
        self.pad_value = int(preprocess_cfg.get("pad_value", 114))

        # Online preprocessing flags come strictly from shared contract resolver.
        resolved = resolve_online_preprocess(cfg)
        if split == "train" and resolved["enabled"]:
            self.online = resolved
        else:
            self.online = {
                "enabled": False,
                "letterbox": False,
                "normalize": resolved["normalize"],
                "hflip": False,
                "color_jitter": False,
                "mosaic": False,
                "mixup": False,
                "jitter": 0.0,
            }

        raw_online = dict(cfg.get("online_preprocess") or {})
        self.mosaic_prob = float(raw_online.get("mosaic_prob", 0.5))
        self.mixup_prob = float(raw_online.get("mixup_prob", 0.3))

    def __len__(self) -> int:
        return len(self.image_paths)

    def _get_rng(self) -> np.random.Generator:
        import torch

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            key = -1
            seed_val = self.base_seed
        else:
            key = int(worker_info.id)
            seed_val = int(worker_info.seed)

        rng = self._worker_rngs.get(key)
        if rng is None:
            rng = np.random.default_rng(np.random.SeedSequence(seed_val))
            self._worker_rngs[key] = rng
        return rng

    def _load_raw_sample(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cv2 = _require_cv2()
        img_path = self.image_paths[idx]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        label_path = self.labels_dir / f"{img_path.stem}.txt"
        boxes_list: list[list[float]] = []
        labels_list: list[int] = []

        if label_path.is_file():
            content = label_path.read_text(encoding="utf-8").strip()
            if content:
                for line in content.splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    if cls_id < 0 or cls_id >= self.num_fg_classes:
                        continue
                    cx, cy, bw, bh = (
                        float(parts[1]),
                        float(parts[2]),
                        float(parts[3]),
                        float(parts[4]),
                    )
                    x1 = (cx - bw * 0.5) * w
                    y1 = (cy - bh * 0.5) * h
                    x2 = (cx + bw * 0.5) * w
                    y2 = (cy + bh * 0.5) * h
                    if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                        boxes_list.append([x1, y1, x2, y2])
                        # Shift class_id 0..51 -> 1..52 (0 is reserved for background)
                        labels_list.append(cls_id + 1)

        if boxes_list:
            boxes = np.asarray(boxes_list, dtype=np.float32)
            labels = np.asarray(labels_list, dtype=np.int64)
            boxes, labels = _clip_and_filter_boxes(boxes, labels, w, h, min_side=1.5)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)

        return rgb, boxes, labels

    def _load_mosaic(self, idx: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cv2 = _require_cv2()
        target_h, target_w = self.target_hw
        n = len(self.image_paths)
        indices = [idx] + [int(rng.integers(0, n)) for _ in range(3)]

        xc = int(rng.uniform(target_w * 0.3, target_w * 0.7))
        yc = int(rng.uniform(target_h * 0.3, target_h * 0.7))

        canvas = np.full((target_h, target_w, 3), self.pad_value, dtype=np.uint8)
        all_boxes: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []

        placements = [
            (0, 0, xc, yc),
            (xc, 0, target_w, yc),
            (0, yc, xc, target_h),
            (xc, yc, target_w, target_h),
        ]

        for sample_idx, (x1a, y1a, x2a, y2a) in zip(indices, placements):
            img, boxes, labels = self._load_raw_sample(sample_idx)
            ih, iw = img.shape[:2]
            pw = max(1, x2a - x1a)
            ph = max(1, y2a - y1a)

            scale = min(pw / max(iw, 1), ph / max(ih, 1))
            nw = min(pw, max(1, int(round(iw * scale))))
            nh = min(ph, max(1, int(round(ih * scale))))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

            off_x = x1a + (pw - nw) // 2
            off_y = y1a + (ph - nh) // 2
            canvas[off_y : off_y + nh, off_x : off_x + nw] = resized

            if boxes.shape[0] > 0:
                sx = nw / max(iw, 1)
                sy = nh / max(ih, 1)
                b = boxes.copy()
                b[:, [0, 2]] = b[:, [0, 2]] * sx + off_x
                b[:, [1, 3]] = b[:, [1, 3]] * sy + off_y
                all_boxes.append(b)
                all_labels.append(labels)

        if all_boxes:
            merged_boxes = np.concatenate(all_boxes, axis=0)
            merged_labels = np.concatenate(all_labels, axis=0)
            merged_boxes, merged_labels = _clip_and_filter_boxes(
                merged_boxes, merged_labels, target_w, target_h, min_side=2.0
            )
        else:
            merged_boxes = np.zeros((0, 4), dtype=np.float32)
            merged_labels = np.zeros((0,), dtype=np.int64)

        return canvas, merged_boxes, merged_labels

    def __getitem__(self, idx: int) -> tuple["torch.Tensor", dict[str, "torch.Tensor"]]:
        import torch

        rng = self._get_rng()

        if self.online["enabled"] and self.online["mosaic"] and rng.random() < self.mosaic_prob:
            img, boxes, labels = self._load_mosaic(idx, rng)
        else:
            img, boxes, labels = self._load_raw_sample(idx)
            if self.online["enabled"] and self.online["letterbox"]:
                img, boxes = _apply_letterbox(img, boxes, self.target_hw, self.pad_value)
                boxes, labels = _clip_and_filter_boxes(
                    boxes, labels, img.shape[1], img.shape[0], min_side=1.5
                )

        if self.online["enabled"] and self.online["mixup"] and rng.random() < self.mixup_prob:
            idx2 = int(rng.integers(0, len(self.image_paths)))
            img2, boxes2, labels2 = self._load_raw_sample(idx2)
            img2, boxes2 = _apply_letterbox(
                img2, boxes2, (img.shape[0], img.shape[1]), self.pad_value
            )
            boxes2, labels2 = _clip_and_filter_boxes(
                boxes2, labels2, img.shape[1], img.shape[0], min_side=1.5
            )
            lam = float(rng.beta(8.0, 8.0))
            img = np.clip(
                img.astype(np.float32) * lam + img2.astype(np.float32) * (1.0 - lam),
                0.0,
                255.0,
            ).astype(np.uint8)
            if boxes2.shape[0] > 0:
                boxes = np.concatenate([boxes, boxes2], axis=0) if boxes.shape[0] > 0 else boxes2
                labels = np.concatenate([labels, labels2], axis=0) if labels.shape[0] > 0 else labels2

        if self.online["enabled"] and self.online["jitter"] > 0.0:
            img, boxes, labels = _apply_scale_translate_jitter(
                img, boxes, labels, self.online["jitter"], self.pad_value, rng
            )

        if self.online["enabled"] and self.online["hflip"] and rng.random() < 0.5:
            w = img.shape[1]
            img = np.ascontiguousarray(img[:, ::-1, :])
            if boxes.shape[0] > 0:
                x1_old = boxes[:, 0].copy()
                x2_old = boxes[:, 2].copy()
                boxes[:, 0] = float(w) - x2_old
                boxes[:, 2] = float(w) - x1_old

        if self.online["enabled"] and self.online["color_jitter"]:
            img = _apply_color_jitter(img, rng)

        # Ensure deterministic target_hw on eval/test even if an image had non-uniform size
        if not self.online["enabled"] and (img.shape[0], img.shape[1]) != self.target_hw:
            img, boxes = _apply_letterbox(img, boxes, self.target_hw, self.pad_value)
            boxes, labels = _clip_and_filter_boxes(
                boxes, labels, img.shape[1], img.shape[0], min_side=1.5
            )

        img_tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0

        if boxes.shape[0] > 0:
            boxes_t = torch.from_numpy(boxes.astype(np.float32))
            labels_t = torch.from_numpy(labels.astype(np.int64))
            areas_t = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
            iscrowd_t = torch.zeros((boxes_t.shape[0],), dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            areas_t = torch.zeros((0,), dtype=torch.float32)
            iscrowd_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": areas_t,
            "iscrowd": iscrowd_t,
        }
        return img_tensor, target


def _seed_worker(worker_id: int) -> None:
    import torch

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed + worker_id)


def build_dataloaders(
    data_root: str | Path,
    cfg: dict[str, Any],
    seed: int = 42,
    rank: int = 0,
) -> tuple[Any, Any, Any, Any]:
    """Build train & val DataLoaders using per_rank_batch so 2-GPU global batch == shared.yaml batch."""
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    train_cfg = cfg.get("train", {})
    eval_cfg = cfg.get("eval", {})
    runtime_cfg = cfg.get("runtime_cfg", {})
    num_workers = int(train_cfg.get("workers", runtime_cfg.get("num_workers", 2)))

    is_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    ws = dist.get_world_size() if is_ddp else world_size()

    total_train_batch = int(train_cfg.get("batch_size", 8))
    total_eval_batch = int(eval_cfg.get("batch_size", 16))
    train_batch = per_rank_batch(total_train_batch, world=ws)
    eval_batch = per_rank_batch(total_eval_batch, world=ws)

    train_ds = RoadSignDetectionDataset(data_root, split="train", cfg=cfg, seed=seed + rank)
    val_ds = RoadSignDetectionDataset(data_root, split="val", cfg=cfg, seed=seed + rank)

    train_sampler: DistributedSampler | None = (
        DistributedSampler(train_ds, shuffle=True, drop_last=False) if is_ddp else None
    )
    val_sampler: DistributedSampler | None = (
        DistributedSampler(val_ds, shuffle=False, drop_last=False) if is_ddp else None
    )

    gen = torch.Generator()
    gen.manual_seed(seed + rank)

    pin_memory = bool(runtime_cfg.get("pin_memory", True)) and torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=train_batch,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=detection_collate_fn,
        worker_init_fn=_seed_worker,
        generator=gen,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=detection_collate_fn,
        worker_init_fn=_seed_worker,
        persistent_workers=(num_workers > 0),
    )
    return train_loader, val_loader, train_sampler, val_sampler


def _init_ddp_if_needed() -> tuple[int, int, int, bool]:
    """Initialize NCCL process group when launched under torchrun (WORLD_SIZE > 1)."""
    import torch
    import torch.distributed as dist

    ws = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    initialized_here = False

    if ws > 1 and dist.is_available() and not dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            backend = "nccl"
        else:
            backend = "gloo"
        dist.init_process_group(backend=backend)
        initialized_here = True

    if dist.is_available() and dist.is_initialized():
        ws = dist.get_world_size()
        rank = dist.get_rank()

    return rank, local_rank, ws, initialized_here


def _build_optimizer_and_scheduler(
    model: Any,
    cfg: dict[str, Any],
    steps_per_epoch: int,
) -> tuple[Any, Any]:
    """Build single-stage optimizer + linear warmup followed by cosine annealing."""
    import torch

    train_cfg = cfg.get("train", {})
    epochs = int(train_cfg.get("epochs", 20))
    opt_name = str(train_cfg.get("optimizer", "sgd")).lower()
    lr = float(train_cfg.get("lr", 0.005))
    momentum = float(train_cfg.get("momentum", 0.9))
    weight_decay = float(train_cfg.get("weight_decay", 0.0005))
    warmup_epochs = float(train_cfg.get("warmup_epochs", 1.0))
    warmup_start_factor = float(train_cfg.get("warmup_start_factor", 0.001))
    min_lr = float(train_cfg.get("min_lr", 1e-5))

    params = [p for p in model.parameters() if p.requires_grad]
    if opt_name == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            params, lr=lr, weight_decay=weight_decay
        )
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(
            params, lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer for Faster R-CNN: {opt_name}")

    total_steps = max(1, epochs * max(1, steps_per_epoch))
    warmup_steps = int(round(warmup_epochs * max(1, steps_per_epoch)))
    warmup_steps = max(0, min(warmup_steps, max(0, total_steps - 1)))

    if warmup_steps > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=max(1e-6, min(1.0, warmup_start_factor)),
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        cosine_steps = max(1, total_steps - warmup_steps)
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_steps,
            eta_min=min_lr,
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_steps],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_steps,
            eta_min=min_lr,
        )

    return optimizer, scheduler


def _resolve_wandb_run_name(cfg: dict[str, Any], pipeline_name: str, run_dir: Path) -> str:
    train_cfg = cfg.get("train", {})
    explicit = train_cfg.get("run_name")
    if explicit:
        return str(explicit)
    seed = int(train_cfg.get("seed", cfg.get("seed", 42)))
    epochs = int(train_cfg.get("epochs", 20))
    batch_size = int(train_cfg.get("batch_size", 8))
    online_enabled = resolve_online_preprocess(cfg)["enabled"]
    suffix = "_online" if online_enabled else ""
    base = f"{pipeline_name}_s{seed}_ep{epochs}_bs{batch_size}{suffix}"
    if "_" in run_dir.name:
        maybe_hash = run_dir.name.rsplit("_", 1)[-1]
        if len(maybe_hash) == 8:
            return with_run_hash(f"{base}_{maybe_hash}")
    return with_run_hash(base)


def _init_wandb(cfg: dict[str, Any], pipeline_name: str, run_dir: Path, is_main: bool) -> Any:
    if not is_main:
        return None
    train_cfg = cfg.get("train", {})
    require_wandb = bool(train_cfg.get("require_wandb", False))
    if os.environ.get("WANDB_MODE", "").lower() == "disabled" and not require_wandb:
        return None

    try:
        import wandb
    except ImportError as exc:
        if require_wandb:
            raise RuntimeError("require_wandb=true nhưng gói `wandb` chưa được cài đặt.") from exc
        return None

    project_cfg = cfg.get("project", {})
    entity = project_cfg.get("wandb_entity", "HCMUT_DL")
    project = project_cfg.get("wandb_project", "BTL")
    base_url = project_cfg.get("wandb_base_url")
    if base_url and not os.environ.get("WANDB_BASE_URL"):
        base_url_str = str(base_url).rstrip("/")
        # Forge's web portal URL hangs wandb.init; W&B API endpoint is api.wandb.ai.
        if base_url_str == "https://forge.coreweave.com":
            base_url_str = "https://api.wandb.ai"
        os.environ["WANDB_BASE_URL"] = base_url_str
    os.environ.setdefault("WANDB_INIT_TIMEOUT", "300")

    run_name = _resolve_wandb_run_name(cfg, pipeline_name, run_dir)
    try:
        return wandb.init(
            entity=entity,
            project=project,
            name=run_name,
            dir=str(run_dir),
            config=cfg,
            reinit=True,
        )
    except Exception as exc:
        if require_wandb:
            raise RuntimeError(
                f"Không thể khởi tạo W&B (entity={entity}, project={project}). "
                "Kiểm tra WANDB_API_KEY hoặc đặt train.require_wandb=false."
            ) from exc
        print(f"[wandb] offline/skipped ({exc})")
        return None


def _plot_training_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    if not history:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    map50_95 = [row["mAP50-95"] for row in history]
    map50 = [row["mAP50"] for row in history]
    map75 = [row["mAP75"] for row in history]
    ar100 = [row["AR100"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss")
    axes[0].set_title("Faster R-CNN Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, map50_95, marker="o", label="mAP50-95")
    axes[1].plot(epochs, map50, marker="s", label="mAP50")
    axes[1].plot(epochs, map75, marker="^", label="mAP75")
    axes[1].plot(epochs, ar100, marker="d", label="AR100")
    axes[1].set_title("Validation Detection Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _freeze_batchnorm_eval(model: Any) -> None:
    import torch.nn as nn

    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            module.eval()


def _load_checkpoint_payload(ckpt_file: Path, device: Any) -> dict[str, Any]:
    import torch

    try:
        return torch.load(ckpt_file, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(ckpt_file, map_location=device)


class FasterRCNNPipeline(BasePipeline):
    """Single-stage full-train Faster R-CNN (ResNet-50 FPN, 53 classes) with online preprocessing."""

    name = "faster_rcnn"

    def __init__(self, cfg: dict[str, Any], run_dir: Path) -> None:
        super().__init__(cfg, Path(run_dir))

    def _resolve_data_root(self) -> Path | None:
        raw_root = str(self.cfg.get("data", {}).get("root") or "").strip()
        if raw_root:
            p = Path(raw_root)
            if not p.is_dir():
                raise FileNotFoundError(f"data.root does not exist: {p}")
            return p
        default_root = Path("data/processed")
        if (default_root / "images" / "train").is_dir():
            return default_root
        return None

    def _resolve_device(self, local_rank: int = 0) -> Any:
        import torch

        runtime_device = str(self.cfg.get("runtime_cfg", {}).get("device") or "").lower()
        if runtime_device == "cpu" or not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(f"cuda:{local_rank}")

    def _evaluate_loader(
        self,
        model: Any,
        loader: Any,
        device: Any,
        is_ddp: bool = False,
        use_amp: bool = False,
    ) -> tuple[float, dict[str, Any]]:
        import torch
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP

        from vn_tsd.pipelines.faster_rcnn.model import NUM_MODEL_CLASSES

        raw_model = model.module if isinstance(model, DDP) else model
        amp_enabled = bool(use_amp) and device.type == "cuda"
        local_loss_sum = 0.0
        local_batches = 0

        local_preds: list[dict[str, Any]] = []
        local_targets: list[dict[str, Any]] = []

        with torch.no_grad():
            for images, targets in loader:
                dev_images = [img.to(device, non_blocking=True) for img in images]
                dev_targets = [
                    {k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets
                ]

                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    raw_model.train()
                    _freeze_batchnorm_eval(raw_model)
                    loss_dict = raw_model(dev_images, dev_targets)
                    batch_loss = sum(loss for loss in loss_dict.values())

                    raw_model.eval()
                    outputs = raw_model(dev_images)

                if torch.isfinite(batch_loss):
                    local_loss_sum += float(batch_loss.item())
                    local_batches += 1

                for out, tgt in zip(outputs, targets):
                    img_id = int(tgt["image_id"].item())
                    local_preds.append(
                        {
                            "image_id": img_id,
                            "boxes": out["boxes"].detach().cpu().numpy(),
                            "scores": out["scores"].detach().cpu().numpy(),
                            "labels": out["labels"].detach().cpu().numpy(),
                        }
                    )
                    local_targets.append(
                        {
                            "image_id": img_id,
                            "boxes": tgt["boxes"].detach().cpu().numpy(),
                            "labels": tgt["labels"].detach().cpu().numpy(),
                        }
                    )

        if is_ddp and dist.is_available() and dist.is_initialized():
            stats = torch.tensor([local_loss_sum, float(local_batches)], device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            val_loss = float(stats[0].item() / max(1.0, stats[1].item()))

            gathered_preds: list[list[dict[str, Any]]] = [None] * dist.get_world_size()  # type: ignore[list-item]
            gathered_targets: list[list[dict[str, Any]]] = [None] * dist.get_world_size()  # type: ignore[list-item]
            dist.all_gather_object(gathered_preds, local_preds)
            dist.all_gather_object(gathered_targets, local_targets)

            # Deduplicate padded samples introduced by DistributedSampler
            dedup_preds: dict[int, dict[str, Any]] = {}
            for rank_list in gathered_preds:
                for item in rank_list:
                    dedup_preds.setdefault(int(item["image_id"]), item)

            dedup_targets: dict[int, dict[str, Any]] = {}
            for rank_list in gathered_targets:
                for item in rank_list:
                    dedup_targets.setdefault(int(item["image_id"]), item)

            all_preds = [dedup_preds[k] for k in sorted(dedup_preds)]
            all_targets = [dedup_targets[k] for k in sorted(dedup_targets)]
        else:
            val_loss = local_loss_sum / max(1, local_batches)
            all_preds = local_preds
            all_targets = local_targets

        detailed = evaluate_torchvision(
            predictions=all_preds,
            targets=all_targets,
            num_classes=NUM_MODEL_CLASSES,
        )
        return val_loss, detailed

    def evaluate(
        self,
        split: str | None = None,
        checkpoint_path: str | Path | None = None,
        data_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Evaluate a trained Faster R-CNN checkpoint on `test` or `val` split."""
        import torch
        from torch.utils.data import DataLoader

        from vn_tsd.pipelines.faster_rcnn.model import build_faster_rcnn

        eval_cfg = self.cfg.get("eval", {})
        train_cfg = self.cfg.get("train", {})
        runtime_cfg = self.cfg.get("runtime_cfg", {})
        target_split = split or str(eval_cfg.get("split", "test"))
        root = Path(data_root) if data_root is not None else self._resolve_data_root()
        if root is None and (Path("data/processed") / "images" / target_split).is_dir():
            root = Path("data/processed")
        if root is None:
            raise FileNotFoundError("data.root is not configured and data/processed was not found.")

        ckpt_file = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else self.run_dir / "checkpoints" / "checkpoint_best.pt"
        )
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

        device = self._resolve_device(0)
        model = build_faster_rcnn(self.cfg).to(device)
        ckpt = _load_checkpoint_payload(ckpt_file, device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        seed = int(train_cfg.get("seed", self.cfg.get("seed", 42)))
        ds = RoadSignDetectionDataset(root, split=target_split, cfg=self.cfg, seed=seed)
        eval_batch = per_rank_batch(int(eval_cfg.get("batch_size", 16)))
        num_workers = int(train_cfg.get("workers", runtime_cfg.get("num_workers", 2)))
        pin_memory = bool(runtime_cfg.get("pin_memory", True)) and device.type == "cuda"
        use_amp = bool(train_cfg.get("amp", runtime_cfg.get("mixed_precision", True))) and device.type == "cuda"

        loader = DataLoader(
            ds,
            batch_size=eval_batch,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=detection_collate_fn,
        )

        eval_loss, detailed = self._evaluate_loader(
            model, loader, device, is_ddp=False, use_amp=use_amp
        )
        summary = summarize(detailed)
        result = {
            "pipeline": self.name,
            "split": target_split,
            "checkpoint": str(ckpt_file),
            "eval_loss": round(eval_loss, 6),
            **summary,
            "per_class_AP50": detailed.get("per_class_AP50", {}),
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / f"eval_{target_split}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result

    def fit(self) -> dict[str, Any]:
        train_cfg = self.cfg.get("train", {})
        eval_cfg = self.cfg.get("eval", {})
        runtime_cfg = self.cfg.get("runtime_cfg", {})
        seed = int(train_cfg.get("seed", self.cfg.get("seed", 42)))

        data_root = self._resolve_data_root()
        if data_root is None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            save_yaml(self.cfg, self.run_dir / "resolved_config.yaml")
            metrics = {
                "pipeline": self.name,
                "status": "scaffold",
                "online": describe_online_preprocess(self.cfg),
                "world_size": world_size(),
                "per_rank_train_batch": per_rank_batch(int(train_cfg.get("batch_size", 8))),
                "per_rank_eval_batch": per_rank_batch(int(eval_cfg.get("batch_size", 16))),
            }
            (self.run_dir / "metrics.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
            return metrics

        import torch
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        from torch.utils.data.distributed import DistributedSampler

        from vn_tsd.pipelines.faster_rcnn.model import NUM_MODEL_CLASSES, build_faster_rcnn

        rank, local_rank, ws, initialized_ddp = _init_ddp_if_needed()
        is_main = rank == 0
        is_ddp = ws > 1

        try:
            set_seed(seed + rank)

            if is_main:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                save_yaml(self.cfg, self.run_dir / "resolved_config.yaml")

            device = self._resolve_device(local_rank)

            train_loader, val_loader, train_sampler, _ = build_dataloaders(
                data_root=data_root,
                cfg=self.cfg,
                seed=seed,
                rank=rank,
            )

            model = build_faster_rcnn(self.cfg).to(device)
            if is_ddp:
                model = DDP(
                    model,
                    device_ids=[local_rank] if device.type == "cuda" else None,
                    output_device=local_rank if device.type == "cuda" else None,
                )
            raw_model = model.module if isinstance(model, DDP) else model

            epochs = int(train_cfg.get("epochs", 20))
            patience = int(train_cfg.get("early_stopping_patience", 10))
            primary_metric = str(
                train_cfg.get("primary_metric")
                or self.cfg.get("metrics", {}).get("primary")
                or "mAP50-95"
            )
            clip_grad_norm = float(train_cfg.get("clip_grad_norm", 5.0))
            use_amp = (
                bool(train_cfg.get("amp", runtime_cfg.get("mixed_precision", True)))
                and device.type == "cuda"
            )

            optimizer, scheduler = _build_optimizer_and_scheduler(
                raw_model, self.cfg, steps_per_epoch=len(train_loader)
            )
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            wandb_run = _init_wandb(self.cfg, self.name, self.run_dir, is_main=is_main)

            if is_main:
                total_tb = int(train_cfg.get("batch_size", 8))
                per_rank_tb = per_rank_batch(total_tb, world=ws)
                print(
                    f"[{self.name}] world_size={ws} | total_batch={total_tb} "
                    f"(per_rank={per_rank_tb}) | num_classes={NUM_MODEL_CLASSES} | "
                    f"{describe_online_preprocess(self.cfg)}"
                )

            ckpt_dir = self.run_dir / "checkpoints"
            if is_main:
                ckpt_dir.mkdir(parents=True, exist_ok=True)

            history: list[dict[str, Any]] = []
            best_score = -math.inf
            best_val_metrics: dict[str, float] = {
                "mAP50-95": 0.0,
                "mAP50": 0.0,
                "mAP75": 0.0,
                "AR100": 0.0,
            }
            best_epoch = 0
            epochs_without_improve = 0

            for epoch in range(1, epochs + 1):
                if isinstance(train_sampler, DistributedSampler):
                    train_sampler.set_epoch(epoch)

                model.train()
                local_train_loss = 0.0
                local_steps = 0

                bar = train_bar(train_loader, epoch, epochs, stage="train", is_main=is_main)
                for images, targets in bar:
                    dev_images = [img.to(device, non_blocking=True) for img in images]
                    dev_targets = [
                        {k: v.to(device, non_blocking=True) for k, v in t.items()}
                        for t in targets
                    ]

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        loss_dict = model(dev_images, dev_targets)
                        total_loss = sum(loss for loss in loss_dict.values())

                    finite_flag = torch.tensor(
                        [1 if torch.isfinite(total_loss) else 0],
                        device=device,
                        dtype=torch.int64,
                    )
                    if is_ddp and dist.is_available() and dist.is_initialized():
                        dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
                    if int(finite_flag.item()) == 0:
                        optimizer.zero_grad(set_to_none=True)
                        continue

                    scaler.scale(total_loss).backward()
                    if clip_grad_norm > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)

                    scale_before = scaler.get_scale() if use_amp else 1.0
                    scaler.step(optimizer)
                    scaler.update()
                    if not use_amp or scaler.get_scale() >= scale_before:
                        scheduler.step()

                    step_loss = float(total_loss.item())
                    local_train_loss += step_loss
                    local_steps += 1
                    note_loss(bar, local_train_loss / local_steps)

                if is_ddp and dist.is_available() and dist.is_initialized():
                    t_stats = torch.tensor([local_train_loss, float(local_steps)], device=device)
                    dist.all_reduce(t_stats, op=dist.ReduceOp.SUM)
                    train_loss = float(t_stats[0].item() / max(1.0, t_stats[1].item()))
                else:
                    train_loss = local_train_loss / max(1, local_steps)

                val_loss, detailed_val = self._evaluate_loader(
                    model, val_loader, device, is_ddp=is_ddp, use_amp=use_amp
                )
                val_summary = summarize(detailed_val)
                current_lr = float(optimizer.param_groups[0]["lr"])

                primary_val = float(val_summary.get(primary_metric, val_summary["mAP50-95"]))
                is_best = primary_val > best_score
                if is_best:
                    best_score = primary_val
                    best_val_metrics = dict(val_summary)
                    best_epoch = epoch
                    epochs_without_improve = 0
                else:
                    epochs_without_improve += 1

                log_epoch(
                    epoch=epoch,
                    total_epochs=epochs,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    metrics=val_summary,
                    lr=current_lr,
                    is_best=is_best,
                    primary=primary_metric,
                    is_main=is_main,
                )

                if is_main:
                    row = history_row(epoch, train_loss, val_loss, val_summary, current_lr)
                    history.append(row)
                    (self.run_dir / "history.json").write_text(
                        json.dumps(history, indent=2), encoding="utf-8"
                    )

                    ckpt_payload = {
                        "epoch": epoch,
                        "pipeline": self.name,
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "best_score": best_score,
                        "val_metrics": val_summary,
                        "config": self.cfg,
                    }
                    torch.save(ckpt_payload, ckpt_dir / "checkpoint_last.pt")
                    if is_best:
                        torch.save(ckpt_payload, ckpt_dir / "checkpoint_best.pt")

                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "epoch": epoch,
                                "train/loss": train_loss,
                                "val/loss": val_loss,
                                "val/mAP50-95": val_summary["mAP50-95"],
                                "val/mAP50": val_summary["mAP50"],
                                "val/mAP75": val_summary["mAP75"],
                                "val/AR100": val_summary["AR100"],
                                "train/lr": current_lr,
                            },
                            step=epoch,
                        )

                if patience > 0 and epochs_without_improve >= patience:
                    log_early_stop(epoch, patience, is_main=is_main)
                    break

            if is_ddp and dist.is_available() and dist.is_initialized():
                dist.barrier()

            final_metrics: dict[str, Any] = {
                "pipeline": self.name,
                "status": "completed",
                "online": describe_online_preprocess(self.cfg),
                "world_size": ws,
                "per_rank_train_batch": per_rank_batch(int(train_cfg.get("batch_size", 8)), world=ws),
                "per_rank_eval_batch": per_rank_batch(int(eval_cfg.get("batch_size", 16)), world=ws),
                "best_epoch": best_epoch,
                "primary_metric": primary_metric,
                "val_best": best_val_metrics,
                **best_val_metrics,
            }

            if is_main:
                _plot_training_curves(history, self.run_dir / "figures" / "training_curves.png")

                if bool(eval_cfg.get("auto_eval_test", True)):
                    test_split = str(eval_cfg.get("split", "test"))
                    if (data_root / "images" / test_split).is_dir() and (
                        ckpt_dir / "checkpoint_best.pt"
                    ).is_file():
                        test_res = self.evaluate(
                            split=test_split,
                            checkpoint_path=ckpt_dir / "checkpoint_best.pt",
                            data_root=data_root,
                        )
                        test_summary = summarize(test_res)
                        final_metrics["test"] = test_summary
                        final_metrics.update(test_summary)
                        if wandb_run is not None:
                            wandb_run.log(
                                {
                                    "test/mAP50-95": test_summary["mAP50-95"],
                                    "test/mAP50": test_summary["mAP50"],
                                    "test/mAP75": test_summary["mAP75"],
                                    "test/AR100": test_summary["AR100"],
                                }
                            )

                (self.run_dir / "metrics.json").write_text(
                    json.dumps(final_metrics, indent=2), encoding="utf-8"
                )

                zip_path: Path | None = None
                if bool(self.cfg.get("outputs", {}).get("zip_after_train", True)):
                    zip_path = zip_run_dir(self.run_dir)

                if wandb_run is not None:
                    try:
                        import wandb

                        art = wandb.Artifact(
                            name=wandb_run.name or self.run_dir.name,
                            type="model",
                        )
                        for rel_path in (
                            "checkpoints/checkpoint_best.pt",
                            "metrics.json",
                            f"eval_{eval_cfg.get('split', 'test')}.json",
                            "history.json",
                            "resolved_config.yaml",
                            "figures/training_curves.png",
                        ):
                            p = self.run_dir / rel_path
                            if p.is_file():
                                art.add_file(str(p), name=rel_path)
                        if zip_path is not None and zip_path.is_file():
                            art.add_file(str(zip_path), name=zip_path.name)
                        wandb_run.log_artifact(art)
                    except Exception as exc:
                        print(f"[wandb] artifact upload skipped ({exc})")
                    wandb_run.finish()

            return final_metrics
        finally:
            if initialized_ddp and dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
