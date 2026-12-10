"""Shared detection metrics: fractions in [0, 1], unavailable values are None."""
from __future__ import annotations
import math
from typing import Any, Iterable

import numpy as np

METRIC_KEYS = ("mAP50-95", "mAP50", "mAP75", "AR100")
PRIMARY_METRIC = "mAP50-95"
# Other names for the same metric: torchmetrics/torchvision style and COCO style.
_ALIASES = {
    "mAP50-95": ("map", "AP50-95"),
    "mAP50": ("map_50", "AP50"),
    "mAP75": ("map_75", "AP75"),
    "AR100": ("mar_100", "AR_100"),
}
_COCO_STATS_INDEX = {"mAP50-95": 0, "mAP50": 1, "mAP75": 2, "AR100": 8}


def summarize(raw: dict[str, Any]) -> dict[str, float | None]:
    """Project metric dicts, aliases, or COCOeval `stats` onto the shared four keys."""
    stats = raw.get("stats")
    if isinstance(stats, (list, tuple, np.ndarray)) and len(stats) >= 9:
        # COCOeval writes -1 where no ground truth exists.
        raw = {key: None if float(stats[i]) < 0 else stats[i] for key, i in _COCO_STATS_INDEX.items()}
    result: dict[str, float | None] = {}
    for key in METRIC_KEYS:
        value = next((raw[name] for name in (key, *_ALIASES[key]) if raw.get(name) is not None), None)
        if value is None:
            result[key] = None
        elif isinstance(value, bool) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
            raise ValueError(f"{key} must be a finite fraction in [0, 1] or None")
        else:
            result[key] = float(value)
    return result


def summarize_yolo(results: Any) -> dict[str, float | None]:
    """Native Ultralytics mean recall is not COCO AR@100."""
    return summarize({"mAP50-95": results.box.map, "mAP50": results.box.map50,
                      "mAP75": results.box.map75, "AR100": None})


_IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)
_RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)


def _to_numpy(value: Any, dtype: Any = np.float32) -> np.ndarray:
    if value is None:
        return np.zeros((0,), dtype=dtype)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two [N, 4] and [M, 4] xyxy arrays."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float64)

    a = boxes_a.astype(np.float64, copy=False)
    b = boxes_b.astype(np.float64, copy=False)

    x1 = np.maximum(a[:, 0:1], b[None, :, 0])
    y1 = np.maximum(a[:, 1:2], b[None, :, 1])
    x2 = np.minimum(a[:, 2:3], b[None, :, 2])
    y2 = np.minimum(a[:, 3:4], b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def _index_samples(
    items: Iterable[dict[str, Any]],
) -> tuple[list[int], dict[int, dict[str, Any]]]:
    order: list[int] = []
    by_id: dict[int, dict[str, Any]] = {}
    for idx, item in enumerate(items):
        raw_id = item.get("image_id", idx)
        if hasattr(raw_id, "item"):
            raw_id = raw_id.item()
        img_id = int(raw_id)
        if img_id not in by_id:
            order.append(img_id)
        by_id[img_id] = item
    return order, by_id


def evaluate_torchvision(
    predictions: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    num_classes: int = 53,
    max_dets: int = 100,
    background_label: int | None = 0,
) -> dict[str, Any]:
    """Dependency-free COCO-style bbox metrics for torchvision Faster R-CNN outputs.

    Cross-check only. Both pipelines report vn_tsd.eval.coco_eval (pycocotools);
    tests assert that the two agree.

    Args:
        predictions: Sequence of dicts with `boxes` [N, 4], `scores` [N], `labels` [N],
            and optional `image_id`.
        targets: Sequence of dicts with `boxes` [M, 4], `labels` [M], and optional `image_id`.
        num_classes: Total classes in the model head (53 = 52 signs + background).
        max_dets: Maximum detections per image per category (AR@100 uses 100).
        background_label: Label ID reserved for background (0 for torchvision).
    """
    target_order, targets_by_id = _index_samples(targets)
    _, preds_by_id = _index_samples(predictions)

    start_cls = 1 if background_label == 0 else 0
    class_ids = [c for c in range(start_cls, int(num_classes)) if c != background_label]

    num_ious = len(_IOU_THRESHOLDS)
    ap_per_class: list[np.ndarray] = []
    ar_per_class: list[np.ndarray] = []
    per_class_ap50: dict[str, float] = {}

    for cls_id in class_ids:
        total_gt = 0
        all_scores: list[np.ndarray] = []
        matched_per_thr: list[list[np.ndarray]] = [[] for _ in range(num_ious)]

        for img_id in target_order:
            tgt = targets_by_id[img_id]
            t_boxes = _to_numpy(tgt.get("boxes"), np.float32).reshape(-1, 4)
            t_labels = _to_numpy(tgt.get("labels"), np.int64).reshape(-1)
            gt_mask = t_labels == cls_id
            gt_boxes = t_boxes[gt_mask]
            n_gt = int(gt_boxes.shape[0])
            total_gt += n_gt

            pred = preds_by_id.get(img_id)
            if pred is None:
                continue
            p_boxes = _to_numpy(pred.get("boxes"), np.float32).reshape(-1, 4)
            p_scores = _to_numpy(pred.get("scores"), np.float32).reshape(-1)
            p_labels = _to_numpy(pred.get("labels"), np.int64).reshape(-1)

            dt_mask = p_labels == cls_id
            if not np.any(dt_mask):
                continue

            dt_boxes = p_boxes[dt_mask]
            dt_scores = p_scores[dt_mask]
            order = np.argsort(-dt_scores, kind="mergesort")[:max_dets]
            dt_boxes = dt_boxes[order]
            dt_scores = dt_scores[order]
            n_dt = int(dt_boxes.shape[0])
            all_scores.append(dt_scores)

            if n_gt == 0:
                zeros = np.zeros((n_dt,), dtype=np.int8)
                for t_idx in range(num_ious):
                    matched_per_thr[t_idx].append(zeros)
                continue

            ious = _box_iou_matrix(dt_boxes, gt_boxes)
            for t_idx, thr in enumerate(_IOU_THRESHOLDS):
                gt_used = np.zeros((n_gt,), dtype=bool)
                dt_hit = np.zeros((n_dt,), dtype=np.int8)
                for d_idx in range(n_dt):
                    best_iou = float(thr)
                    best_g = -1
                    row = ious[d_idx]
                    for g_idx in range(n_gt):
                        if gt_used[g_idx]:
                            continue
                        val = float(row[g_idx])
                        if val >= best_iou:
                            best_iou = val
                            best_g = g_idx
                    if best_g >= 0:
                        gt_used[best_g] = True
                        dt_hit[d_idx] = 1
                matched_per_thr[t_idx].append(dt_hit)

        if total_gt == 0:
            continue

        cls_ap = np.zeros((num_ious,), dtype=np.float64)
        cls_ar = np.zeros((num_ious,), dtype=np.float64)

        if all_scores:
            scores_cat = np.concatenate(all_scores, axis=0)
            sort_idx = np.argsort(-scores_cat, kind="mergesort")
            for t_idx in range(num_ious):
                hits = np.concatenate(matched_per_thr[t_idx], axis=0)[sort_idx]
                tp = np.cumsum(hits, dtype=np.float64)
                fp = np.cumsum(1 - hits, dtype=np.float64)
                rc = tp / float(total_gt)
                pr = tp / np.maximum(tp + fp, np.spacing(1.0))

                cls_ar[t_idx] = float(rc[-1]) if rc.size > 0 else 0.0
                pr_env = np.maximum.accumulate(pr[::-1])[::-1]
                inds = np.searchsorted(rc, _RECALL_THRESHOLDS, side="left")
                q = np.zeros_like(_RECALL_THRESHOLDS)
                valid = inds < pr_env.size
                q[valid] = pr_env[inds[valid]]
                cls_ap[t_idx] = float(np.mean(q))

        ap_per_class.append(cls_ap)
        ar_per_class.append(cls_ar)
        fg_id = cls_id - 1 if background_label == 0 else cls_id
        per_class_ap50[str(fg_id)] = round(float(cls_ap[0]), 6)

    if not ap_per_class:
        return {
            "mAP50-95": 0.0,
            "mAP50": 0.0,
            "mAP75": 0.0,
            "AR100": 0.0,
            "per_class_AP50": {},
            "num_images": len(target_order),
            "num_classes_evaluated": 0,
        }

    ap_mat = np.stack(ap_per_class, axis=0)  # [K, 10]
    ar_mat = np.stack(ar_per_class, axis=0)  # [K, 10]

    return {
        "mAP50-95": round(float(np.mean(ap_mat)), 6),
        "mAP50": round(float(np.mean(ap_mat[:, 0])), 6),
        "mAP75": round(float(np.mean(ap_mat[:, 5])), 6),
        "AR100": round(float(np.mean(ar_mat)), 6),
        "per_class_AP50": per_class_ap50,
        "num_images": len(target_order),
        "num_classes_evaluated": len(ap_per_class),
    }
