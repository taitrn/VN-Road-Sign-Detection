"""One COCO bbox evaluator for YOLO and the shared Faster R-CNN interface."""
from __future__ import annotations

import contextlib
import copy
import importlib.metadata
import io
import math
from typing import Any

from vn_tsd.eval.metrics import METRIC_KEYS, summarize


def evaluator_metadata() -> dict[str, Any]:
    return dict(evaluator="pycocotools.COCOeval bbox", version=importlib.metadata.version("pycocotools"),
                iou="0.50:0.05:0.95", recall_thresholds=101, maxDets=[1, 10, 100],
                stats_indices=[0, 1, 2, 8], area="all", extended_stats_indices=[3, 4, 5, 9, 10, 11])


def coco_metrics(ground_truth: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    image_ids = {image["id"] for image in ground_truth["images"]}
    class_ids = {category["id"] for category in ground_truth["categories"]}
    for prediction in predictions:
        bbox, score = prediction.get("bbox"), prediction.get("score")
        if (prediction.get("image_id") not in image_ids or prediction.get("category_id") not in class_ids
                or isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(score) or not 0 <= score <= 1
                or not isinstance(bbox, (list, tuple)) or len(bbox) != 4
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bbox)
                or bbox[2] <= 0 or bbox[3] <= 0):
            raise ValueError("Invalid prediction in COCO export")
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = copy.deepcopy(ground_truth)
        gt.createIndex()
        if predictions:
            detected = gt.loadRes(copy.deepcopy(predictions))
        else:
            detected = COCO()
            detected.dataset = dict(images=copy.deepcopy(ground_truth["images"]),
                                    categories=copy.deepcopy(ground_truth["categories"]), annotations=[])
            detected.createIndex()
        evaluator = COCOeval(gt, detected, "bbox")
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    def value(index: int) -> float | None:
        number = float(evaluator.stats[index])
        return None if number < 0 else number
    annotations = ground_truth["annotations"]
    noncrowd = [a for a in annotations if not a.get("iscrowd", 0)]
    small = [a for a in noncrowd if 0 <= a["area"] <= 1024]
    medium = [a for a in noncrowd if 1024 < a["area"] <= 9216]
    large = [a for a in noncrowd if a["area"] > 9216]
    cat_names = {c["id"]: c["name"] for c in ground_truth["categories"]}
    gt_counts: dict[int, int] = {}
    for ann in noncrowd:
        cid = int(ann["category_id"])
        gt_counts[cid] = gt_counts.get(cid, 0) + 1
    precision = evaluator.eval.get("precision") if isinstance(evaluator.eval, dict) else None
    per_class = []
    if precision is not None and getattr(precision, "ndim", 0) == 5:
        for k, cid in enumerate(evaluator.params.catIds):
            if gt_counts.get(int(cid), 0) <= 0:
                continue
            p_slice = precision[:, :, k, 0, 2]
            valid = p_slice[p_slice > -1]
            if valid.size == 0:
                continue
            per_class.append(dict(
                class_id=int(cid),
                name=str(cat_names.get(int(cid), cid)),
                ap=round(float(valid.mean()), 6),
                n_gt=int(gt_counts[int(cid)]),
            ))
    per_class.sort(key=lambda item: (item["ap"], item["class_id"]))
    lowest_ap_classes = per_class[:5]
    ap_small = value(3)
    return dict(metrics=summarize(dict(zip(METRIC_KEYS, [value(i) for i in (0, 1, 2, 8)]))),
                extended=dict(AP_small=ap_small, AR100_small=value(9),
                              mAP_small=ap_small, mAP_medium=value(4), mAP_large=value(5),
                              AR100_medium=value(10), AR100_large=value(11),
                              n_gt_small=len(small), n_gt_medium=len(medium), n_gt_large=len(large),
                              classes_with_small_gt=len({a["category_id"] for a in small}),
                              classes_with_gt=len({a["category_id"] for a in annotations})),
                per_class=per_class, lowest_ap_classes=lowest_ap_classes,
                evaluator=evaluator_metadata())


def torchvision_coco_metrics(predictions: list[dict[str, Any]], targets: list[dict[str, Any]],
                             num_foreground: int = 52, image_size: int = 640) -> dict[str, Any]:
    """Score torchvision outputs (xyxy boxes, labels 1..K, 0 = background) with coco_metrics.

    Areas are measured in the evaluated image space, so image_size only documents the canvas.
    """
    import numpy as np

    images, annotations, rows = [], [], []
    for target in targets:
        image_id = int(target["image_id"])
        images.append(dict(id=image_id, width=image_size, height=image_size))
        for box, label in zip(np.asarray(target["boxes"], dtype=np.float64).reshape(-1, 4),
                              np.asarray(target["labels"]).reshape(-1)):
            x1, y1, x2, y2 = map(float, box)
            annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=int(label) - 1,
                                    bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1), iscrowd=0))
    for prediction in predictions:
        for box, score, label in zip(np.asarray(prediction["boxes"], dtype=np.float64).reshape(-1, 4),
                                     np.asarray(prediction["scores"]).reshape(-1),
                                     np.asarray(prediction["labels"]).reshape(-1)):
            x1, y1, x2, y2 = map(float, box)
            if x2 <= x1 or y2 <= y1:
                continue  # A degenerate box cannot match any ground truth.
            rows.append(dict(image_id=int(prediction["image_id"]), category_id=int(label) - 1,
                             bbox=[x1, y1, x2 - x1, y2 - y1], score=float(score)))
    truth = dict(info={}, images=images, annotations=annotations,
                 categories=[dict(id=i, name=str(i)) for i in range(num_foreground)])
    return coco_metrics(truth, rows)
