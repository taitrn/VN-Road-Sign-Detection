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
                stats_indices=[0, 1, 2, 8], area="all", extended_stats_indices=[3, 9])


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
    small = [a for a in annotations if 0 <= a["area"] <= 1024 and not a.get("iscrowd", 0)]
    return dict(metrics=summarize(dict(zip(METRIC_KEYS, [value(i) for i in (0, 1, 2, 8)]))),
                extended=dict(AP_small=value(3), AR100_small=value(9), n_gt_small=len(small),
                              classes_with_small_gt=len({a["category_id"] for a in small}),
                              classes_with_gt=len({a["category_id"] for a in annotations})),
                evaluator=evaluator_metadata())
