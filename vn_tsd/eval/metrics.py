"""Shared detection metrics: fractions in [0, 1], unavailable values are None."""
from __future__ import annotations
import math
from typing import Any

METRIC_KEYS = ("mAP50-95", "mAP50", "mAP75", "AR100")
PRIMARY_METRIC = "mAP50-95"


def summarize(raw: dict[str, Any]) -> dict[str, float | None]:
    result = {}
    for key in METRIC_KEYS:
        value = raw.get(key)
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
