from __future__ import annotations

from typing import Any

__all__ = [
    "FasterRCNNPipeline",
    "NUM_FOREGROUND_CLASSES",
    "NUM_MODEL_CLASSES",
    "RoadSignDetectionDataset",
    "build_dataloaders",
    "build_faster_rcnn",
    "detection_collate_fn",
]


def __getattr__(name: str) -> Any:
    if name in ("NUM_FOREGROUND_CLASSES", "NUM_MODEL_CLASSES", "build_faster_rcnn"):
        from vn_tsd.pipelines.faster_rcnn import model

        return getattr(model, name)
    if name in (
        "FasterRCNNPipeline",
        "RoadSignDetectionDataset",
        "build_dataloaders",
        "detection_collate_fn",
    ):
        from vn_tsd.pipelines.faster_rcnn import train

        return getattr(train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
