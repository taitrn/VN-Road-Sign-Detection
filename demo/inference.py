"""Run one image through a trained checkpoint of either pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

PIPELINES = ("yolo26m", "faster_rcnn")


def _predict_faster_rcnn(image: Image.Image, checkpoint: str | Path, device: str, conf: float) -> list[dict[str, Any]]:
    import numpy as np
    import torch

    from vn_tsd.pipelines.faster_rcnn.model import build_faster_rcnn
    from vn_tsd.pipelines.yolo.predict import letterbox, original_box

    # Full training checkpoints hold the config dict, so load only files you trust.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    cfg["model"]["pretrained"] = False  # Weights come from the checkpoint; do not download COCO weights.
    model = build_faster_rcnn(cfg)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device).eval()
    canvas, scale, padding, size = letterbox(image)
    tensor = torch.from_numpy(np.asarray(canvas).copy()).permute(2, 0, 1).float().to(device) / 255
    with torch.inference_mode():
        output = model([tensor])[0]
    boxes = []
    for box, score, label in zip(output["boxes"].tolist(), output["scores"].tolist(), output["labels"].tolist()):
        if score >= conf:
            boxes.append(dict(xyxy=original_box(box, scale, padding, size), score=score, label=label - 1))
    return boxes


def predict(image: Image.Image | str | Path, checkpoint: str | Path, pipeline: str, *,
            device: str = "cpu", conf: float = 0.25) -> list[dict[str, Any]]:
    """Return boxes in original-image pixels: xyxy, score, zero-based class label."""
    if pipeline not in PIPELINES:
        raise ValueError(f"pipeline must be one of {PIPELINES}")
    if not isinstance(image, Image.Image):
        with Image.open(image) as opened:
            image = opened.convert("RGB")
    image = image.convert("RGB")
    if pipeline == "faster_rcnn":
        return _predict_faster_rcnn(image, checkpoint, device, conf)
    from vn_tsd.pipelines.yolo.predict import predict_image

    return predict_image(image, checkpoint, device=device, conf=conf)["boxes"]
