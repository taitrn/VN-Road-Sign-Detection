"""Real YOLO prediction with explicit RGB input and original-image coordinates."""
from __future__ import annotations

import time
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from vn_tsd.data.dataset_contract import file_hash

LOGGER = logging.getLogger(__name__)
PREDICTION_POLICY = "one2many-fp32-classwise-nms-valid-geometry-v2"


def postprocess(predictions, batch_size: int, *, conf=0.001, iou=0.5, max_det=100,
                diagnostics=None):
    """Filter decoded BCN xywh candidates before class-aware NMS.

    YOLO26 reg_max=1 uses direct, unconstrained distances. Finite decoded
    widths/heights can be nonpositive. Reject those candidates, without a
    minimum size or endpoint repair. Structural/numerical errors remain fatal.
    """
    import torch
    from torchvision.ops import nms

    if (not isinstance(predictions, torch.Tensor) or predictions.ndim != 3
            or predictions.shape[:2] != (batch_size, 56) or not predictions.is_floating_point()):
        raise ValueError("Expected floating YOLO predictions shaped (batch, 56, anchors)")
    if not 0 <= conf <= 1 or not 0 <= iou <= 1 or isinstance(max_det, bool) or not isinstance(max_det, int) or max_det < 1:
        raise ValueError("Invalid prediction thresholds or detection limit")
    predictions = predictions.float()
    if not torch.isfinite(predictions).all():
        raise ValueError("Nonfinite model prediction before NMS")
    scores = predictions[:, 4:]
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Model class probabilities must be in [0,1]")
    result, rejected = [], []
    for image_index, prediction in enumerate(predictions.transpose(1, 2)):
        confidence, labels = prediction[:, 4:].max(1)
        candidate = confidence > conf
        center, extent = prediction[:, :2], prediction[:, 2:4]
        boxes = torch.cat((center - extent / 2, center + extent / 2), 1)
        if not torch.isfinite(boxes).all():
            raise ValueError("Nonfinite decoded box coordinates")
        valid = (extent > 0).all(1) & (boxes[:, 2:] > boxes[:, :2]).all(1)
        rejected.append(int((candidate & ~valid).sum()))
        if diagnostics is not None and rejected[-1]:
            examples = diagnostics.setdefault("invalid_geometry_examples", [])
            for index in (candidate & ~valid).nonzero().flatten()[:max(0, 3-len(examples))].tolist():
                examples.append(dict(image_index=diagnostics.get("images", 0) + image_index,
                                     xywh=prediction[index, :4].tolist(),
                                     score=float(confidence[index]), label=int(labels[index])))
        selected = (candidate & valid).nonzero().flatten()
        # Match the native pre-NMS confidence cap; no time-based partial batches.
        selected = selected[confidence[selected].argsort(descending=True)[:30000]]
        kept = []
        # Separate classes avoid coordinate-offset rounding that can erase tiny boxes.
        for label in labels[selected].unique():
            group = selected[labels[selected] == label]
            kept.append(group[nms(boxes[group], confidence[group], iou)])
        indices = torch.cat(kept) if kept else selected
        indices = indices[confidence[indices].argsort(descending=True)[:max_det]]
        result.append(torch.cat((boxes[indices], confidence[indices, None], labels[indices, None]), 1))
    count = sum(rejected)
    if diagnostics is not None:
        diagnostics["invalid_geometry"] = diagnostics.get("invalid_geometry", 0) + count
        diagnostics["images"] = diagnostics.get("images", 0) + batch_size
        diagnostics["policy"] = PREDICTION_POLICY
    elif count:
        # Evaluation aggregates across batches; direct callers get one diagnostic per call.
        LOGGER.warning("Rejected %d geometrically invalid confident candidates; per image=%s", count, rejected)
    return result


def letterbox(image: Image.Image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    scale = min(640 / width, 640 / height)
    resized = (round(width * scale), round(height * scale))
    padding = ((640-resized[0])//2, (640-resized[1])//2)
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    canvas.paste(image.resize(resized, Image.Resampling.BILINEAR), padding)
    return canvas, scale, padding, (width, height)


def original_box(xyxy, scale, padding, size):
    width, height = size
    return [max(0.0, min(float(width), (float(xyxy[0])-padding[0])/scale)),
            max(0.0, min(float(height), (float(xyxy[1])-padding[1])/scale)),
            max(0.0, min(float(width), (float(xyxy[2])-padding[0])/scale)),
            max(0.0, min(float(height), (float(xyxy[3])-padding[1])/scale))]


def predict_batch(model, images: list[Image.Image], *, conf=0.001, iou=0.5, max_det=100,
                  diagnostics=None):
    import torch
    if not images:
        return []
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    arrays = [np.asarray(image.convert("RGB"), dtype=np.uint8).copy() for image in images]
    if any(array.shape != (640, 640, 3) for array in arrays):
        raise ValueError("predict_batch expects already-letterboxed 640x640 RGB images")
    batch = torch.from_numpy(np.stack(arrays)).permute(0,3,1,2).to(device=device, dtype=dtype) / 255
    flags = [(module, module.training) for module in model.modules()]
    head = model.model[-1]
    if getattr(head, "nc", None) != 52 or getattr(head, "cv2", None) is None:
        raise ValueError("Expected an unfused 52-class one-to-many detection head")
    previous_end2end = head.end2end
    previous_xyxy = head.xyxy
    try:
        model.eval()
        head.end2end = False  # explicit one-to-many output followed by class-aware NMS
        head.xyxy = False
        with torch.inference_mode():
            raw = model(batch)
            predictions = raw[0] if isinstance(raw, tuple) else raw
            outputs = postprocess(predictions, len(images), conf=conf, iou=iou,
                                  max_det=max_det, diagnostics=diagnostics)
        result = []
        for output in outputs:
            if not torch.isfinite(output).all():
                raise ValueError("Nonfinite model prediction")
            boxes = []
            for row in output.detach().cpu().tolist():
                x1, y1, x2, y2, score, label = row[:6]
                if not 0 <= int(label) < 52 or int(label) != label or x2 <= x1 or y2 <= y1:
                    raise ValueError("Invalid model prediction")
                boxes.append(dict(xyxy=[x1,y1,x2,y2], score=score, label=int(label)))
            result.append(boxes)
        if len(result) != len(images):
            raise ValueError("Prediction coverage mismatch")
        return result
    finally:
        head.end2end = previous_end2end
        head.xyxy = previous_xyxy
        for module, training in flags:
            module.training = training


def predict_image(image: Image.Image, checkpoint: str | Path, *, device="cpu", conf=0.25):
    import torch
    from vn_tsd.pipelines.yolo.model import load_checkpoint
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    if not 0 <= conf <= 1:
        raise ValueError("conf must be in [0,1]")
    model, metadata = load_checkpoint(checkpoint, device=device)
    canvas, scale, padding, size = letterbox(image)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    settings = metadata["resolved_config"]["model"]
    detections = predict_batch(model, [canvas], conf=conf, iou=settings["nms_thresh"],
                               max_det=settings["detections_per_img"])[0]
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = 1000 * (time.perf_counter() - started)
    boxes = []
    for detection in detections:
        box = original_box(detection["xyxy"], scale, padding, size)
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append(dict(detection, xyxy=box))
    return dict(boxes=boxes, image_size=list(size), coordinate_space="original", mode="real",
                postprocessing=dict(score_thresh=conf, nms_thresh=settings["nms_thresh"],
                                    detections_per_img=settings["detections_per_img"]),
                inference_ms=elapsed, timing_scope="normalized batch forward and NMS; excludes model load and letterbox",
                checkpoint_sha256=file_hash(checkpoint), initialization=metadata.get("initialization"))
