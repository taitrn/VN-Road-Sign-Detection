"""Real YOLO prediction with explicit RGB input and original-image coordinates."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from vn_tsd.data.dataset_contract import file_hash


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


def predict_batch(model, images: list[Image.Image], *, conf=0.001, iou=0.5, max_det=100):
    import torch
    from ultralytics.utils.nms import non_max_suppression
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
    previous_end2end = head.end2end
    try:
        model.eval()
        head.end2end = False  # explicit one-to-many output followed by class-aware NMS
        with torch.inference_mode():
            raw = model(batch)
            predictions = raw[0] if isinstance(raw, tuple) else raw
            outputs = non_max_suppression(predictions, conf_thres=conf, iou_thres=iou,
                                          nc=52, max_det=max_det, end2end=False)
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
