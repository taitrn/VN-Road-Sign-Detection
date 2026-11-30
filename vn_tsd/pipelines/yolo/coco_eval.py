"""COCO export from a real model using the common cache/image ID contract."""
from __future__ import annotations

from PIL import Image
import logging

from vn_tsd.eval.coco_eval import coco_metrics
from vn_tsd.pipelines.yolo.progress import Progress


def evaluate_model(model, cache, split, cfg):
    from vn_tsd.pipelines.yolo.predict import predict_batch, PREDICTION_POLICY
    records = cache.records[split]
    predictions = []
    diagnostics = {}
    step = int(cfg["eval"]["batch_size"])
    with Progress(f"{split} prediction images", total=len(records), estimate=True) as progress:
        for start in range(0, len(records), step):
            chunk = records[start:start+step]
            images = []
            for record in chunk:
                with Image.open(record["path"]) as image:
                    images.append(image.convert("RGB"))
            outputs = predict_batch(model, images, conf=cfg["model"]["score_thresh"],
                                    iou=cfg["model"]["nms_thresh"], max_det=cfg["model"]["detections_per_img"],
                                    diagnostics=diagnostics)
            for record, boxes in zip(chunk, outputs):
                for box in boxes:
                    x1,y1,x2,y2 = box["xyxy"]
                    predictions.append(dict(image_id=record["image_id"], category_id=box["label"],
                                            bbox=[x1,y1,x2-x1,y2-y1], score=box["score"]))
            progress.update(min(start+step, len(records)))
    with Progress(f"{split} COCO scoring"):
        result = coco_metrics(cache.ground_truth(split), predictions)
    if diagnostics.get("invalid_geometry", 0):
        logging.getLogger(__name__).warning("%s prediction diagnostics: %s", split, diagnostics)
    result["prediction_diagnostics"] = diagnostics
    result.update(predictions=predictions, split=split, postprocessing=dict(nms=True,
                  policy=PREDICTION_POLICY,
                  score_thresh=cfg["model"]["score_thresh"], nms_thresh=cfg["model"]["nms_thresh"],
                  detections_per_img=cfg["model"]["detections_per_img"]))
    return result
