"""COCO export from a real model using the common cache/image ID contract."""
from __future__ import annotations

from PIL import Image
import logging
import math
import time

from vn_tsd.eval.coco_eval import coco_metrics
from vn_tsd.pipelines.yolo.progress import Progress


def prediction_metadata(cfg):
    from vn_tsd.pipelines.yolo.predict import PREDICTION_POLICY
    return dict(nms=True, policy=PREDICTION_POLICY,
                score_thresh=cfg["model"]["score_thresh"], nms_thresh=cfg["model"]["nms_thresh"],
                detections_per_img=cfg["model"]["detections_per_img"])


def score_shards(cache, split, cfg, local, context=None):
    """Gather complete, unpadded image shards; only rank zero runs COCOeval."""
    shards = [local]
    if context is not None and context.world > 1:
        import torch.distributed as dist
        shards = [None] * context.world if context.main else None
        dist.gather_object(local, shards, dst=0)

    def score():
        ids = [i for shard in shards for i in shard["image_ids"]]
        expected = [r["image_id"] for r in cache.records[split]]
        if len(ids) != len(set(ids)) or sorted(ids) != sorted(expected):
            raise ValueError("Evaluation image coverage mismatch (duplicate, padded or missing IDs)")
        # Stable image ordering preserves detection order for equal-confidence COCO ties.
        predictions = sorted([row for shard in shards for row in shard["predictions"]], key=lambda row: row["image_id"])
        diagnostics = dict(images=len(ids), invalid_geometry=sum(s["diagnostics"].get("invalid_geometry", 0) for s in shards))
        diagnostics["policy"] = prediction_metadata(cfg)["policy"]
        examples = []
        for shard in shards:
            for example in shard["diagnostics"].get("invalid_geometry_examples", []):
                example = dict(example)
                example["image_id"] = shard["image_ids"][example.pop("image_index")]
                examples.append(example)
        if examples:
            diagnostics["invalid_geometry_examples"] = examples[:3]
        started = time.perf_counter()
        with Progress(f"{split} COCO scoring"):
            result = coco_metrics(cache.ground_truth(split), predictions)
        result.update(predictions=predictions, split=split, prediction_diagnostics=diagnostics,
                      postprocessing=prediction_metadata(cfg),
                      timing=dict(scoring_seconds=time.perf_counter()-started,
                                  inference_wall_seconds_max=max(s.get("seconds", 0.0) for s in shards),
                                  world_size=len(shards), rank_stages=[s.get("stages", {}) for s in shards]))
        return result

    if context is None:
        return score()
    result = context.phase(lambda: score() if context.main else None)
    summary = context.main_call(lambda: {key: value for key, value in result.items() if key != "predictions"})
    return result if context.main else summary


def assert_parity(reference, candidate, *, bbox_atol=2e-3, score_atol=5e-5, metric_atol=1e-6):
    """Fail before checkpoint selection if either predictions or COCO metrics drift."""
    import numpy as np
    left, right = reference["predictions"], candidate["predictions"]
    if len(left) != len(right):
        raise ValueError(f"Prediction parity failed: detection count ({len(left)} vs {len(right)})")
    for a, b in zip(left, right):
        if (a["image_id"], a["category_id"]) != (b["image_id"], b["category_id"]):
            raise ValueError("Prediction parity failed: image/class/order")
        bbox_diff = float(np.max(np.abs(np.asarray(a["bbox"], dtype=np.float64) - np.asarray(b["bbox"], dtype=np.float64))))
        score_diff = abs(float(a["score"]) - float(b["score"]))
        if bbox_diff > bbox_atol or score_diff > score_atol:
            raise ValueError(
                f"Prediction parity failed: coordinates/scores "
                f"(image_id={a['image_id']} cat={a['category_id']} bbox_diff={bbox_diff:.3e} score_diff={score_diff:.3e})"
            )
    for section in ("metrics", "extended"):
        for key, a in reference[section].items():
            b = candidate[section][key]
            if (a is None) != (b is None) or (a is not None and not math.isclose(a, b, rel_tol=0, abs_tol=metric_atol)):
                raise ValueError(f"Metric parity failed: {section}.{key} ({a} vs {b})")


def evaluate_model(model, cache, split, cfg, context=None, *, reference=False, per_rank_batch_size=None):
    import torch
    from vn_tsd.pipelines.yolo.predict import predict_batch, predict_tensor
    from vn_tsd.pipelines.yolo.performance import settings, StageTimer
    from vn_tsd.pipelines.yolo.loading import EvaluationImages
    performance = settings(cfg)
    distributed = context is not None and context.world > 1 and performance["distributed_eval"] and not reference
    world = context.world if distributed else 1
    rank = context.rank if distributed else 0
    records = cache.records[split][rank::world]
    if per_rank_batch_size is not None:
        if isinstance(per_rank_batch_size, bool) or not isinstance(per_rank_batch_size, int) or per_rank_batch_size < 1:
            raise ValueError("per_rank_batch_size must be a positive integer")
        step = per_rank_batch_size
    else:
        step = int(cfg["eval"]["batch_size"])
        if step % world:
            raise ValueError("Global evaluation batch must divide WORLD_SIZE")
        step //= world
    diagnostics = {}
    started = time.perf_counter()
    timer = StageTimer(performance["profile"], next(model.parameters()).device)

    def infer():
        predictions, image_ids = [], []
        if reference:
            def batches():
                for start in range(0, len(records), step):
                    chunk = records[start:start+step]
                    images = []
                    for record in chunk:
                        with Image.open(record["path"]) as image:
                            images.append(image.convert("RGB"))
                    yield [r["image_id"] for r in chunk], images
            iterator = iter(batches())
        else:
            runtime = cfg.get("runtime_cfg", {})
            loader = torch.utils.data.DataLoader(
                EvaluationImages(records, performance["ram_cache_mb"]), batch_size=step,
                num_workers=runtime.get("num_workers", 0),
                pin_memory=timer.device.type == "cuda" and runtime.get("pin_memory", True),
                generator=torch.Generator().manual_seed(0))
            iterator = iter(loader)
        with Progress(f"{split} prediction images rank={rank}", total=len(records), estimate=True,
                      enabled=context is None or context.main) as progress:
            while True:
                with timer.measure("load_wait"):
                    item = next(iterator, None)
                if item is None:
                    break
                ids, images = item
                policy = dict(conf=cfg["model"]["score_thresh"], iou=cfg["model"]["nms_thresh"],
                              max_det=cfg["model"]["detections_per_img"], diagnostics=diagnostics,
                              grouped_nms=False if reference else performance["grouped_nms"])
                if reference:
                    outputs = predict_batch(model, images, **policy)
                else:
                    with timer.measure("transfer_normalize"):
                        batch = images.permute(0, 3, 1, 2).to(
                            device=timer.device, dtype=next(model.parameters()).dtype,
                            non_blocking=timer.device.type == "cuda") / 255
                    with timer.measure("forward_nms_export"):
                        outputs = predict_tensor(model, batch, **policy)
                    ids = ids.tolist()
                image_ids.extend(ids)
                for image_id, boxes in zip(ids, outputs):
                    for box in boxes:
                        x1, y1, x2, y2 = box["xyxy"]
                        predictions.append(dict(image_id=image_id, category_id=box["label"],
                                                bbox=[x1, y1, x2-x1, y2-y1], score=box["score"]))
                progress.update(len(image_ids))
        return dict(predictions=predictions, image_ids=image_ids, diagnostics=diagnostics,
                    seconds=time.perf_counter()-started, stages=timer.report())

    local = context.phase(infer) if distributed else infer()
    if diagnostics.get("invalid_geometry", 0):
        logging.getLogger(__name__).warning("%s prediction diagnostics: %s", split, diagnostics)
    return score_shards(cache, split, cfg, local, context if distributed else None)
