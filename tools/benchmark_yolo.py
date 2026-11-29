"""Measure steady-state batch-one forward/NMS latency on a fixed non-test image."""
from __future__ import annotations
import argparse
import statistics
import time
from PIL import Image
from vn_tsd.data.dataset_contract import file_hash
from vn_tsd.pipelines.yolo.model import load_checkpoint
from vn_tsd.pipelines.yolo.predict import letterbox, predict_batch
from vn_tsd.utils.io import save_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iterations < 1 or (args.device == "cpu" and args.precision == "fp16"):
        parser.error("Use nonnegative warmup, positive iterations, and fp32 on CPU")
    import numpy as np
    import torch
    model, metadata = load_checkpoint(args.checkpoint, args.device)
    if args.precision == "fp16":
        model.half()
    cfg = metadata["resolved_config"]["model"]
    with Image.open(args.image) as image:
        canvas = letterbox(image)[0]
    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()
    def forward():
        return predict_batch(model, [canvas], conf=cfg["score_thresh"], iou=cfg["nms_thresh"],
                             max_det=cfg["detections_per_img"])
    for _ in range(args.warmup):
        forward()
    synchronize()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    values = []
    for _ in range(args.iterations):
        synchronize()
        started = time.perf_counter()
        forward()
        synchronize()
        values.append((time.perf_counter()-started)*1000)
    save_json(dict(checkpoint_sha256=file_hash(args.checkpoint), image_sha256=file_hash(args.image),
                   device=args.device, device_name=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                   precision=args.precision, batch_size=1, image_size=640, warmup=args.warmup,
                   iterations=args.iterations, mean_ms=statistics.mean(values), median_ms=statistics.median(values),
                   p95_ms=float(np.percentile(values, 95)), images_per_second=1000/statistics.mean(values),
                   parameters=sum(p.numel() for p in model.parameters()),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                   timing_scope="RGB tensor construction, transfer, normalization, forward, NMS, CPU box export; excludes model load and letterbox",
                   postprocessing=cfg, initialization=metadata["initialization"]), args.output)
    print(args.output)


if __name__ == "__main__":
    main()
