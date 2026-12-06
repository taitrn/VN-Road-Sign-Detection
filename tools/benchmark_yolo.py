"""Measure steady-state batch-one forward/NMS latency on a fixed non-test image."""
from __future__ import annotations
import argparse
import statistics
import sys
import time
from pathlib import Path
from PIL import Image

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.data.dataset_contract import file_hash
from vn_tsd.pipelines.yolo.model import load_checkpoint
from vn_tsd.pipelines.yolo.predict import letterbox, predict_batch
from vn_tsd.pipelines.yolo.progress import Progress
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
    parser.add_argument("--scope", choices=["inference", "forward"], default="inference")
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iterations < 1 or (args.device == "cpu" and args.precision == "fp16"):
        parser.error("Use nonnegative warmup, positive iterations, and fp32 on CPU")
    import numpy as np
    import torch
    with Progress("Benchmark checkpoint verification"):
        model, metadata = load_checkpoint(args.checkpoint, args.device)
    if args.precision == "fp16":
        model.half()
    cfg = metadata["resolved_config"]["model"]
    with Image.open(args.image) as image:
        canvas = letterbox(image)[0]
    diagnostics = {}
    tensor = torch.from_numpy(np.asarray(canvas).copy()).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(device=args.device, dtype=next(model.parameters()).dtype) / 255
    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()
    def forward():
        if args.scope == "forward":
            head = model.model[-1]
            previous_end2end, previous_xyxy = head.end2end, head.xyxy
            try:
                head.end2end, head.xyxy = False, False
                with torch.inference_mode():
                    return model(tensor)
            finally:
                head.end2end, head.xyxy = previous_end2end, previous_xyxy
        return predict_batch(model, [canvas], conf=cfg["score_thresh"], iou=cfg["nms_thresh"],
                             max_det=cfg["detections_per_img"], diagnostics=diagnostics)
    with Progress("Benchmark warmup", total=args.warmup) as progress:
        for index in range(args.warmup):
            forward()
            progress.update(index + 1)
        synchronize()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    values = []
    with Progress("Benchmark measured iterations", total=args.iterations) as progress:
        for index in range(args.iterations):
            synchronize()
            started = time.perf_counter()
            forward()
            synchronize()
            values.append((time.perf_counter()-started)*1000)
            # Reporting runs outside every measured interval.
            progress.update(index + 1)
    from vn_tsd.pipelines.yolo.refine import HighResolutionRefine
    from vn_tsd.pipelines.yolo.predict import PREDICTION_POLICY
    save_json(dict(checkpoint_sha256=file_hash(args.checkpoint), image_sha256=file_hash(args.image),
                   device=args.device, device_name=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                   precision=args.precision, batch_size=1, image_size=640, warmup=args.warmup,
                   iterations=args.iterations, mean_ms=statistics.mean(values), median_ms=statistics.median(values),
                   p95_ms=float(np.percentile(values, 95)), images_per_second=1000/statistics.mean(values),
                   parameters=sum(p.numel() for p in model.parameters()),
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   refinement_parameters=sum(sum(p.numel() for p in m.branch.parameters()) + m.alpha.numel()
                                             for m in model.modules() if isinstance(m, HighResolutionRefine)),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                   timing_scope=("one-to-many model forward only; resident normalized tensor; excludes NMS and transfer" if args.scope == "forward"
                                 else "RGB tensor construction, transfer, normalization, forward, NMS, CPU box export; excludes model load and letterbox"),
                   prediction_policy=PREDICTION_POLICY, prediction_diagnostics=diagnostics,
                   postprocessing=cfg, initialization=metadata["initialization"]), args.output)
    print(args.output)


if __name__ == "__main__":
    main()
