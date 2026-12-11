"""Evaluate saved YOLO26m checkpoints on synthetically degraded copies of a split (no training).

    python -m tools.robustness --data-root data/processed --runs-dir outputs/yolo26m \
        --runs yolo_baseline_on_s123 yolo_refine_on_s123 --device cuda --output results/robustness.json

The processed test split has almost no dark (8 of 371) or blurry (0) images, so degradations are simulated. Conditions
and severities below were fixed and committed before any of these scores were computed. Only image content is
changed; the grey letterbox border, boxes and labels stay as they are.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.utils.io import save_json

CONDITIONS = {
    "clean": (None, 0.0),
    "blur_mild": ("blur", 1.0), "blur_strong": ("blur", 2.0),          # Gaussian sigma, px
    "dark_mild": ("dark", 0.5), "dark_strong": ("dark", 0.25),         # brightness factor
    "noise_mild": ("noise", 10.0), "noise_strong": ("noise", 25.0),    # Gaussian sigma, 8-bit levels
    "lowres_mild": ("lowres", 1.5), "lowres_strong": ("lowres", 2.0),  # down- then upsampling factor
}


def content_box(image: np.ndarray) -> tuple[int, int, int, int]:
    """Bounds (y0, y1, x0, x1) of the image inside its constant 114-grey letterbox border."""
    inside = np.abs(image.astype(int) - 114).max(axis=2) > 8
    rows, cols = np.where(inside.mean(axis=1) > 0.05)[0], np.where(inside.mean(axis=0) > 0.05)[0]
    if not len(rows) or not len(cols):
        return 0, image.shape[0], 0, image.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def degrade(image: np.ndarray, kind: str | None, level: float, seed: int) -> np.ndarray:
    from PIL import Image, ImageFilter
    if kind is None:
        return image
    y0, y1, x0, x1 = content_box(image)
    part = image[y0:y1, x0:x1]
    if kind == "blur":
        part = np.asarray(Image.fromarray(part).filter(ImageFilter.GaussianBlur(level)))
    elif kind == "dark":
        part = np.round(part * level).astype(np.uint8)
    elif kind == "noise":
        noise = np.random.default_rng(seed).normal(0, level, part.shape)
        part = np.clip(np.round(part + noise), 0, 255).astype(np.uint8)
    elif kind == "lowres":
        size = (part.shape[1], part.shape[0])
        small = Image.fromarray(part).resize((round(size[0] / level), round(size[1] / level)), Image.Resampling.BILINEAR)
        part = np.asarray(small.resize(size, Image.Resampling.BILINEAR))
    else:
        raise ValueError(f"Unknown degradation: {kind}")
    out = image.copy()
    out[y0:y1, x0:x1] = part
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--output", default="results/robustness.json")
    args = p.parse_args(argv)

    from PIL import Image
    from vn_tsd.data.dataset_contract import file_hash, load_cache
    from vn_tsd.eval.coco_eval import coco_metrics
    from vn_tsd.pipelines.yolo.model import load_checkpoint
    from vn_tsd.pipelines.yolo.predict import predict_batch

    cache = load_cache({"data": {"root": args.data_root, "class_table": "configs/classes.csv"}}, splits=(args.split,))
    truth, records = cache.ground_truth(args.split), cache.records[args.split]
    offset = min(c["id"] for c in truth["categories"])
    images = []
    for record in records:
        with Image.open(record["path"]) as image:
            images.append(np.asarray(image.convert("RGB")))
    result = dict(split=args.split, split_sha256=cache.identity["splits"][args.split]["sha256"],
                  conditions={k: dict(kind=v[0], level=v[1]) for k, v in CONDITIONS.items()}, runs={})
    for name in args.runs:
        path = Path(args.runs_dir) / name / "checkpoints/checkpoint_best.pt"
        model, _ = load_checkpoint(path, device=args.device)
        scores = {}
        for condition, (kind, level) in CONDITIONS.items():
            rows = []
            for start in range(0, len(images), args.batch_size):
                batch = [Image.fromarray(degrade(images[i], kind, level, seed=i))
                         for i in range(start, min(start + args.batch_size, len(images)))]
                for record, boxes in zip(records[start:], predict_batch(model, batch)):
                    for box in boxes:
                        x1, y1, x2, y2 = box["xyxy"]
                        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, 640), min(y2, 640)
                        if x2 > x1 and y2 > y1:
                            rows.append(dict(image_id=record["image_id"], category_id=box["label"] + offset,
                                             bbox=[x1, y1, x2 - x1, y2 - y1], score=box["score"]))
            scored = coco_metrics(truth, rows)
            scores[condition] = {**scored["metrics"], "AP_small": scored["extended"]["AP_small"]}
            print("ROBUST", name, condition, {k: round(v, 4) for k, v in scores[condition].items()}, flush=True)
        result["runs"][name] = dict(checkpoint_sha256=file_hash(path), scores=scores)
        save_json(result, args.output)
    return result


if __name__ == "__main__":
    main()
