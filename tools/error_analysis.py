"""Error analysis of saved test predictions: recall by size, confusions, per-class AP, example images.

    python -m tools.error_analysis --data-root data/processed --runs-dir DIR \
        --runs yolo_baseline_on_s123 yolo_refine_on_s123 [--figure report/generated/examples.pdf]

DIR/<run>/predictions_test.json holds COCO-format predictions. No model or GPU is needed. Detections are kept
at score >= 0.25 and matched to ground truth at IoU >= 0.5, ignoring the class, highest score first.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.data.dataset_contract import file_hash, load_cache
from vn_tsd.eval.coco_eval import coco_metrics
from vn_tsd.utils.io import save_json

SIZES = (("<16^2", 0, 256), ("16^2-32^2", 256, 1024), (">=32^2", 1024, float("inf")))


def iou(a, b) -> float:
    """IoU of two xywh boxes."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def match(truth: list[dict], found: list[dict], threshold: float = 0.5):
    """Greedy one-to-one, class-agnostic matching. Returns (pairs, missed, unmatched detections)."""
    free, pairs, extra = list(truth), [], []
    for det in sorted(found, key=lambda d: -d["score"]):
        best = max(free, key=lambda t: iou(t["bbox"], det["bbox"]), default=None)
        if best is not None and iou(best["bbox"], det["bbox"]) >= threshold:
            pairs.append((best, det))
            free.remove(best)
        else:
            extra.append(det)
    return pairs, free, extra


def size_of(box: dict) -> str:
    return next(name for name, lo, hi in SIZES if lo <= box["area"] < hi)


def analyse(truth: dict, predictions: list[dict], codes: dict[int, str], min_score: float = 0.25) -> dict:
    by_gt, by_det = defaultdict(list), defaultdict(list)
    for a in truth["annotations"]:
        by_gt[a["image_id"]].append(a)
    for d in predictions:
        if d["score"] >= min_score:
            by_det[d["image_id"]].append(d)
    sizes = {name: Counter() for name, _, _ in SIZES}
    confused, background, clean = Counter(), 0, 0
    for image in truth["images"]:
        pairs, missed, extra = match(by_gt[image["id"]], by_det[image["id"]])
        background += len(extra)
        wrong = 0
        for gt, det in pairs:
            same = gt["category_id"] == det["category_id"]
            sizes[size_of(gt)]["correct" if same else "wrong_class"] += 1
            if not same:
                wrong += 1
                confused[(codes[gt["category_id"]], codes[det["category_id"]])] += 1
        for gt in missed:
            sizes[size_of(gt)]["missed"] += 1
        clean += not (missed or extra or wrong)
    return dict(min_score=min_score, by_size={k: {o: v[o] for o in ("correct", "wrong_class", "missed")} for k, v in sizes.items()},
                false_positives=background, images_without_error=clean, images=len(truth["images"]),
                confusions=[dict(true=t, predicted=p, count=n) for (t, p), n in confused.most_common(12)])


def example_figure(cache, truth, predictions, codes, names, path: Path) -> None:
    """Crops around the signs of chosen test images: ground truth in green, prediction in orange/red."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    records = {image["id"]: record for image, record in zip(truth["images"], cache.records["test"])}
    stem = {Path(record["path"]).stem: key for key, record in records.items()}
    fig, axes = plt.subplots(1, len(names), figsize=(6.6, 6.6 / len(names) + 0.35))
    for ax, (name, title) in zip(axes, names):
        key = stem[name]
        gt = [a for a in truth["annotations"] if a["image_id"] == key]
        det = [d for d in predictions if d["image_id"] == key and d["score"] >= 0.25]
        pairs, missed, extra = match(gt, det)
        boxes = [b["bbox"] for b in gt + det]
        cx = (min(b[0] for b in boxes) + max(b[0] + b[2] for b in boxes)) / 2
        cy = (min(b[1] for b in boxes) + max(b[1] + b[3] for b in boxes)) / 2
        half = max(max(b[0] + b[2] for b in boxes) - min(b[0] for b in boxes),
                   max(b[1] + b[3] for b in boxes) - min(b[1] for b in boxes), 90) * 0.65
        with Image.open(records[key]["path"]) as image:
            ax.imshow(image.convert("RGB"), interpolation="bicubic")
            width, height = image.size
        half = min(half, width / 2, height / 2)  # square window, shifted to stay inside the image
        cx, cy = min(max(cx, half), width - half), min(max(cy, half), height - half)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy + half, cy - half)

        def draw(box, color, text, below=False):
            x, y, w, h = box
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=1.3))
            left = x + w / 2 < cx + half * 0.15
            ax.text(x if left else x + w, y + h + 2 if below else y - 2, text, fontsize=5.5, color="white",
                    ha="left" if left else "right", va="top" if below else "bottom",
                    bbox=dict(fc=color, ec="none", pad=0.6), clip_on=True)
        for a, d in pairs:
            good = a["category_id"] == d["category_id"]
            draw(d["bbox"], "#1c8a3c" if good else "#d06a00", codes[d["category_id"]] + ("" if good else f" (true {codes[a['category_id']]})"))
        for a in missed:
            draw(a["bbox"], "#c41e3a", "missed " + codes[a["category_id"]], below=True)
        for d in extra:
            draw(d["bbox"], "#7b3fa0", "false " + codes[d["category_id"]], below=True)
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--output", default="results/error_analysis.json")
    p.add_argument("--figure", default=None)
    p.add_argument("--figure-run", default=None, help="Run drawn in the figure (default: the first)")
    p.add_argument("--images", nargs="+", default=(), metavar="STEM=TITLE")
    args = p.parse_args(argv)
    cache = load_cache({"data": {"root": args.data_root, "class_table": "configs/classes.csv"}}, splits=("test",))
    truth = cache.ground_truth("test")
    with open(repo_root / "configs/classes.csv", encoding="utf-8", newline="") as stream:
        by_id = {int(row["class_id"]): row["sign_code"] for row in csv.DictReader(stream)}
    offset = min(c["id"] for c in truth["categories"])
    codes = {c["id"]: by_id[c["id"] - offset] for c in truth["categories"]}
    result = dict(split_sha256=cache.identity["splits"]["test"]["sha256"], runs={})
    for name in args.runs:
        path = Path(args.runs_dir) / name / "predictions_test.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        scored = coco_metrics(truth, [{k: r[k] for k in ("image_id", "category_id", "bbox", "score")} for r in rows])
        run = analyse(truth, rows, codes)
        run.update(predictions_sha256=file_hash(path), metrics=scored["metrics"], AP_small=scored["extended"]["AP_small"],
                   per_class=[dict(code=codes[c["class_id"]], ap=c["ap"], boxes=c["n_gt"]) for c in scored["per_class"]])
        result["runs"][name] = run
        print(name, scored["metrics"], run["by_size"], "FP", run["false_positives"], "clean", run["images_without_error"])
    save_json(result, args.output)
    if args.figure:
        rows = json.loads((Path(args.runs_dir) / (args.figure_run or args.runs[0]) / "predictions_test.json").read_text(encoding="utf-8"))
        example_figure(cache, truth, rows, codes, [tuple(i.split("=", 1)) for i in args.images], Path(args.figure))
    return result


if __name__ == "__main__":
    main()
