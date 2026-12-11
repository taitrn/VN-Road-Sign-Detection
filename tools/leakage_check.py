"""Independent leakage check: neighbouring video frames that ended up in different splits.

    python -m tools.leakage_check --data-root data/processed [--runs-dir DIR --runs A B ...]

File names keep the order of the source video, so image k and k+1 are usually consecutive samples. The check counts
evaluation images with a training image within a few file numbers, reports their dHash distance (the criterion used
by the preprocessing), and scores saved test predictions on the images that have no such neighbour.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.utils.io import save_json


def neighbours(split_of: dict[int, str], split: str, others: set[str], window: int) -> set[int]:
    """Numbers of `split` images that have an image of `others` at most `window` numbers away."""
    return {k for k, s in split_of.items() if s == split
            and any(split_of.get(k + d) in others for d in range(-window, window + 1) if d)}


def dhash(path: Path, size: int = 32) -> np.ndarray:
    """1024-bit difference hash of the image without its grey letterbox border."""
    from PIL import Image
    from tools.robustness import content_box
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    y0, y1, x0, x1 = content_box(rgb)
    grey = np.asarray(Image.fromarray(rgb[y0:y1, x0:x1]).convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), int)
    return (grey[:, 1:] > grey[:, :-1]).ravel()


def subset(truth: dict, keep: set[int]) -> dict:
    return dict(truth, images=[i for i in truth["images"] if i["id"] in keep],
                annotations=[a for a in truth["annotations"] if a["image_id"] in keep])


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--output", default="results/leakage_check.json")
    args = p.parse_args(argv)
    from vn_tsd.data.dataset_contract import load_cache
    from vn_tsd.eval.coco_eval import coco_metrics

    cache = load_cache({"data": {"root": args.data_root, "class_table": "configs/classes.csv"}}, splits=("train", "val", "test"))
    path_of, split_of = {}, {}
    for split, records in cache.records.items():
        for record in records:
            if "aug" not in record["path"].stem:
                path_of[int(record["path"].stem)], split_of[int(record["path"].stem)] = record["path"], split
    result = dict(real_images=len(split_of), neighbours={})
    for split, others in (("val", {"train"}), ("test", {"train"}), ("test", {"train", "val"})):
        key = f"{split}_near_{'_or_'.join(sorted(others))}"
        total = sum(s == split for s in split_of.values())
        result["neighbours"][key] = dict(images=total, **{f"within_{w}": len(neighbours(split_of, split, others, w)) for w in (1, 3, 10)})
    pairs = [(k, k + 1) for k in split_of if {split_of[k], split_of.get(k + 1)} == {"train", "test"}]
    hashes = {k: dhash(path_of[k]) for pair in pairs for k in pair}
    distance = sorted((int((hashes[a] != hashes[b]).sum()), a, b) for a, b in pairs)
    values = [d for d, _, _ in distance]
    result["adjacent_train_test_pairs"] = dict(count=len(pairs), dhash_min=min(values), dhash_median=float(np.median(values)),
                                               dhash_max=max(values), closest=[dict(distance=d, images=[a, b]) for d, a, b in distance[:5]])
    truth = cache.ground_truth("test")
    number = {int(Path(i["file_name"]).stem): i["id"] for i in truth["images"]}
    result["isolated"] = {}
    for window in (3, 10):
        near = neighbours(split_of, "test", {"train", "val"}, window)
        keep = {i for k, i in number.items() if k not in near}
        part = subset(truth, keep)
        row = dict(images=len(part["images"]), boxes=len(part["annotations"]), classes=len({a["category_id"] for a in part["annotations"]}), runs={})
        for name in args.runs:
            rows = json.loads((Path(args.runs_dir) / name / "predictions_test.json").read_text(encoding="utf-8"))
            scored = coco_metrics(part, [{k: r[k] for k in ("image_id", "category_id", "bbox", "score")} for r in rows if r["image_id"] in keep])
            row["runs"][name] = {"mAP50-95": scored["metrics"]["mAP50-95"], "AP_small": scored["extended"]["AP_small"]}
        result["isolated"][f"no_neighbour_within_{window}"] = row
    save_json(result, args.output)
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
