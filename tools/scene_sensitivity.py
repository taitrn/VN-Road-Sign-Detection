"""How much the results depend on single test scenes, and how the two splits compare on their common classes.

    python -m tools.scene_sensitivity --data-root data/processed_scene --runs-dir DIR

DIR/<run>/predictions_test.json holds the saved test predictions. Each test scene is left out once and the paired effect
of refinement is recomputed on the remaining scenes. No model or GPU is needed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from tools.scene_split import read_split
from vn_tsd.data.dataset_contract import load_cache
from vn_tsd.eval.coco_eval import coco_metrics
from vn_tsd.utils.io import save_json

SEEDS = (42, 7, 21, 123, 2026)


def without(truth: dict, rows: list[dict], images: set) -> tuple[dict, list[dict]]:
    return ({**truth, "images": [i for i in truth["images"] if i["id"] not in images],
             "annotations": [a for a in truth["annotations"] if a["image_id"] not in images]},
            [r for r in rows if r["image_id"] not in images])


def common_classes(hashed: dict, scene: dict, arm: str) -> dict:
    """Mean AP over the classes that both test splits contain."""
    def per_class(report):
        runs = [v for k, v in report["runs"].items() if f"_{arm}_on_" in k]
        return {c["code"]: statistics.mean(next(x["ap"] for x in r["per_class"] if x["code"] == c["code"]) for r in runs)
                for c in runs[0]["per_class"]}
    old, new = per_class(hashed), per_class(scene)
    both = sorted(set(old) & set(new))
    return dict(classes=len(both), hash_split=statistics.mean(old[c] for c in both), scene_split=statistics.mean(new[c] for c in both))


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--split-file", type=Path, default=Path("configs/splits/scene_split.csv"))
    p.add_argument("--output", type=Path, default=Path("results/scene/scene_sensitivity.json"))
    args = p.parse_args(argv)
    cache = load_cache({"data": {"root": args.data_root, "class_table": "configs/classes.csv"}}, splits=("test",))
    truth, plan = cache.ground_truth("test"), read_split(args.split_file)
    scenes: dict = {}
    for image, record in zip(truth["images"], cache.records["test"]):
        scenes.setdefault(str(plan[Path(record["path"]).stem][0]), set()).add(image["id"])
    rows = {(arm, seed): [{k: r[k] for k in ("image_id", "category_id", "bbox", "score")} for r in json.loads(
        (args.runs_dir / f"yolo_{arm}_on_s{seed}" / "predictions_test.json").read_text(encoding="utf-8"))]
        for arm in ("baseline", "refine") for seed in SEEDS}
    effects, baseline = {}, {}
    for name, images in {"none": set(), **scenes}.items():
        scored = {key: coco_metrics(*without(truth, value, images)) for key, value in rows.items()}
        ap = {key: (v["metrics"]["mAP50-95"], v["extended"]["AP_small"]) for key, v in scored.items()}
        gaps = [[ap["refine", s][m] - ap["baseline", s][m] for s in SEEDS] for m in (0, 1)]
        effects[name] = {"images": len(images), "mAP50-95": statistics.mean(gaps[0]), "AP_small": statistics.mean(gaps[1])}
        baseline[name] = {"mAP50-95": statistics.mean(ap["baseline", s][0] for s in SEEDS), "AP_small": statistics.mean(ap["baseline", s][1] for s in SEEDS)}
        print(name, len(images), {k: round(100 * v, 1) for k, v in effects[name].items() if k != "images"}, {k: round(100 * v, 1) for k, v in baseline[name].items()})
    old, new = (json.loads(Path(f).read_text(encoding="utf-8")) for f in ("results/error_analysis.json", "results/scene/error_analysis.json"))
    result = dict(note="Key = scene left out of the test set ('none' = full test set); values are fractions.", paired_refinement_effect=effects,
                  baseline=baseline, common_classes={arm: common_classes(old, new, arm) for arm in ("baseline", "refine")})
    save_json(result, args.output)
    print(result["common_classes"])
    return result


if __name__ == "__main__":
    main()
