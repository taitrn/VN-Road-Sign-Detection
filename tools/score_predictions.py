"""Score saved COCO-format predictions with the shared evaluator (no model, no GPU).

    python -m tools.score_predictions --data-root data/processed --predictions RUN/predictions_test.json

Used to add AP_small to the reused CO3057 runs, which logged only the four main metrics.
Image IDs are 1-based positions in the sorted split, as in vn_tsd/data/dataset_contract.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.data.dataset_contract import file_hash, load_cache
from vn_tsd.eval.coco_eval import coco_metrics
from vn_tsd.utils.io import save_json


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--class-table", default="configs/classes.csv")
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)
    cache = load_cache({"data": {"root": args.data_root, "class_table": args.class_table}}, splits=(args.split,))
    rows = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    predictions = [{key: row[key] for key in ("image_id", "category_id", "bbox", "score")} for row in rows]
    result = coco_metrics(cache.ground_truth(args.split), predictions)
    result.update(split=args.split, split_sha256=cache.identity["splits"][args.split]["sha256"],
                  predictions_sha256=file_hash(args.predictions), detections=len(predictions))
    print(result["metrics"], {"AP_small": result["extended"]["AP_small"]})
    if args.output:
        save_json(result, args.output)
    return result


if __name__ == "__main__":
    main()
