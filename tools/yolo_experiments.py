"""Inspect YOLO attempts, recover post-training artifacts, or summarize validation ablations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.pipelines.yolo.experiments import discover_runs, factorial_summary, recover_run
from vn_tsd.utils.io import save_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("discover", "recover", "summarize"))
    parser.add_argument("--root", default="outputs/yolo26m")
    parser.add_argument("--run-dir")
    parser.add_argument("--data-root")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--metric", default="mAP50-95", choices=("mAP50-95", "mAP50", "mAP75", "AR100", "AP_small", "AR100_small"))
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if args.action == "recover":
        if not args.run_dir:
            parser.error("recover requires --run-dir")
        result = recover_run(args.run_dir, data_root=args.data_root, device=args.device)
    else:
        result = discover_runs(args.root)
        if args.action == "summarize":
            result = factorial_summary(result, metric=args.metric)
    if args.output:
        save_json(result, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
