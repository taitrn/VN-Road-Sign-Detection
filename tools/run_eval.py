from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.config.resolve import resolve_config
from vn_tsd.utils.io import load_yaml


def main(argv=None) -> dict[str, Any] | None:
    p = argparse.ArgumentParser(description="Evaluate a detection run")
    p.add_argument("--pipeline", required=True, choices=["faster_rcnn", "yolo26m"])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--split", default=None, help="Dataset split to evaluate (default from config: test)")
    p.add_argument("--checkpoint", default=None, help="Path to checkpoint (default: <run-dir>/checkpoints/checkpoint_best.pt)")
    p.add_argument("--data-root", default=None, help="Override data.root (default from resolved_config)")
    p.add_argument("--config", default=None, help="Pipeline YAML fallback if resolved_config.yaml is absent")
    p.add_argument("--shared", default="configs/shared.yaml")
    p.add_argument("--runtime", default="configs/runtime/local.yaml")
    args = p.parse_args(argv)

    run_dir = Path(args.run_dir)
    if args.pipeline == "faster_rcnn":
        if not run_dir.is_dir():
            raise SystemExit(f"Run directory not found: {run_dir}")

        resolved_path = run_dir / "resolved_config.yaml"
        if resolved_path.is_file():
            cfg = load_yaml(resolved_path)
        else:
            cfg = resolve_config(
                pipeline_yaml=args.config or "configs/pipelines/faster_rcnn.yaml",
                shared_yaml=args.shared,
                runtime_yaml=args.runtime,
            )
        if args.data_root:
            cfg.setdefault("data", {})["root"] = args.data_root

        from vn_tsd.pipelines.faster_rcnn.train import FasterRCNNPipeline

        result = FasterRCNNPipeline(cfg, run_dir).evaluate(
            split=args.split,
            checkpoint_path=args.checkpoint,
            data_root=args.data_root,
        )
        print(
            f"[eval:{result['pipeline']}] split={result['split']} | "
            f"eval_loss={result['eval_loss']:.4f} | "
            f"mAP50-95={result['mAP50-95']:.4f} | "
            f"mAP50={result['mAP50']:.4f} | "
            f"mAP75={result['mAP75']:.4f} | "
            f"AR100={result['AR100']:.4f}"
        )
        print("saved:", run_dir / f"eval_{result['split']}.json")
        return result

    # TODO [Team pipeline YOLO26m + preprocessing online]: if pipeline is yolo26m, load the Ultralytics checkpoint and report mAP.
    print("TODO [Team pipeline YOLO26m + preprocessing online]: eval not implemented for yolo26m.")
    print("pipeline:", args.pipeline)
    print("run_dir:", run_dir)
    return None


if __name__ == "__main__":
    main()
