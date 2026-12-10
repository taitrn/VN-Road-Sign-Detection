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


def _eval_faster_rcnn(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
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
    if args.device:
        cfg.setdefault("runtime_cfg", {})["device"] = args.device

    from vn_tsd.pipelines.faster_rcnn.train import FasterRCNNPipeline

    result = FasterRCNNPipeline(cfg, run_dir).evaluate(
        split=args.split,
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
    )
    values = " | ".join(
        f"{key}={'N/A' if result[key] is None else format(result[key], '.4f')}"
        for key in ("mAP50-95", "mAP50", "mAP75", "AR100")
    )
    small = result["extended"]["AP_small"]
    print(
        f"[eval:{result['pipeline']}] split={result['split']} | eval_loss={result['eval_loss']:.4f} | "
        f"{values} | AP_small={'N/A' if small is None else format(small, '.4f')}"
    )
    print("saved:", run_dir / f"eval_{result['split']}.json")
    return result


def _eval_yolo(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    from vn_tsd.pipelines.yolo.train import YOLOPipeline

    cfg = load_yaml(run_dir / "resolved_config.yaml")
    split = args.split or cfg.get("eval", {}).get("split", "test")
    result = YOLOPipeline(cfg, run_dir).evaluate(split, data_root=args.data_root, device=args.device or "cpu")
    print(result)
    return result


def main(argv=None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="Evaluate a detection run")
    p.add_argument("--pipeline", required=True, choices=["faster_rcnn", "yolo26m"])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--split", choices=["val", "test"], default=None,
                   help="Defaults to eval.split in the saved config (test)")
    p.add_argument("--data-root", default=None, help="Override data.root from the saved config")
    p.add_argument("--device", choices=["cpu", "cuda"], default=None,
                   help="Default: cpu for YOLO, the saved runtime device for Faster R-CNN")
    frcnn = p.add_argument_group("Faster R-CNN only")
    frcnn.add_argument("--checkpoint", default=None, help="Default: <run-dir>/checkpoints/checkpoint_best.pt")
    frcnn.add_argument("--config", default=None, help="Pipeline YAML fallback if resolved_config.yaml is absent")
    frcnn.add_argument("--shared", default="configs/shared.yaml")
    frcnn.add_argument("--runtime", default="configs/runtime/local.yaml")
    args = p.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        p.error(f"Run directory not found: {run_dir}")
    if args.pipeline == "faster_rcnn":
        return _eval_faster_rcnn(args, run_dir)
    if args.checkpoint or args.config:
        p.error("--checkpoint and --config apply to Faster R-CNN only")
    return _eval_yolo(args, run_dir)


if __name__ == "__main__":
    main()
