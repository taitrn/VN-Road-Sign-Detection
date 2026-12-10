from __future__ import annotations
import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Evaluate a detection run")
    p.add_argument("--pipeline", required=True, choices=["faster_rcnn", "yolo26m"])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--split", choices=["val", "test"], default=None,
                   help="Defaults to eval.split in the saved config (test)")
    p.add_argument("--data-root", default=None)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args(argv)
    if args.pipeline != "yolo26m":
        p.error("Faster R-CNN evaluation is not implemented by this pipeline")
    from vn_tsd.pipelines.yolo.train import YOLOPipeline
    from vn_tsd.utils.io import load_yaml
    run_dir = Path(args.run_dir)
    cfg = load_yaml(run_dir / "resolved_config.yaml")
    split = args.split or cfg.get("eval", {}).get("split", "test")
    print(YOLOPipeline(cfg, run_dir).evaluate(split, data_root=args.data_root, device=args.device))

if __name__ == "__main__":
    main()
