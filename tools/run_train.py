"""Shared train entry. Not owned by one team.

Team pipeline YOLO26m + preprocessing online fills YOLOPipeline.fit. Team pipeline Faster R-CNN + preprocessing online fills FasterRCNNPipeline.fit.
This file only resolves config and the --online / --no-online switch.
"""
from __future__ import annotations
import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.config.resolve import resolve_config
from vn_tsd.runtime.run_dir import make_run_dir, with_run_hash
from vn_tsd.utils.io import load_yaml
from vn_tsd.utils.seed import set_seed


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for key, value in b.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Train one detection pipeline")
    p.add_argument("--pipeline", required=True, choices=["faster_rcnn", "yolo26m"])
    p.add_argument("--config", default=None)
    p.add_argument("--shared", default="configs/shared.yaml")
    p.add_argument("--runtime", default="configs/runtime/local.yaml")
    p.add_argument("--run-name", default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--overrides", default=None, help="YAML merged after the pipeline config. CLI flags win.")
    p.add_argument("--online", action="store_true", help="Force online_preprocess.enabled=true")
    p.add_argument("--no-online", action="store_true", help="Force online_preprocess.enabled=false")
    args = p.parse_args(argv)

    overrides: dict[str, Any] = load_yaml(args.overrides) if args.overrides else {}
    cli: dict[str, Any] = {}
    if args.data_root:
        cli.setdefault("data", {})["root"] = args.data_root
    if args.online and args.no_online:
        p.error("use only one of --online / --no-online")
    if args.online:
        cli.setdefault("online_preprocess", {})["enabled"] = True
    if args.no_online:
        cli.setdefault("online_preprocess", {})["enabled"] = False
    overrides = _merge(overrides, cli)

    pipe_yaml = args.config or f"configs/pipelines/{args.pipeline}.yaml"
    cfg = resolve_config(
        pipeline_yaml=pipe_yaml,
        shared_yaml=args.shared,
        runtime_yaml=args.runtime,
        overrides=overrides or None,
    )
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not args.run_dir:
        p.error("torchrun requires --run-dir shared by every rank")
    base_name = args.run_name
    if base_name is None:
        variant = "_refine" if cfg.get("model", {}).get("refine", {}).get("enabled") else ""
        online = "_online" if cfg.get("online_preprocess", {}).get("enabled") else ""
        base_name = f"{args.pipeline}{variant}_s{cfg['seed']}_ep{cfg['train']['epochs']}_bs{cfg['train']['batch_size']}{online}"
    if world > 1:
        launch_id = os.environ.get("TORCHELASTIC_RUN_ID")
        if not launch_id:
            p.error("Distributed naming requires TORCHELASTIC_RUN_ID (launch with torchrun)")
        run_name = f"{base_name}_{hashlib.sha256(launch_id.encode()).hexdigest()[:8]}"
    else:
        run_name = with_run_hash(base_name)
    cfg.setdefault("train", {})["run_name"] = run_name
    set_seed(int(cfg.get("seed", 42)))
    if args.run_dir:
        run_dir = Path(args.run_dir)
        for sub in ("logs", "figures", "checkpoints"):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)
    else:
        run_dir = make_run_dir(cfg.get("outputs", {}).get("root", "outputs"), args.pipeline, run_name)

    if args.pipeline == "faster_rcnn":
        from vn_tsd.pipelines.faster_rcnn.train import FasterRCNNPipeline as P
    else:
        from vn_tsd.pipelines.yolo.train import YOLOPipeline as P
    metrics = P(cfg, run_dir).fit()
    if int(os.environ.get("RANK", "0")) == 0:
        print("run_dir:", run_dir)
        print("metrics:", metrics)

if __name__ == "__main__":
    main()
