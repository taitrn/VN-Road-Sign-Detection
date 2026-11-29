"""Executable YOLO experiments with read-only data and validation selection."""
from __future__ import annotations

import copy
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

from vn_tsd.data.dataset_contract import content_hash, file_hash, load_cache, stage_training_cache
from vn_tsd.data.preprocess_online import resolve_online_preprocess
from vn_tsd.pipelines.base import BasePipeline
from vn_tsd.pipelines.yolo.config import validate_config
from vn_tsd.utils.io import save_json, save_yaml


def training_arguments(cfg, data_yaml, run_dir, world):
    train, runtime = cfg["train"], cfg.get("runtime_cfg", {})
    flags = resolve_online_preprocess(cfg)
    if train["batch_size"] % world or cfg["eval"]["batch_size"] % world:
        raise ValueError("Global training/evaluation batches must divide WORLD_SIZE")
    device = "cpu" if runtime.get("device", "cuda") == "cpu" else ",".join(map(str, range(world)))
    return dict(model="yolo26m.yaml", data=str(data_yaml), project=str(run_dir), name="native",
                exist_ok=True, device=device, workers=runtime.get("num_workers", 0),
                imgsz=640, batch=train["batch_size"], epochs=train["epochs"],
                patience=train["early_stopping_patience"], optimizer="AdamW", lr0=train["lr0"],
                lrf=train["lrf"], momentum=train["momentum"], weight_decay=train["weight_decay"],
                warmup_epochs=train["warmup_epochs"], warmup_bias_lr=0.0, cos_lr=train["cos_lr"],
                nbs=train["batch_size"], amp=train["amp"] and device != "cpu", freeze=0, cls_pw=0.0,
                pretrained=cfg["model"]["pretrained"],
                seed=cfg["seed"], deterministic=True, resume=False, val=True, save=True,
                plots=False, save_json=False, cache=False, rect=False, multi_scale=False,
                mosaic=1.0 if flags["mosaic"] else 0.0, mixup=0.1 if flags["mixup"] else 0.0,
                close_mosaic=train["close_mosaic"], degrees=0.0, translate=flags["jitter"],
                scale=flags["jitter"], shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0,
                hsv_h=0.015 if flags["color_jitter"] else 0.0,
                hsv_s=0.7 if flags["color_jitter"] else 0.0,
                hsv_v=0.4 if flags["color_jitter"] else 0.0,
                copy_paste=0.0, cutmix=0.0, bgr=0.0, conf=cfg["model"]["score_thresh"],
                iou=cfg["model"]["nms_thresh"], max_det=cfg["model"]["detections_per_img"])


def provenance(cfg):
    root = Path(__file__).resolve().parents[3]
    source_hashes = {p.relative_to(root).as_posix(): file_hash(p)
                     for folder in ("vn_tsd", "tools", "configs")
                     for p in sorted((root / folder).rglob("*"))
                     if p.is_file() and p.suffix in (".py", ".yaml", ".csv")}
    def git(*args):
        result = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), *args],
                                capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else "unavailable"
    return dict(python=platform.python_version(),
                versions={name: importlib.metadata.version(name) for name in ("torch", "torchvision", "ultralytics", "pycocotools")},
                git_commit=git("rev-parse", "HEAD"), git_status=git("status", "--porcelain"),
                config_sha256=content_hash(cfg), local_rank=os.environ.get("LOCAL_RANK"),
                source_sha256=content_hash(source_hashes), source_files=source_hashes,
                world_size=int(os.environ.get("WORLD_SIZE", "1")))


class YOLOPipeline(BasePipeline):
    name = "yolo26m"

    def fit(self) -> dict[str, Any]:
        self.cfg = validate_config(self.cfg)
        self.run_dir = Path(self.run_dir).resolve()
        os.environ.setdefault("YOLO_CONFIG_DIR", str(self.run_dir / ".framework"))
        from vn_tsd.pipelines.yolo.distributed import Context
        from vn_tsd.pipelines.yolo.tracking import Tracking
        from vn_tsd.pipelines.yolo.model import build_yolo26m
        context = Context(self.cfg.get("runtime_cfg", {}))
        tracking = Tracking(self.cfg, self.run_dir, context.main)
        success = False
        started = False
        try:
            def prepare():
                nonlocal started
                self.run_dir.mkdir(parents=True, exist_ok=True)
                if any((self.run_dir / name).exists() for name in ("resolved_config.yaml", "metrics.json", "native", ".dataset")):
                    raise FileExistsError("Use a fresh run directory; existing results will not be overwritten")
                save_yaml(self.cfg, self.run_dir / "resolved_config.yaml")
                started = True
            context.main_call(prepare)
            cache = context.phase(lambda: load_cache(self.cfg))
            def stage():
                save_json(cache.identity, self.run_dir / "dataset_identity.json")
                save_json(provenance(self.cfg), self.run_dir / "provenance.json")
                return str(stage_training_cache(cache, self.run_dir / ".dataset"))
            data_yaml = context.main_call(stage)
            context.main_call(tracking.start)
            from ultralytics import settings
            settings.update({key: False for key in ("sync", "wandb", "clearml", "comet", "dvc",
                                                     "mlflow", "raytune", "tensorboard")})
            from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
            # Load/download errors must be synchronized before the native constructor
            # enters its own distributed dataset barriers.
            # A shared publisher file is downloaded by rank zero before other ranks open it.
            publisher = context.phase(lambda: build_yolo26m(self.cfg) if context.main else None)
            builder = context.phase(lambda: publisher if context.main else build_yolo26m(self.cfg))
            def setup():
                args = training_arguments(self.cfg, data_yaml, self.run_dir, context.world)
                trainer = KhoaDetectionTrainer(experiment_cfg=self.cfg, cache=cache, context=context,
                                               run_dir=self.run_dir, tracking=tracking, overrides=args)
                trainer.model = trainer.get_model(cfg=builder.model.yaml,
                                                 weights=builder.model if self.cfg["model"]["pretrained"] else None,
                                                 verbose=context.main)
                if context.main:
                    record = dict(arguments=args, online=resolve_online_preprocess(self.cfg),
                                  normalization="RGB uint8 / 255 exactly once; mandatory for all experiments",
                                  global_batch=self.cfg["train"]["batch_size"], accumulation=1,
                                  trainable_parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad))
                    weights = Path(self.cfg.get("runtime_cfg", {}).get("yolo_pretrained") or self.cfg["model"]["weights"])
                    record["initialization_sha256"] = file_hash(weights) if weights.is_file() else None
                    save_json(record, self.run_dir / "effective_config.json")
                return trainer
            # Native setup/training owns internal collectives; let torchrun supervise
            # a hard failure rather than catching it inside an unmatched collective.
            trainer = setup()
            trainer.train()
            def finalize():
                checkpoint = self.run_dir / "checkpoints/checkpoint_best.pt"
                result = self.evaluate(split="val", data_root=cache.root)
                metrics = dict(status="finalizing", pipeline=self.name, primary_metric="mAP50-95",
                               best_epoch=trainer.best_epoch, val=result["metrics"], extended=result["extended"],
                               checkpoint_sha256=file_hash(checkpoint),
                               initialization="publisher-pretrained" if self.cfg["model"]["pretrained"] else "random-smoke",
                               test_status="not_run", successful_updates=trainer.successful_updates,
                               amp_skipped_updates=trainer.skipped_updates)
                save_json(metrics, self.run_dir / "metrics.json")
                if self.cfg["eval"]["auto_eval_test"]:
                    metrics["test_status"] = "running"
                    save_json(metrics, self.run_dir / "metrics.json")
                    tested = self.evaluate(split="test", data_root=cache.root)
                    metrics.update(test_status="completed", test=tested["metrics"],
                                   test_extended=tested["extended"])
                    tracking.log_evaluation("test", tested)
                metrics["status"] = "completed"
                save_json(metrics, self.run_dir / "metrics.json")
                save_json(dict(pipeline=self.name, seed=self.cfg["seed"], best_epoch=trainer.best_epoch,
                               config_sha256=content_hash(self.cfg), checkpoint_sha256=metrics["checkpoint_sha256"],
                               class_map_sha256=cache.identity["class_map_sha256"],
                               split_hashes={s: d["sha256"] for s, d in cache.identity["splits"].items()},
                               prediction_coordinates="original-image pixel xyxy", checkpoint_schema="vn-tsd-yolo-inference-v1",
                               initialization=metrics["initialization"], supports_training_resume=False),
                          self.run_dir / "handoff_manifest.json")
                (self.run_dir / "README_inference.md").write_text(
                    "# Inference handoff\n\nInstall the matching source commit with `python -m pip install -e \".[detect]\"`. "
                    "Use `python -m tools.run_predict --checkpoint checkpoints/checkpoint_best.pt --image IMAGE --output predictions.json` "
                    "from the source repository, adjusting checkpoint paths to this extracted run. "
                    "Outputs use original-image pixel xyxy boxes and zero-based class IDs. "
                    "Use the safe team loader, not native YOLO(checkpoint). This is an inference checkpoint; resume is unsupported. "
                    "Class names, initialization, versions, hashes, and validation selection are recorded in the accompanying JSON files. "
                    "Random-smoke runs demonstrate functionality only. No improvement claim is implied.\n", encoding="utf-8")
                tracking.finish(True)
                if self.cfg.get("outputs", {}).get("zip_after_train", True):
                    from vn_tsd.runtime.pack import zip_run_dir
                    zip_run_dir(self.run_dir)
                return metrics
            metrics = context.main_call(finalize)
            success = True
            return metrics
        except Exception as error:
            if context.main and started:
                save_json(dict(status="failed", error=f"{type(error).__name__}: {error}"), self.run_dir / "failure.json")
                metrics_path = self.run_dir / "metrics.json"
                if metrics_path.is_file():
                    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
                    saved["status"] = "failed"
                    if saved.get("test_status") == "running":
                        saved["test_status"] = "failed"
                    save_json(saved, metrics_path)
            raise
        finally:
            try:
                if context.main:
                    tracking.finish(success)
            finally:
                context.close()

    def evaluate(self, split="test", *, data_root=None, device=None) -> dict[str, Any]:
        from vn_tsd.pipelines.yolo.model import load_checkpoint
        from vn_tsd.pipelines.yolo.coco_eval import evaluate_model
        from vn_tsd.pipelines.yolo.protocol import verify_test_lock
        if split not in ("val", "test"):
            raise ValueError("Evaluation split must be val or test")
        checkpoint = Path(self.run_dir) / "checkpoints/checkpoint_best.pt"
        selected_device = device or self.cfg.get("runtime_cfg", {}).get("device", "cpu")
        model, metadata = load_checkpoint(checkpoint, selected_device)
        cfg = copy.deepcopy(metadata["resolved_config"])
        if data_root is not None:
            cfg["data"]["root"] = str(data_root)
        cache = load_cache(cfg, splits=(split,))
        saved_identity = metadata["dataset"]
        if (cache.identity["class_map_sha256"] != saved_identity["class_map_sha256"]
                or cache.identity["splits"][split]["sha256"] != saved_identity["splits"][split]["sha256"]):
            raise ValueError("Evaluation data differs from the checkpoint's saved split/class identity")
        if split == "test":
            protocol = Path(self.run_dir) / "protocol.json"
            if protocol.exists():
                verify_test_lock(protocol, metadata["config_sha256"],
                                 saved_identity["splits"]["test"]["sha256"], file_hash(checkpoint))
        measured = evaluate_model(model, cache, split, cfg)
        measured["checkpoint_sha256"] = file_hash(checkpoint)
        predictions = measured.pop("predictions")
        save_json(predictions, Path(self.run_dir) / f"predictions_{split}.json")
        save_json(measured, Path(self.run_dir) / f"metrics_{split}.json")
        return measured
