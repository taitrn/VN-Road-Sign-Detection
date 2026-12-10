"""Executable YOLO experiments with read-only data and validation selection."""
from __future__ import annotations

import copy
import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vn_tsd.data.dataset_contract import content_hash, file_hash, load_cache, stage_training_cache
from vn_tsd.data.preprocess_online import resolve_online_preprocess
from vn_tsd.pipelines.base import BasePipeline
from vn_tsd.pipelines.yolo.config import validate_config
from vn_tsd.pipelines.yolo.predict import PREDICTION_POLICY
from vn_tsd.pipelines.yolo.progress import Progress, message, reported
from vn_tsd.utils.io import save_json, save_yaml


def training_arguments(cfg, data_yaml, run_dir, world):
    train, runtime = cfg["train"], cfg.get("runtime_cfg", {})
    flags = resolve_online_preprocess(cfg)
    online = cfg.get("online_preprocess") or {}
    if train["batch_size"] % world or cfg["eval"]["batch_size"] % world:
        raise ValueError("Global training/evaluation batches must divide WORLD_SIZE")
    device = "cpu" if runtime.get("device", "cuda") == "cpu" else ",".join(map(str, range(world)))
    fliplr = float(online.get("fliplr", 0.0)) if flags["enabled"] else 0.0
    if flags["enabled"] and flags["hflip"] and fliplr == 0.0:
        fliplr = 0.5
    default_hsv_h = 0.015 if flags["color_jitter"] else 0.0
    hsv_h = float(online.get("hsv_h", default_hsv_h)) if flags["enabled"] else 0.0
    from vn_tsd.pipelines.yolo.performance import settings as perf_settings
    perf = perf_settings(cfg)
    deterministic = not (perf.get("cudnn_benchmark", False) and device != "cpu")
    return dict(model="yolo26m.yaml", data=str(data_yaml), project=str(run_dir), name="native",
                exist_ok=True, device=device, workers=runtime.get("num_workers", 0),
                imgsz=640, batch=train["batch_size"], epochs=train["epochs"],
                patience=train["early_stopping_patience"], optimizer="AdamW", lr0=train["lr0"],
                lrf=train["lrf"], momentum=train["momentum"], weight_decay=train["weight_decay"],
                warmup_epochs=train["warmup_epochs"], warmup_bias_lr=0.0, cos_lr=train["cos_lr"],
                nbs=train["batch_size"], amp=train["amp"] and device != "cpu", freeze=0, cls_pw=0.0,
                pretrained=cfg["model"]["pretrained"],
                seed=cfg["seed"], deterministic=deterministic, resume=False, val=True, save=True,
                save_period=-1,
                plots=False, save_json=False, cache=False, rect=False, multi_scale=False,
                mosaic=1.0 if flags["mosaic"] else 0.0, mixup=0.1 if flags["mixup"] else 0.0,
                close_mosaic=train["close_mosaic"] if flags["mosaic"] else 0, degrees=0.0, translate=flags["jitter"],
                scale=flags["jitter"], shear=0.0, perspective=0.0, flipud=0.0, fliplr=fliplr,
                hsv_h=hsv_h,
                hsv_s=0.7 if flags["color_jitter"] else 0.0,
                hsv_v=0.4 if flags["color_jitter"] else 0.0,
                copy_paste=0.0, cutmix=0.0, bgr=0.0, conf=cfg["model"]["score_thresh"],
                iou=cfg["model"]["nms_thresh"], max_det=cfg["model"]["detections_per_img"])


def collect_run_meta(cfg: dict[str, Any]) -> dict[str, Any]:
    """Capture lightweight startup reproducibility metadata for run_meta.json."""
    root = Path(__file__).resolve().parents[3]
    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), *args],
            capture_output=True, text=True, check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else "unavailable"
    commit = git("rev-parse", "--short", "HEAD")
    status = git("status", "--porcelain")
    dirty = bool(status) if status != "unavailable" else False
    torch_version = "unavailable"
    cuda_version = None
    gpu_count = 0
    gpus: list[str] = []
    try:
        import torch
        torch_version = str(torch.__version__)
        cuda_version = torch.version.cuda
        if torch.cuda.is_available():
            gpu_count = int(torch.cuda.device_count())
            gpus = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    except ImportError:
        pass
    return dict(
        git_commit=commit,
        git_dirty=dirty,
        config_sha256=content_hash(cfg),
        gpu_count=gpu_count,
        gpus=gpus,
        torch_version=torch_version,
        cuda_version=cuda_version,
        python=platform.python_version(),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )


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
                versions={name: importlib.metadata.version(name) for name in ("torch", "torchvision", "ultralytics", "pycocotools", "wandb")},
                git_commit=git("rev-parse", "HEAD"), git_status=git("status", "--porcelain"),
                config_sha256=content_hash(cfg), local_rank=os.environ.get("LOCAL_RANK"),
                source_sha256=content_hash(source_hashes), source_files=source_hashes,
                world_size=int(os.environ.get("WORLD_SIZE", "1")),
                prediction_policy=PREDICTION_POLICY,
                stopping_policy="strict-validation-improvement-v2")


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
        prepared = False
        trainer = None
        try:
            def prepare():
                nonlocal started
                self.run_dir.mkdir(parents=True, exist_ok=True)
                allowed = {"logs", "figures", "checkpoints", "experiment.json"}
                if (any(p.name not in allowed for p in self.run_dir.iterdir())
                        or any(any((self.run_dir / name).iterdir()) for name in ("logs", "figures", "checkpoints")
                               if (self.run_dir / name).is_dir())):
                    raise FileExistsError("Use a fresh run directory; existing results will not be overwritten")
                # Exclusive claim also protects direct CLI launches racing for the same path.
                with (self.run_dir / "run_started.json").open("x", encoding="utf-8") as stream:
                    json.dump(dict(config_sha256=content_hash(self.cfg)), stream)
                save_yaml(self.cfg, self.run_dir / "resolved_config.yaml")
                started = True
            context.main_call(prepare)
            prepared = True
            with Progress("Training dataset validation", enabled=context.main):
                # A single full scan, including cross-split hashes, is shared with every rank.
                cache = context.main_call(lambda: load_cache(self.cfg))
            def stage():
                save_json(cache.identity, self.run_dir / "dataset_identity.json")
                save_json(provenance(self.cfg), self.run_dir / "provenance.json")
                save_json(collect_run_meta(self.cfg), self.run_dir / "run_meta.json")
                shared_yaml = os.environ.get("YOLO_SHARED_STAGED_DATA_YAML", "").strip()
                if shared_yaml and Path(shared_yaml).is_file():
                    ident_file = Path(shared_yaml).parent / "staged_identity.json"
                    if ident_file.is_file():
                        try:
                            staged_id = json.loads(ident_file.read_text(encoding="utf-8"))
                            expected_splits = {s: d["sha256"] for s, d in cache.identity["splits"].items()}
                            if (staged_id.get("class_map_sha256") == cache.identity["class_map_sha256"]
                                    and staged_id.get("split_hashes") == expected_splits):
                                return str(Path(shared_yaml).resolve())
                        except Exception:
                            pass
                return str(stage_training_cache(cache, self.run_dir / ".dataset"))
            with Progress("Stage training cache", enabled=context.main):
                data_yaml = context.main_call(stage)
            with Progress("Start W&B tracking", enabled=context.main):
                context.main_call(tracking.start)
            from ultralytics import settings
            settings.update({key: False for key in ("sync", "wandb", "clearml", "comet", "dvc",
                                                     "mlflow", "raytune", "tensorboard")})
            from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
            # Load/download errors must be synchronized before the native constructor
            # enters its own distributed dataset barriers.
            # A shared publisher file is downloaded by rank zero before other ranks open it.
            with Progress("Initialize pretrained model", enabled=context.main):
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
                    import torch
                    from vn_tsd.pipelines.yolo.refine import HighResolutionRefine
                    record = dict(arguments=args, online=resolve_online_preprocess(self.cfg),
                                  normalization="RGB uint8 / 255 exactly once; mandatory for all experiments",
                                  global_batch=self.cfg["train"]["batch_size"],
                                  accumulation=max(round(args["nbs"] / args["batch"]), 1),
                                  accumulation_policy="pinned upstream nbs/global batch; observed value in optimizer diagnostics",
                                  trainable_parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
                                  refinement_parameters=sum(sum(p.numel() for p in m.branch.parameters()) + m.alpha.numel()
                                                            for m in trainer.model.modules() if isinstance(m, HighResolutionRefine)),
                                  cuda=torch.version.cuda,
                                  gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
                    weights = Path(self.cfg.get("runtime_cfg", {}).get("yolo_pretrained") or self.cfg["model"]["weights"])
                    record["initialization_sha256"] = file_hash(weights) if weights.is_file() else None
                    save_json(record, self.run_dir / "effective_config.json")
                    from vn_tsd.pipelines.yolo.experiments import record_cli_attempt
                    record_cli_attempt(self.run_dir, self.cfg, cache, record,
                                       json.loads((self.run_dir / "provenance.json").read_text(encoding="utf-8")))
                return trainer
            # Native setup/training owns internal collectives; let torchrun supervise
            # a hard failure rather than catching it inside an unmatched collective.
            with Progress("Trainer setup", enabled=context.main):
                trainer = setup()
            with Progress(f"Training seed={self.cfg['seed']}", enabled=context.main, heartbeat=0):
                trainer.train()
            def finalize():
                from vn_tsd.pipelines.yolo.experiments import complete_run
                checkpoint = self.run_dir / "checkpoints/checkpoint_best.pt"
                trained = dict(best_epoch=trainer.best_epoch,
                               successful_updates=trainer.successful_updates,
                               amp_skipped_updates=trainer.skipped_updates,
                               checkpoint_sha256=file_hash(checkpoint),
                               config_sha256=content_hash(self.cfg),
                               supports_training_resume=False)
                save_json(trained, self.run_dir / "training_complete.json")
                return complete_run(self, trained, cache, tracking, val_result=trainer.best_val)
            metrics = context.main_call(finalize)
            success = True
            return metrics
        except BaseException as error:
            if prepared:
                from vn_tsd.pipelines.yolo.diagnostics import write_failure
                write_failure(self.run_dir, context.rank)
            if context.main and started:
                save_json(dict(status="failed", error=f"{type(error).__name__}: {error}"), self.run_dir / "failure.json")
                metrics_path = self.run_dir / "metrics.json"
                if metrics_path.is_file() and not (self.run_dir / "completion.json").is_file():
                    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
                    saved["status"] = "failed"
                    if saved.get("test_status") == "running":
                        saved["test_status"] = "failed"
                    save_json(saved, metrics_path)
            raise
        finally:
            try:
                monitor = getattr(trainer, "gpu_monitor", None)
                if monitor is not None:
                    monitor.stop()
                if context.main and success and (self.run_dir / ".dataset").is_dir():
                    import shutil
                    shutil.rmtree(self.run_dir / ".dataset", ignore_errors=True)
                if context.main:
                    tracking.finish(success)
            finally:
                context.close()

    @reported("Evaluate selected checkpoint")
    def evaluate(self, split="test", *, data_root=None, device=None, cache=None, loaded=None) -> dict[str, Any]:
        from vn_tsd.pipelines.yolo.model import load_checkpoint
        from vn_tsd.pipelines.yolo.coco_eval import evaluate_model
        from vn_tsd.pipelines.yolo.protocol import verify_test_lock
        if split not in ("val", "test"):
            raise ValueError("Evaluation split must be val or test")
        checkpoint = Path(self.run_dir) / "checkpoints/checkpoint_best.pt"
        selected_device = device or self.cfg.get("runtime_cfg", {}).get("device", "cpu")
        if loaded is not None:
            model, metadata, ckpt_sha256 = loaded
        else:
            ckpt_sha256 = file_hash(checkpoint)
            memo = getattr(self, "_eval_loaded_cache", None)
            if memo is not None and memo[0] == ckpt_sha256 and memo[1] == str(selected_device):
                model, metadata = memo[2], memo[3]
            else:
                with Progress(f"Load checkpoint for {split}"):
                    model, metadata = load_checkpoint(checkpoint, selected_device)
                self._eval_loaded_cache = (ckpt_sha256, str(selected_device), model, metadata)
        cfg = copy.deepcopy(metadata["resolved_config"])
        if data_root is not None:
            cfg["data"]["root"] = str(data_root)
        if cache is None or split not in cache.records or (
            data_root is not None and Path(data_root).expanduser().resolve() != cache.root
        ):
            with Progress(f"Validate {split} dataset"):
                cache = load_cache(cfg, splits=(split,))
        saved_identity = metadata["dataset"]
        if (cache.identity["class_map_sha256"] != saved_identity["class_map_sha256"]
                or cache.identity["splits"][split]["sha256"] != saved_identity["splits"][split]["sha256"]):
            raise ValueError("Evaluation data differs from the checkpoint's saved split/class identity")
        if split == "test":
            protocol = Path(self.run_dir) / "protocol.json"
            if protocol.exists():
                verify_test_lock(protocol, metadata["config_sha256"],
                                 saved_identity["splits"]["test"]["sha256"], ckpt_sha256)
        measured = evaluate_model(model, cache, split, cfg)
        measured["checkpoint_sha256"] = ckpt_sha256
        predictions = measured.pop("predictions")
        save_json(predictions, Path(self.run_dir) / f"predictions_{split}.json")
        save_json(measured, Path(self.run_dir) / f"metrics_{split}.json")
        message(f"[{split}] metrics={measured['metrics']} extended={measured['extended']}")
        return measured
