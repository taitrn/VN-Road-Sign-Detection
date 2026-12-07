"""Validate YOLO settings without importing optional model dependencies."""
from __future__ import annotations

import copy
import math
from pathlib import Path

ULTRALYTICS_VERSION = "8.4.202"
MODEL_DEFAULTS = dict(family="yolo", weights="yolo26m.pt", imgsz=640, pretrained=True,
                      score_thresh=0.001, nms_thresh=0.5, detections_per_img=100,
                      refine=dict(enabled=False, reduction=4, init_scale=0.05))
TRAIN_DEFAULTS = dict(epochs=50, optimizer="AdamW", lr0=0.0002, momentum=0.9, weight_decay=0.0005,
                      lrf=0.01, warmup_epochs=3.0, cos_lr=True, close_mosaic=10, freeze=0, cls_pw=0.0,
                      batch_size=8, amp=True, require_wandb=True, early_stopping_patience=10)


def _number(value, name, minimum, maximum=None, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (maximum is not None and value > maximum) or (integer and not isinstance(value, int)):
        raise ValueError(f"Invalid {name}: {value}")


def validate_config(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    if cfg.get("pipeline") != "yolo26m":
        raise ValueError("Expected pipeline=yolo26m")
    for section, defaults in (("model", MODEL_DEFAULTS), ("train", TRAIN_DEFAULTS)):
        actual = cfg.setdefault(section, {})
        for key, value in defaults.items():
            actual.setdefault(key, copy.deepcopy(value))
    model, train = cfg["model"], cfg["train"]
    allowed_train = set(TRAIN_DEFAULTS) | {"run_name", "primary_metric"}
    if set(model) - set(MODEL_DEFAULTS) or set(train) - allowed_train:
        raise ValueError("Unsupported YOLO model/training configuration keys")
    if model["family"] != "yolo" or model["imgsz"] != 640 or cfg.get("data", {}).get("num_classes") != 52:
        raise ValueError("YOLO26m requires 52 classes and 640-pixel inputs")
    if not isinstance(model["weights"], str) or not model["weights"].strip():
        raise ValueError("model.weights must name a publisher checkpoint")
    if not isinstance(model["pretrained"], bool):
        raise ValueError("model.pretrained must be boolean")
    if not model["pretrained"] and train["require_wandb"]:
        raise ValueError("Random initialization is restricted to explicitly untracked smoke runs")
    refinement = model["refine"]
    if not isinstance(refinement, dict) or set(refinement) - {"enabled", "reduction", "init_scale"}:
        raise ValueError("Invalid refinement configuration")
    for key, value in MODEL_DEFAULTS["refine"].items():
        refinement.setdefault(key, value)
    if not isinstance(refinement["enabled"], bool) or refinement["reduction"] != 4:
        raise ValueError("Refinement requires boolean enabled and reduction=4")
    _number(refinement["init_scale"], "model.refine.init_scale", 0.0, 1.0)
    for key in ("score_thresh", "nms_thresh"):
        _number(model[key], f"model.{key}", 0, 1)
    _number(model["detections_per_img"], "detections_per_img", 1, 100, integer=True)
    for key in ("epochs", "batch_size", "early_stopping_patience"):
        _number(train[key], f"train.{key}", 1, integer=True)
    for key in ("amp", "require_wandb", "cos_lr"):
        if not isinstance(train[key], bool):
            raise ValueError(f"train.{key} must be boolean")
    if train["optimizer"] != "AdamW" or train["freeze"] != 0 or train["cls_pw"] != 0.0:
        raise ValueError("Expected AdamW, full fine-tuning, and no additional class weighting")
    _number(train["lr0"], "lr0", 1e-12)
    _number(train["momentum"], "momentum", 0, 0.999999)
    _number(train["weight_decay"], "weight_decay", 0)
    _number(train["lrf"], "lrf", 0, 1)
    _number(train["warmup_epochs"], "warmup_epochs", 0)
    _number(train["close_mosaic"], "close_mosaic", 0, integer=True)
    _number(cfg.get("seed"), "seed", 0, 2**32-1, integer=True)
    if cfg.get("metrics", {}).get("primary") != "mAP50-95" or train.get("primary_metric", "mAP50-95") != "mAP50-95":
        raise ValueError("Best checkpoint must use validation mAP50-95")
    evaluation = cfg.setdefault("eval", {})
    _number(evaluation.get("batch_size", 16), "eval.batch_size", 1, integer=True)
    evaluation.setdefault("batch_size", 16)
    evaluation.setdefault("auto_eval_test", True)
    if not isinstance(evaluation["auto_eval_test"], bool):
        raise ValueError("eval.auto_eval_test must be boolean")
    runtime = cfg.setdefault("runtime_cfg", {})
    from vn_tsd.pipelines.yolo.performance import settings
    settings(cfg)
    if not isinstance(runtime.get("pin_memory", True), bool):
        raise ValueError("runtime_cfg.pin_memory must be boolean")
    if not isinstance(runtime.get("yolo_diagnostics", False), bool):
        raise ValueError("runtime_cfg.yolo_diagnostics must be boolean")
    if runtime.get("device", "cuda") not in ("cpu", "cuda"):
        raise ValueError("runtime_cfg.device must be cpu or cuda")
    _number(runtime.get("num_workers", 0), "num_workers", 0, integer=True)
    root = cfg.get("data", {}).get("root")
    if not isinstance(root, (str, Path)) or not str(root).strip():
        raise ValueError("data.root is required")
    cfg["data"]["root"] = str(Path(root).expanduser().resolve())
    online = cfg.setdefault("online_preprocess", {})
    for key in ("enabled", "letterbox", "normalize", "hflip", "color_jitter", "mosaic", "mixup", "allow_unsafe_fliplr"):
        if key in online and not isinstance(online[key], bool):
            raise ValueError(f"online_preprocess.{key} must be boolean")
    _number(online.get("jitter", 0), "jitter", 0, 0.999999)
    from vn_tsd.config.resolve import enforce_augmentation_guards
    enforce_augmentation_guards(cfg)
    allow_unsafe = bool(cfg.get("allow_unsafe_fliplr") or online.get("allow_unsafe_fliplr"))
    if online.get("enabled") and online.get("hflip") and not allow_unsafe:
        raise ValueError("Horizontal flipping is prohibited for directional sign classes")
    def reject_secrets(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if str(key).lower() in {"api_key", "wandb_api_key", "password", "token", "secret"}:
                    raise ValueError("Credentials belong in environment variables, not serialized configuration")
                reject_secrets(child)
        elif isinstance(value, list):
            for child in value:
                reject_secrets(child)
    reject_secrets(cfg)
    return cfg
