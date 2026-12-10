from __future__ import annotations
import copy
import logging
import math
import os
import warnings
from pathlib import Path
from typing import Any
from vn_tsd.utils.io import load_yaml

LOGGER = logging.getLogger(__name__)
SAFE_HSV_H_MAX = 0.05


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


_deep_merge = deep_merge


def _expand_env(obj: Any) -> Any:
    if isinstance(obj, str):
        if obj.startswith("${") and obj.endswith("}"):
            inner = obj[2:-1]
            if ":" in inner:
                var, default = inner.split(":", 1)
                return os.environ.get(var, default)
            return os.environ.get(inner, "")
        return obj
    if isinstance(obj, list):
        return [_expand_env(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    return obj


def enforce_augmentation_guards(cfg: dict[str, Any]) -> dict[str, Any]:
    """Enforce road-sign domain safety on horizontal flip and hue jitter."""
    online = cfg.get("online_preprocess")
    train = cfg.get("train")
    allow_unsafe = bool(
        cfg.get("allow_unsafe_fliplr")
        or (isinstance(online, dict) and online.get("allow_unsafe_fliplr"))
        or (isinstance(train, dict) and train.get("allow_unsafe_fliplr"))
    )

    if isinstance(online, dict):
        online.setdefault("fliplr", 0.0)

    def _check_fliplr(container: Any, location: str) -> None:
        if not isinstance(container, dict) or "fliplr" not in container:
            return
        value = container["fliplr"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{location}.fliplr must be a finite probability in [0.0, 1.0], got {value!r}")
        if value > 0.0:
            if not allow_unsafe:
                raise ValueError(
                    f"Horizontal flip ({location}.fliplr={value}) is prohibited for directional road signs and speed-limit text; "
                    "set allow_unsafe_fliplr: true to explicitly opt in"
                )
            msg = f"Unsafe horizontal flip enabled ({location}.fliplr={value}) via allow_unsafe_fliplr=true"
            warnings.warn(msg, UserWarning, stacklevel=3)
            LOGGER.warning(msg)

    def _check_hsv_h(container: Any, location: str) -> None:
        if not isinstance(container, dict) or "hsv_h" not in container:
            return
        value = container["hsv_h"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{location}.hsv_h must be a finite fraction in [0.0, 1.0], got {value!r}")
        if value > SAFE_HSV_H_MAX:
            msg = (
                f"{location}.hsv_h={value} exceeds safe road-sign threshold ({SAFE_HSV_H_MAX}); "
                "large hue shifts distort red/blue/yellow sign semantics"
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
            LOGGER.warning(msg)

    _check_fliplr(cfg, "cfg")
    _check_fliplr(online, "online_preprocess")
    _check_fliplr(train, "train")
    _check_hsv_h(cfg, "cfg")
    _check_hsv_h(online, "online_preprocess")
    _check_hsv_h(train, "train")
    return cfg


def resolve_config(
    pipeline_yaml: str | Path | None = None,
    shared_yaml: str | Path = "configs/shared.yaml",
    runtime_yaml: str | Path | None = None,
    overrides: dict | None = None,
) -> dict[str, Any]:
    cfg = load_yaml(shared_yaml)
    if pipeline_yaml:
        p = load_yaml(pipeline_yaml)
        p = {k: v for k, v in p.items() if k != "inherits"}
        cfg = _deep_merge(cfg, p)
    if runtime_yaml:
        runtime_path = Path(runtime_yaml)
        if not runtime_path.is_file():
            raise FileNotFoundError(f"Runtime config not found: {runtime_path}")
        cfg = deep_merge(cfg, {"runtime_cfg": load_yaml(runtime_path)})
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return enforce_augmentation_guards(_expand_env(cfg))
