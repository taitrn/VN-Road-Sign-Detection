"""YOLO26m initialization and safe inference-checkpoint reconstruction."""
from __future__ import annotations
import copy
import importlib.metadata
import os
from pathlib import Path
from typing import Any
from vn_tsd.data.dataset_contract import content_hash
from vn_tsd.pipelines.yolo.config import ULTRALYTICS_VERSION

SCHEMA = "vn-tsd-yolo-inference-v1"


def check_version() -> None:
    actual = importlib.metadata.version("ultralytics")
    if actual != ULTRALYTICS_VERSION:
        raise RuntimeError(f"Expected ultralytics=={ULTRALYTICS_VERSION}, got {actual}")

def build_yolo26m(cfg: dict[str, Any]):
    check_version()
    from ultralytics import YOLO
    model_cfg = cfg["model"]
    if model_cfg["pretrained"]:
        weights = cfg.get("runtime_cfg", {}).get("yolo_pretrained") or model_cfg["weights"]
        model = YOLO(str(weights), task="detect")
        if model.model.yaml.get("scale") != "m" or model.model.yaml.get("reg_max") != 1 or len(model.names) != 80:
            raise ValueError("Expected publisher YOLO26m COCO weights, not a fine-tuned checkpoint")
    else:
        model = YOLO("yolo26m.yaml", task="detect")
    if model.task != "detect":
        raise ValueError("Expected a detection model")
    return model


def save_checkpoint(path: str | Path, model, metadata: dict[str, Any]) -> None:
    """Store tensors and primitive metadata only, without an executable model pickle."""
    import torch
    from ultralytics.utils.torch_utils import unwrap_model
    model = unwrap_model(model)
    state = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    if any(not torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
        raise ValueError("Cannot save a nonfinite checkpoint")
    payload = dict(schema=SCHEMA, state_dict=state, metadata=metadata,
                   architecture=copy.deepcopy(model.yaml), supports_training_resume=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, device: str = "cpu"):
    import torch
    check_version()
    from ultralytics.nn.tasks import DetectionModel
    from vn_tsd.pipelines.yolo.refine import install_refinement
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("Expected a team YOLO inference checkpoint")
    metadata = payload["metadata"]
    if content_hash(metadata["resolved_config"]) != metadata["config_sha256"]:
        raise ValueError("Checkpoint configuration hash mismatch")
    names = metadata["dataset"]["names"]
    if len(names) != 52 or content_hash(names) != metadata["dataset"]["class_map_sha256"]:
        raise ValueError("Checkpoint class map mismatch")
    architecture = payload["architecture"]
    if architecture.get("scale") != "m" or architecture.get("nc") != 52 or architecture.get("reg_max") != 1:
        raise ValueError("Checkpoint is not a 52-class YOLO26m model")
    model = DetectionModel(architecture, nc=52, ch=3, verbose=False)
    refine_cfg = metadata["resolved_config"]["model"]["refine"]
    install_refinement(
        model,
        refine_cfg["enabled"],
        reduction=refine_cfg.get("reduction", 4),
        init_scale=refine_cfg.get("init_scale", 0.05),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values() if value.is_floating_point()):
        raise ValueError("Nonfinite checkpoint weights")
    model.names = dict(enumerate(names))
    model.to(device).float().eval()
    return model, metadata
