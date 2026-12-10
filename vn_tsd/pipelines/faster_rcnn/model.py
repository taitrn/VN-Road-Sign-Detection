from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vn_tsd.data.preprocess_online import resolve_online_preprocess

if TYPE_CHECKING:
    import torch.nn as nn

NUM_FOREGROUND_CLASSES = 52
NUM_MODEL_CLASSES = NUM_FOREGROUND_CLASSES + 1  # 52 classes + 1 background (index 0)

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def build_faster_rcnn(cfg: dict[str, Any]) -> "nn.Module":
    """Build single-stage full-trainable Faster R-CNN with 53-class box predictor."""
    try:
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            FasterRCNN_ResNet50_FPN_Weights,
            fasterrcnn_resnet50_fpn,
            fasterrcnn_resnet50_fpn_v2,
        )
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    except ImportError as exc:
        raise ImportError(
            "torchvision is required to build Faster R-CNN. Install with `pip install -e \".[detect]\"`."
        ) from exc

    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})

    num_fg = int(data_cfg.get("num_classes", NUM_FOREGROUND_CLASSES))
    num_classes = num_fg + 1
    if num_classes != NUM_MODEL_CLASSES:
        raise ValueError(
            f"Faster R-CNN expects {NUM_MODEL_CLASSES} classes (52 + background), got {num_classes}."
        )

    arch = str(model_cfg.get("arch", "fasterrcnn_resnet50_fpn")).lower()
    pretrained = bool(model_cfg.get("pretrained", True))
    trainable_backbone_layers = max(0, min(5, int(model_cfg.get("trainable_backbone_layers", 5))))

    min_size = int(model_cfg.get("min_size", 640))
    max_size = int(model_cfg.get("max_size", 640))
    box_score_thresh = float(model_cfg.get("box_score_thresh", 0.05))
    box_nms_thresh = float(model_cfg.get("box_nms_thresh", 0.5))
    box_detections_per_img = int(model_cfg.get("box_detections_per_img", 100))

    online_flags = resolve_online_preprocess(cfg)
    if online_flags["enabled"] and not online_flags["normalize"]:
        image_mean = [0.0, 0.0, 0.0]
        image_std = [1.0, 1.0, 1.0]
    else:
        image_mean = list(_IMAGENET_MEAN)
        image_std = list(_IMAGENET_STD)

    common_kwargs: dict[str, Any] = {
        "min_size": min_size,
        "max_size": max_size,
        "box_score_thresh": box_score_thresh,
        "box_nms_thresh": box_nms_thresh,
        "box_detections_per_img": box_detections_per_img,
        "image_mean": image_mean,
        "image_std": image_std,
    }
    if pretrained:
        common_kwargs["trainable_backbone_layers"] = trainable_backbone_layers

    if arch == "fasterrcnn_resnet50_fpn_v2":
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = fasterrcnn_resnet50_fpn_v2(weights=weights, weights_backbone=None, **common_kwargs)
    elif arch in ("fasterrcnn_resnet50_fpn", "resnet50"):
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        model = fasterrcnn_resnet50_fpn(weights=weights, weights_backbone=None, **common_kwargs)
    else:
        raise ValueError(f"Unsupported Faster R-CNN arch: {arch}")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Full train một mạch (no two-stage freeze/unfreeze)
    if trainable_backbone_layers == 5:
        for param in model.parameters():
            param.requires_grad = True

    return model
