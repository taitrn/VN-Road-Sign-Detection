"""LayerScale residual refinement with BatchNorm at YOLO26m's P3 graph node."""
from __future__ import annotations
import math
import torch
from torch import nn


class HighResolutionRefine(nn.Module):
    def __init__(self, base: nn.Module, channels: int = 256, *, reduction: int = 4, init_scale: float = 0.05):
        super().__init__()
        if channels != 256:
            raise ValueError("Refinement requires a 256-channel P3 feature")
        if isinstance(reduction, bool) or not isinstance(reduction, int) or reduction < 1 or channels % reduction != 0:
            raise ValueError(f"Invalid refinement reduction {reduction} for {channels} channels")
        if isinstance(init_scale, bool) or not isinstance(init_scale, (int, float)) or not math.isfinite(init_scale):
            raise ValueError(f"Invalid refinement init_scale: {init_scale}")
        hidden = channels // reduction
        self.base = base
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.alpha = nn.Parameter(torch.full((), float(init_scale)))
        for module in self.branch:
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        for attribute in ("i", "f", "type"):
            if hasattr(base, attribute):
                setattr(self, attribute, getattr(base, attribute))
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, value):
        feature = self.base(value)
        if feature.ndim != 4 or feature.shape[1] != 256:
            raise ValueError("Unexpected P3 tensor shape")
        return feature + self.alpha * self.branch(feature)


def install_refinement(model, enabled: bool, *, reduction: int = 4, init_scale: float = 0.05) -> None:
    if not enabled:
        return
    if len(model.model) != 24 or model.model[-1].f != [16, 19, 22]:
        raise ValueError("Unsupported graph: expected YOLO26m Detect inputs [16,19,22]")
    layer = model.model[16]
    if isinstance(layer, HighResolutionRefine):
        raise ValueError("Refinement is already installed")
    if getattr(getattr(layer, "cv2", None), "conv", None) is None or layer.cv2.conv.out_channels != 256:
        raise ValueError("Unsupported P3 channel count")
    # Preserve the common-model and data-sampling RNG streams.
    with torch.random.fork_rng(devices=[]):
        model.model[16] = HighResolutionRefine(layer, reduction=reduction, init_scale=init_scale)


def alpha_stats(model) -> dict[str, float | int] | None:
    """Return min/mean/max telemetry across all HighResolutionRefine.alpha gates."""
    if model is None:
        return None
    values = [
        float(module.alpha.detach().float().item())
        for module in model.modules()
        if isinstance(module, HighResolutionRefine)
    ]
    if not values:
        return None
    return {
        "count": len(values),
        "min": min(values),
        "mean": sum(values) / len(values),
        "max": max(values),
    }
