# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import torch
import torch.optim as optim

from splat.model import TRAINABLE_GAUSSIAN_FIELDS, Gaussians
from splat.config import TrainConfig

LR_FIELDS = {
    "xyz": "lr_xyz_init",
    "log_scales": "lr_scale",
    "quats_raw": "lr_rotation",
    "opacity_logits": "lr_opacity",
    "features_DC": "lr_dc",
    "features_rest": "lr_rest"
}

EXTENT_SCALED = frozenset({"xyz"})

def build_optimizer(
        gaussians: Gaussians, 
        cfg: TrainConfig,
        extent
    ) -> tuple[optim.Adam, dict]:
    """
    Args:
        cfg: TrainConfig instance
    """
    if set(LR_FIELDS) != set(TRAINABLE_GAUSSIAN_FIELDS):
        raise ValueError("Learning rate fields don't equal trainable Gaussian fields" + 
                         f"\nMismatch: {set.difference(set(LR_FIELDS), set(TRAINABLE_GAUSSIAN_FIELDS))}")

    # ensure extent is a float
    extent = float(extent)

    groups = []

    for field in TRAINABLE_GAUSSIAN_FIELDS:

        param = getattr(gaussians, field)

        if not param.is_leaf or not param.requires_grad:
            raise ValueError(f"{field} is not a leaf or doesn't require grad")

        lr = getattr(cfg, LR_FIELDS[field])
        if field in EXTENT_SCALED:
            lr = lr * extent

        groups.append({"params": [param], "lr": lr, "name": field})

    optimizer = optim.Adam(groups, lr=0.0, eps=1e-15)

    for group, field in zip(optimizer.param_groups, TRAINABLE_GAUSSIAN_FIELDS, strict=True):
        if group["params"][0] is not getattr(gaussians, field):
            raise TypeError(f"optimizer group {field} is not the model's tensor")

    return optimizer, get_group(optimizer=optimizer, name="xyz")


def xyz_lr(step, lr_init, lr_final, max_steps) -> float:
    if lr_init <= 0 or lr_final <= 0 or max_steps <= 0:
        raise ValueError(f"lr_init: {lr_init}, lr_final: {lr_final}, and max_steps: {max_steps} should all be >0")

    # exponent for falloff equation
    t = min(max(step / max_steps, 0), 1) # clamp to [0, 1]

    # fast falloff in lr early on and slower later
    return lr_init * (lr_final / lr_init) ** t

def get_group(optimizer: optim.Adam, name: str) -> dict:
    for group in optimizer.param_groups:
        if group["name"] == name:
            return group

    raise KeyError(f"{name} not a parameter group")

