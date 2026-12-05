"""
AI-GENERATED (Claude, Dec 5 2026). Visualization tooling only.

Not core code: it calls the human-written model, scene, config and render
APIs and draws a side-by-side figure. Not used for any reported metric.
Log this file in AI_USAGE.md.

Panels: ground truth | before training | after training | |after - before|

Usage (from the repo root):
    python -m tests.visual.compare_fit --run runs/fit_sfm
    python -m tests.visual.compare_fit --run runs/fit_sfm --show
    python -m tests.visual.compare_fit --run runs/fit_sfm --split test --view 2

Assumes:
  - <run>/config.yaml was written by setup()
  - <run>/gaussians.pt is a dict with one entry per TRAINABLE_GAUSSIAN_FIELDS
    name, plus optional "SHdegree_active" / "SHdegree_max"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch

import splat
from splat import config
from splat.data import scene
from splat.model import TRAINABLE_GAUSSIAN_FIELDS, Gaussians
from splat import render

REPO_ROOT = Path(splat.__file__).resolve().parents[2]
SH_KEYS = ("SHdegree_active", "SHdegree_max")


def load_trained(path: Path, device: str) -> Gaussians:
    """Rebuild Gaussians from the dict saved at the end of train()."""
    state = torch.load(path, map_location=device)
    missing = [f for f in TRAINABLE_GAUSSIAN_FIELDS if f not in state]
    if missing:
        raise KeyError(f"{path} is missing fields: {missing}")

    kwargs = {
        f: state[f].to(device=device, dtype=torch.float32).requires_grad_(True)
        for f in TRAINABLE_GAUSSIAN_FIELDS
    }
    for k in SH_KEYS:
        if k in state:
            kwargs[k] = int(state[k])
    return Gaussians(**kwargs)


def initial_gaussians(scn, cfg, device: str) -> Gaussians:
    """Recreate the pre-training Gaussians. Mirrors setup(); keep in sync."""
    if cfg.init == "sfm":
        return Gaussians.from_sfm(scn.points3D, scn.colors, device=device)
    if cfg.init == "random":
        pts = scn.points3D.cpu()
        q = torch.tensor([0.01, 0.99], dtype=pts.dtype)
        bounds = torch.quantile(pts, q, dim=0)
        return Gaussians.from_random(
            n=pts.shape[0],
            bbox_min=bounds[0],
            bbox_max=bounds[1],
            seed=cfg.seed,
            device=device,
        )
    raise ValueError(f"unknown init {cfg.init!r}")


@torch.no_grad()
def render_image(gaussians: Gaussians, view, cfg, device: str) -> np.ndarray:
    bg = torch.zeros(3, device=device, dtype=torch.float32)
    out = render(
        gaussians=gaussians,
        view=view,
        bg=bg,
        renderer=cfg.renderer,
        K=cfg.K,
        exact=False,
        checkpoint=False,  # no autograd here, so nothing to checkpoint
        return_contrib=False,
    )
    return out.image.clamp(0.0, 1.0).cpu().numpy()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Before/after render comparison for a run.")
    p.add_argument("--run", type=Path, required=True, help="run folder, e.g. runs/fit_sfm")
    p.add_argument("--split", choices=("train", "test"), default="train")
    p.add_argument("--view", type=int, default=None,
                   help="index into the split (default: fixed_view for train, else 0)")
    p.add_argument("--device", default=None, help="override the run's device")
    p.add_argument("--show", action="store_true", help="open a window as well as saving")
    args = p.parse_args(argv)

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = args.run if args.run.is_absolute() else REPO_ROOT / args.run
    cfg = config.load_config(run_dir / "config.yaml")
    device = args.device or cfg.device

    scn = scene.load_scene(REPO_ROOT / "data" / cfg.scene, device=device)
    views = scn.views if args.split == "train" else scn.test_views
    if args.view is not None:
        idx = args.view
    elif args.split == "train" and cfg.fixed_view is not None:
        idx = cfg.fixed_view
    else:
        idx = 0
    view = views[idx]

    before = initial_gaussians(scn, cfg, device)
    after = load_trained(run_dir / "gaussians.pt", device)

    gt = view.image.clamp(0.0, 1.0).cpu().numpy()
    img_before = render_image(before, view, cfg, device)
    img_after = render_image(after, view, cfg, device)

    diff = np.abs(img_after - img_before).mean(axis=-1)
    diff_max = float(diff.max())

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    panels = [
        (gt, "ground truth", None),
        (img_before, f"before (N = {before.N})", None),
        (img_after, f"after (N = {after.N}, SH deg {after.SHdegree_active})", None),
        (diff, f"|after − before|, scaled (max {diff_max:.3f})", "magma"),
    ]
    for ax, (img, title, cmap) in zip(axes, panels):
        if cmap is None:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap=cmap, vmin=0.0, vmax=max(diff_max, 1e-8))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle(f"{run_dir.name} · {args.split} view {idx} ({view.name})", fontsize=11)
    fig.tight_layout()

    out_path = run_dir / f"compare_{args.split}_{idx}.png"
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()