"""
AI-GENERATED (Claude, Dec 5 2026). Export tooling only.

Converts <run>/gaussians.pt into the standard 3DGS .ply layout (the one written
by graphdeco-inria/gaussian-splatting's save_ply), so the result opens in
SuperSplat, Blender 3DGS add-ons and other splat viewers.
Not core code and not used for any reported metric. Log in AI_USAGE.md.

Layout written (all float32, binary little-endian), per Gaussian:
    x y z | nx ny nz (zeros) | f_dc_0..2 | f_rest_0..(3K-1) | opacity |
    scale_0..2 | rot_0..3
Values are stored raw, exactly as the original does: opacity as a logit,
scales as log std devs, quaternions unnormalized and w-first. SH coefficients
are written channel-major (all R coefficients, then G, then B).

Usage (from the repo root):
    python -m splat.assisted.export.to_ply --run runs/dev_sfm_7k
    python -m splat.assisted.export.to_ply --run runs/dev_sfm_7k --min-opacity 0.005
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import splat

REPO_ROOT = Path(splat.__file__).resolve().parents[2]
REQUIRED = ("xyz", "features_DC", "features_rest", "opacity_logits", "log_scales", "quats_raw")


def to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to("cpu", torch.float32).numpy()


def build_columns(state: dict) -> tuple[list[str], np.ndarray]:
    missing = [k for k in REQUIRED if k not in state]
    if missing:
        raise KeyError(f"saved Gaussians are missing fields: {missing}")

    xyz = to_np(state["xyz"])                                   # N x 3
    n = xyz.shape[0]
    normals = np.zeros((n, 3), dtype=np.float32)
    # N x C x 3 (coefficient, channel) -> N x 3 x C -> channel-major rows
    f_dc = to_np(state["features_DC"]).transpose(0, 2, 1).reshape(n, -1)
    f_rest = to_np(state["features_rest"]).transpose(0, 2, 1).reshape(n, -1)
    opacity = to_np(state["opacity_logits"]).reshape(n, 1)
    scale = to_np(state["log_scales"]).reshape(n, 3)
    rot = to_np(state["quats_raw"]).reshape(n, 4)

    names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(f_dc.shape[1])]
        + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    data = np.concatenate([xyz, normals, f_dc, f_rest, opacity, scale, rot], axis=1)
    return names, data.astype("<f4")


def write_ply(path: Path, names: list[str], data: np.ndarray) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {data.shape[0]}\n"
        + "".join(f"property float {name}\n" for name in names)
        + "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(np.ascontiguousarray(data).tobytes())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Export saved Gaussians to a standard 3DGS .ply")
    p.add_argument("--run", type=Path, required=True, help="run folder, e.g. runs/dev_sfm_7k")
    p.add_argument("--out", type=Path, default=None, help="output path (default: <run>/point_cloud.ply)")
    p.add_argument("--min-opacity", type=float, default=0.0,
                   help="drop Gaussians with sigmoid(opacity) below this (viewing only)")
    args = p.parse_args(argv)

    run_dir = args.run if args.run.is_absolute() else REPO_ROOT / args.run
    state = torch.load(run_dir / "gaussians.pt", map_location="cpu")
    names, data = build_columns(state)
    n_total = data.shape[0]

    # Viewers break on NaN/inf rows, so drop and report them.
    keep = np.isfinite(data).all(axis=1)
    n_nonfinite = int((~keep).sum())

    if args.min_opacity > 0.0:
        logit = data[:, names.index("opacity")]
        alpha = 1.0 / (1.0 + np.exp(-logit))
        keep &= alpha >= args.min_opacity

    data = data[keep]
    out_path = args.out or (run_dir / "point_cloud.ply")
    write_ply(out_path, names, data)

    n_rest = sum(name.startswith("f_rest_") for name in names)
    print(f"wrote {data.shape[0]} of {n_total} Gaussians to {out_path}")
    print(f"  dropped {n_nonfinite} non-finite rows; {n_rest} f_rest coefficients per Gaussian")


if __name__ == "__main__":
    main()