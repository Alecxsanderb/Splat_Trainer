# Splat Trainer

A 3D Gaussian Splatting trainer with a hand-written differentiable rasterizer in PyTorch,
plus efficiency-oriented extensions. Fall 2026 AI course final project.

## AI-use policy (summary; full rules in CLAUDE.md)
- `src/splat/` (everything except `src/splat/assisted/`) and `tests/`: **human-written only**.
  Assistants may explain concepts and point out likely bugs, but may not write code or give fixes.
- `src/splat/assisted/`, `scripts/`: AI-assisted allowed; each file starts with the header
  `# AI-ASSISTED (non-core) — see CLAUDE.md`.
- `paper/`, `reports/`: human-written prose.

## Repository layout

```
src/splat/
  config.py            TrainConfig defaults, load_config, save_config
  trainer.py           setup, train_loop, train, main (entry point)
  optim.py             Adam parameter groups, xyz learning-rate schedule
  loss.py              L1 + D-SSIM
  model.py             Gaussians container, SfM and random init
  data/                COLMAP readers, scene loading, samplers
  rasterizer/          projection, SH color, tiling, compositing, render()
  assisted/            AI-assisted, non-core tooling (viz, export)
configs/               per-run YAML overrides
data/                  datasets (not in git)
runs/                  one folder per training run (not in git)
tests/                 pytest tests; tests/visual/ holds scripts that save images
scripts/               environment and data helpers
```

## Setup
PyTorch is **not** a dependency in `pyproject.toml`: it is installed separately for each platform.
Python 3.12+ is required.

### macOS (development)
Apple Silicon, MPS backend.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -e ".[dev]"
python scripts/check_env.py
```

### Windows 11 + ROCm (training)
RX 9070 XT, using AMD's native PyTorch-on-Windows builds. **AMD's ROCm-for-Radeon Windows
documentation is the source of truth** for versions and download locations; nothing is
pinned here because those change.

1. Manually install AMD's PyTorch-on-Windows driver package (Adrenalin edition that
   supports PyTorch), following AMD's docs.
2. Create a venv with the **specific Python version AMD's wheels require** (check the docs),
   then install PyTorch (and torchvision, if you need the `eval` extra) exactly as AMD's
   ROCm-for-Radeon Windows docs say. Do **not** use the pytorch.org install selector.
3. Install the package and verify:

```powershell
pip install -e ".[dev]"
python scripts\check_env.py
```

ROCm builds use PyTorch's `cuda` device name, so training configs on this machine use
`device: cuda`.

### Optional extras
- `dev`: `pytest` and `pytorch-msssim` (reference SSIM for the loss tests).
- `eval`: `lpips` for test-set metrics. It depends on torchvision, so install a torchvision
  matching your PyTorch build first, then `pip install -e ".[eval]"`.

## Data
Mip-NeRF 360 (the release already includes `images_8`):

```bash
bash scripts/download_mipnerf360.sh            # macOS
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\download_mipnerf360.ps1   # Windows
```

Expected layout (only `sparse/0` and `images_8` are needed for 8× runs):

```
data/mipnerf360/<scene>/
  sparse/0/        cameras.bin, images.bin, points3D.bin
  images_8/
```

## Configs
`TrainConfig` in `src/splat/config.py` holds every setting with a default. Each YAML file in
`configs/` holds only what that run changes; unknown keys raise an error naming them.

- Required: `scene` (path under `data/`, e.g. `mipnerf360/bonsai`) and `run_name`.
- Write floats with a decimal point (`1.0e-4`, not `1e-4`), or PyYAML reads them as strings.
- `fixed_view: <index>` trains on one view (single-image fit); leave it out to sample every
  training view in shuffled order.
- `device`: `cpu`, `mps` (Mac) or `cuda` (NVIDIA or ROCm).

| Config | Purpose |
| --- | --- |
| `configs/fit.yaml` | Single-image fit, SfM init, 300 iterations |
| `configs/dev.yaml` | Full trainer, 7k iterations |
| `configs/final.yaml` | Full trainer, 30k iterations |

## Command reference
Run everything from the repository root.

### Training

```
splat-train --config <config.yaml> [--run-name <name>]
python -m splat.trainer --config <config.yaml> [--run-name <name>]
```

- `--config` (required): path to a YAML file in `configs/`.
- `--run-name`: overrides `run_name` from the YAML. Useful for smoke tests and reruns.
- The run folder `runs/<run_name>/` must not already exist; pick a new name or delete it.

Examples:

```bash
splat-train --config configs/fit.yaml --run-name smoke1
splat-train --config configs/dev.yaml
```

### Before/after render comparison (AI-assisted viz)

```
python -m splat.assisted.compare_fit --run <runs/name> [--split train|test] [--view <index>] [--device <device>] [--show]
```

- Saves `compare_<split>_<view>.png` in the run folder: ground truth, before training,
  after training, and the difference between the two renders.
- `--view` defaults to `fixed_view` for train, else 0. `--show` also opens a window.

### PLY export for external viewers (AI-assisted export)

```
python -m splat.assisted.to_ply --run <runs/name> [--out <path.ply>] [--min-opacity <alpha>]
```

- Writes `point_cloud.ply` in the run folder (standard 3DGS layout), for SuperSplat,
  Blender 3DGS add-ons and similar viewers.
- `--min-opacity` drops faint Gaussians for viewing only (e.g. `0.005`).

### Tests

```
pytest                                  # all tests in tests/
pytest tests/<test_file>.py -q          # one file
pytest tests/<test_file>.py -k <name>   # tests matching a name
python tests/visual/<script>.py         # visual checks; images go to runs/debug/
```

### Environment and data helpers

```
python scripts/check_env.py
bash scripts/download_mipnerf360.sh
powershell -ExecutionPolicy Bypass -File scripts\download_mipnerf360.ps1
```

## Run outputs
Each run writes `runs/<run_name>/`:

| File | Contents |
| --- | --- |
| `config.yaml` | Fully resolved config (defaults plus overrides) |
| `log.csv` | One row per log interval: `iteration, loss, l1, ssim, n_gaussians, s_per_it, n_pairs, sh_degree, xyz_lr` |
| `gaussians.pt` | Final Gaussian parameters (CPU tensors) and SH degrees |
| `compare_*.png` | Written by `compare_fit` |
| `point_cloud.ply` | Written by `to_ply` |

`loss`, `l1` and `ssim` are means over the log interval; `s_per_it` is wall time per
iteration after a device sync (ignore the first interval, which includes warm-up).
`n_pairs` is empty for the dense renderer.

## Splatted Scenes
1. Bonsai at 1/8 resolution, converted to ply and uploaded to Supersplat, viewable here: https://superspl.at/scene/3a9ab016
2. Garden at 1/4 resolution, converted to ply and uploaded to Supersplat, viewable here: https://superspl.at/scene/68b498f7

Both scenes took about 7-8 hours on an AMD Radeon 9070xt, with checkpointing on. Bonsai averaged 5.7-6 GB of vram with ~206k Gaussans, and Garden 7-8 GB with ~130k.   