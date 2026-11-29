# Codebase Overview

_Snapshot as of 2026-11-27 (commit `db62cce`). Describes what exists in the repo; for goals,
deadlines and planned extensions see [CONTEXT.md](CONTEXT.md), for progress see [STATUS.md](STATUS.md)._

## What this is
A 3D Gaussian Splatting (3DGS) trainer in plain PyTorch, with a hand-written differentiable
rasterizer (no CUDA/Triton kernels), built as an individual Fall 2026 AI course project.
Target dataset is Mip-NeRF 360 with its provided COLMAP reconstructions.

**Read [CLAUDE.md](../CLAUDE.md) before touching anything.** Everything under `src/splat/`
(except `src/splat/assisted/`) and `tests/` must be human-written by the author. AI
assistance is limited to `src/splat/assisted/`, `scripts/`, and docs like this one.

## Current state at a glance

| Stage | Status |
|---|---|
| COLMAP binary parsing | Done (`data/colmap.py`) |
| Scene loading (images, intrinsics, poses, train/test split) | Done (`data/scene.py`) |
| Gaussian parameter container + SfM/random init | Done (`model.py`) |
| Spherical-harmonics color evaluation (deg 0–3) | Done (`rasterizer/sh.py`) |
| Projection: 3D → 2D means, covariances, conics, radii, colors | Done (`rasterizer/project.py`) |
| Tile binning + depth sort | Not started (`rasterizer/tiles.py` is a stub) |
| Alpha compositing | Not started (`rasterizer/composite.py` is a stub) |
| Loss, trainer, densification | Not started (stubs) |
| Evaluation (metrics, test rendering) | Not started (stubs) |
| Extensions (`ext/*`) | Not started (stubs) |
| Config loading | None: YAML configs exist but nothing reads them yet |

So the pipeline currently goes **disk → Scene → Gaussians → Projected**. Nothing produces a
rendered image or a gradient step yet.

## Repository layout

```
configs/            dev.yaml (7k iters), final.yaml (30k iters); learning_rates still empty
data/               (gitignored) Mip-NeRF 360 scenes, e.g. data/mipnerf360/bonsai/
docs/               CONTEXT (plan), STATUS (progress), AI_USAGE (AI log), this file
paper/, reports/    human-written prose only (empty)
runs/               training outputs (empty)
scripts/            AI-assisted: check_env.py, download_mipnerf360.{sh,ps1}
src/splat/
  data/             colmap.py, geometry.py, scene.py, dataset.py (stub)
  model.py          Gaussians dataclass + initialization
  rasterizer/       structs.py, sh.py, project.py, tiles.py (stub), composite.py (stub)
  loss.py, trainer.py, densify.py   stubs
  eval/             metrics.py, render_test.py (stubs)
  ext/              importance, view_sampling, pruning, error_cache, tile_skip, lod (stubs)
  assisted/         AI-assisted area: lustre/, video/ (empty packages)
tests/
  test_model.py     script-style smoke check of random init (no assertions)
  visual/project_smoke.ipynb   end-to-end load → init → project → scatter plot
```

Every core file starts with a `# HUMAN-WRITTEN (core)` header, and every assisted file starts
with `# AI-ASSISTED (non-core)`.

## Data flow (implemented portion)

```
cameras.bin / images.bin / points3D.bin        images_8/*.JPG
        │  data/colmap.py (struct parsing → dicts)     │
        └──────────────┬───────────────────────────────┘
                       ▼
           data/scene.py: load_scene()  ──►  Scene{views, test_views, points3D, colors, extent}
                       │
                       ▼
           model.py: Gaussians.from_sfm(points3D, colors)  ──►  Gaussians (leaf tensors, requires_grad)
                       │
                       ▼
           rasterizer/project.py: project(gaussians, view)  ──►  Projected namedtuple
                       │
                       ▼
           [TODO] tiles.py → composite.py → RenderOutput → loss → optimizer step
```

## Module details

### `data/colmap.py`
Readers for COLMAP's binary sparse model built on `struct.unpack_from`, with a running byte
offset:
- `read_camera_data(path)` returns `{camera_id: {model_id, width, height, params}}`. The parameter
  count per camera model comes from `CAMERA_MODEL_PARAMS` (all 11 COLMAP models).
- `read_image_data(path)` returns `{image_id: {quaternion (w,x,y,z), translation, camera_id, name, num_keypoints}}`.
  It skips over the 2D keypoints.
- `read_point3D_data(path)` returns `{point3D_id: {position, color (0–255), track_length}}`. It skips error and track data.

Each reader checks that the final offset equals the buffer length, which catches format drift.
The file header also has the author's notes on what the intrinsics mean.

### `data/geometry.py`
- `quat_to_rotmat(q)` converts `(..., 4)` quaternions in w,x,y,z order to `(..., 3, 3)` rotation
  matrices and normalizes the input first. It is used for COLMAP poses and for Gaussian
  rotations.
- `camera_center(R, t)` returns the world-space camera center `C = -Rᵀt`.

### `data/scene.py`
Defines two dataclasses:
- `View`: `name`, `image` (H×W×3 float32 in [0,1]), `width`, `height`,
  `params = (fx, fy, cx, cy)` already rescaled to the loaded image resolution, `R`/`t`
  (world→camera, float32), and `C` (camera center).
- `Scene`: `views` (train), `test_views`, `points3D` (N×3), `colors` (N×3, **still 0–255**),
  and `extent`.

`load_scene(folder, downsample=8, eval_split=True, device="cpu")` does the following:
- picks `images/`, `images_2/`, `images_4/` or `images_8/`
- reads `sparse/0/*.bin` and sorts images by filename
- computes poses in float64, then casts each view to float32
- eagerly loads every image onto `device`
- supports only the SIMPLE_PINHOLE and PINHOLE camera models (other models raise)
- holds out every 8th image (index 0, 8, 16, …) for test. The interval is hard-coded and doesn't
  read `test_holdout_every` from config.
- sets `extent` to 1.1 × the maximum distance from the camera centroid to any camera. This is
  the scene-scale reference that densification will use.

`dataset.py` is an empty stub, intended for a view sampler or iterator.

### `model.py`
`Gaussians` is a `@dataclass(slots=True, kw_only=True, eq=False)` that holds the raw, unconstrained
parameters as separate leaf tensors, so they can go into separate Adam parameter groups:

| Field | Shape | Activation (property) |
|---|---|---|
| `xyz` | N×3 | — |
| `log_scales` | N×3 | `scale` = `exp` |
| `quats_raw` | N×4 (w,x,y,z) | `rotation` = L2-normalize |
| `opacity_logits` | N×1 | `opacity` = `sigmoid` |
| `features_DC` | N×1×3 | — (SH band 0) |
| `features_rest` | N×((d+1)²−1)×3 | — (SH bands 1..d) |
| `SHdegree_active`, `SHdegree_max` | int | active degree ramps 0→max during training (planned) |

`GAUSSIAN_FIELDS` lists the field names. `N` is a property.

`validate()` runs from `__post_init__`. It checks that every field is a tensor and a leaf, and that
all fields share N, have the expected trailing shapes, and use the same dtype and device. It also
checks `0 ≤ active ≤ max ≤ 3`. **Implication:** if densify or prune rebuilds tensors, the
results must be fresh leaf tensors, or construction will fail.

Constructors:
- `from_sfm(xyz, rgb, max_sh_degree=3, ...)` follows the standard 3DGS init. The DC term is set from
  `(rgb/255 − 0.5)/C0`, higher SH bands start at zero, and scales are isotropic with radius equal
  to the RMS distance to the 3 nearest neighbours. Rotation starts as identity and opacity as 0.1.
  The tensors are built under `no_grad`, then `requires_grad_()` is turned on.
- `from_random(n, bbox_min, bbox_max, seed=42, ...)` draws seeded uniform positions and random
  colors in a box, then passes them to `from_sfm`. It is meant for the random-vs-SfM ablation.

`knn_mean_squared_dist(points, k=3, B=512)` is a chunked brute-force kNN (`cdist` + `topk`)
with O(N²) work in total, but bounded memory per chunk. It clamps at 1e-7 so the log stays finite.

### `rasterizer/structs.py`
Defines the namedtuple contracts between rasterizer stages:
- `Projected(means2d, conics, depths, radii, colors, opacities)` is the output of `project`.
- `RenderOutput(image, final_T, means2d, radii, contrib)` is the planned compositor output.
  `final_T` holds the per-pixel residual transmittance. `contrib` is for the importance
  accumulator (Σ α·T) that the extensions depend on.

### `rasterizer/sh.py`
Holds the SH basis constants `C0..C3` (from the reference 3DGS code) and
`eval_sh_degree(degree, coeffs, dirs)`. The function takes coeffs N×K×3 with K ≥ (degree+1)²
and unit view directions N×3. It returns RGB values, offset by +0.5 and clamped at 0 (no upper
clamp).

### `rasterizer/project.py`
Contains the per-view projection stage, made of small, separately testable functions that are
fully vectorized over N:

1. `covariance_3d(scale, rotation)` computes Σ = R S Sᵀ Rᵀ (N×3×3).
2. `world_to_camera(xyz, R, t, near=0.2)` returns camera-space positions, a `valid` mask
   (z > near) and a `z_safe` depth clamped to `near`. The clamp prevents division blow-ups in later
   stages for culled Gaussians.
3. `project_means(...)` does the pinhole projection to pixel coordinates (u, v).
4. `jacobian(...)` returns the 2×3 perspective Jacobian (N×2×3). It clamps x/z and y/z to 1.3×
   the half-FOV, like the reference implementation, so off-screen Gaussians don't produce huge
   footprints.
5. `covariance2d(J, R_view, cov3d)` computes Σ' = (J W) Σ (J W)ᵀ and adds 0.3 to the diagonal
   (the standard low-pass/anti-aliasing dilation). It returns `sxx, sxy, syy`.
6. `conic_and_radius(...)` returns the conic (inverse 2D covariance) and an integer screen
   radius equal to ⌈3√λ_max⌉. The radius is set to 0 for Gaussians that are behind the camera,
   have a non-positive determinant, or fall off-screen. The radius is computed under `no_grad`,
   since it only bounds tiles.
7. `project(gaussians, view, near=0.2)` checks that the view and the Gaussians share dtype and
   device, runs steps 1–6, evaluates SH colors from the camera-to-Gaussian direction, and returns
   `Projected`.

**Convention:** `radii > 0` means the Gaussian is visible and should be rasterized. All N rows are
kept rather than filtered out, so gradients stay index-aligned with the parameters.

### Stubs (header only)
`rasterizer/tiles.py`, `rasterizer/composite.py`, `loss.py`, `trainer.py`, `densify.py`,
`eval/metrics.py`, `eval/render_test.py`, `data/dataset.py`, and all of `ext/`. Their intended
designs are in [CONTEXT.md](CONTEXT.md): 16×16 tiles, a front-to-back composite with no Python
loop over tiles, L1 + 0.2·D-SSIM loss, Adam with per-group learning rates, an SH degree ramp every
1000 iterations, and adaptive density control during the first half of training.

## Testing
- `tests/test_model.py` is a script, not a pytest test: it has no test functions and no
  asserts. It prints elementwise comparisons of two `from_random` clouds built with the same seed.
  It also edits `sys.path` by hand, which `pip install -e .` makes unnecessary.
- `tests/visual/project_smoke.ipynb` loads `bonsai` at 8×, initializes from SfM, projects
  `views[0]`, prints timings, asserts output shapes and finiteness, and saves a scatter overlay
  of the visible projected centers on the ground-truth image to `runs/debug/project_smoke.png`.
  The path is relative to the notebook's working directory, which is why a copy is committed
  under `tests/visual/runs/`. The plotting cell is marked as Claude-written.
- There is no gradcheck yet and no gsplat comparison yet. Both are planned
  correctness gates (see CONTEXT.md → Evaluation).

## Environment and tooling
- Python ≥ 3.10, installed with `pip install -e .` (src layout, package name `splat`).
- **PyTorch is not in `pyproject.toml`.** Install it separately for each platform: MPS on the Mac
  for development, AMD ROCm-on-Windows on the RX 9070 XT for training. See the README.
- `scripts/check_env.py` checks the torch install and backend, and runs a float64 gradcheck on CPU.
- `scripts/download_mipnerf360.{sh,ps1}` fetches the dataset into `data/mipnerf360/`.
- `.vscode/launch.json` holds debug configurations.

## Conventions worth knowing
- **Coordinates:** COLMAP world→camera (`x_cam = R·x_world + t`), camera looks down +z, image
  y points down. Pixel centers sit at +0.5 (the COLMAP convention).
- **Quaternions** are always (w, x, y, z).
- **Dtype/device:** `Scene` tensors are float32 on the `device` given to `load_scene`.
  `project` raises an error if the view and the Gaussians differ in dtype or device.
- **Colors:** `Scene.colors` is 0–255. `from_sfm` handles the /255. Rendered colors are in [0, 1].
- **Raw vs. activated parameters:** the optimizer sees raw fields, and the rasterizer reads the
  activated properties (`scale`, `rotation`, `opacity`).
