# Status

_Last updated: 2026-11-27_

## Next deadline
- **Dec 7**: final submission (code + paper, weighted equally).

## State
- Implemented (human-written): COLMAP binary parsing, scene loading with train/test split,
  `Gaussians` model with SfM/random init, SH evaluation, per-view projection (means2d, conics,
  radii, depths, colors, opacities). Smoke-tested on bonsai@8× via tests/visual/project_smoke.ipynb.
- Not started (stubs): tile binning/sort, compositing, loss, trainer, densification, eval, all
  extensions, config loading. See docs/CODEBASE_OVERVIEW.md for details.
- configs/dev.yaml and configs/final.yaml exist; `learning_rates` is still empty (author fills in).
- Platforms: develop on this Mac (Apple Silicon, MPS); train on a Windows 11 PC (RX 9070 XT,
  AMD PyTorch-on-Windows/ROCm). There is no Linux machine.
- Mac env: done (.venv, torch with MPS, `pip install -e .`, check_env passes).
- Windows env: not confirmed set up as of the last status note.

## Next steps
- Tile binning + depth sort, then the front-to-back compositor → first full render
- First seconds/iteration measurement at 8× on one scene
- Correctness gates: gradcheck on a tiny scene; compare forward render against gsplat

## Open questions
- Professor feedback on course fit and on AI-assisted Triton (none yet)
- Final numeric targets (set after the vanilla baseline)
