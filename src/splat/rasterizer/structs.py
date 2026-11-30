# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import torch
from collections import namedtuple

Projected = namedtuple("Projected", [
    "means2d",  # Nx2, float
    "conics",   # Nx3, float: A, B, C
    "depths",   # N, float
    "radii",    # N, int32
    "colors",   # Nx3, float
    "opacities" # N, float
])

RenderOutput = namedtuple( "RenderOutput", [
    "image",   # H x W x 3
    "final_T", # H x W
    "means2d", # N x 2, float
    "radii",   # N, int32
    "contrib",  # N
    "n_pairs" # int | None
    ],
    defaults=(None,)
    )