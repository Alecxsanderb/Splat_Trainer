# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import torch

from splat.data.scene import View
from splat.model import Gaussians

from splat.rasterizer.structs import RenderOutput
from splat.rasterizer.project import project
from splat.rasterizer.composite import composite_dense, composite_tiled

def render(
        gaussians: Gaussians,
        view: View,
        bg=(0, 0, 0),
        *,
        renderer="dense",
        K=64,
        exact=False,
        checkpoint=False,
        return_contrib=False
    ) -> RenderOutput:
    """
    Render the scene from a view. Can use the dense or tiled compositor.
    Args:
        gaussians: Gaussian cloud to render
        view: View to see the cloud from
        bg: background color; defaults to black (0, 0, 0)
        renderer: the type of renderer to use; defaults to dense
        K: chunk size for the renderer; defaults to 64
        exact: see _blend_chunk() docstring; defaults to False (should almost always be False)
        checkpoint: whether to use torch.utils.checkpoint.checkpoint(),
            saving memory but slowing computation; defaults to False
        return_contrib: whether to record Gaussian contribution to the render; defaults to False
    Returns:
        RenderOutput:
            "image",   H x W x 3, rgb values per pixel
            "final_T", H x W, the remaining transmittance for each pixel
            "means2d", N x 2, float
            "radii",   N, int32
            "contrib"  N, defaults to None
    """
    proj = project(gaussians=gaussians, view=view)

    if renderer == "dense":
        out = composite_dense(
                    proj=proj,
                    H=view.height,
                    W=view.width,
                    bg=bg,
                    K=K,
                    exact=exact,
                    checkpoint=checkpoint,
                    return_contrib=return_contrib
                )
    elif renderer == "tiled":
        out = composite_tiled(
                    proj=proj,
                    H=view.height,
                    W=view.width,
                    bg=bg,
                    K=K,
                    exact=exact,
                    checkpoint=checkpoint,
                    return_contrib=return_contrib
                )
    else:
        raise ValueError(f"Specified renderer was an invalid value: {renderer}")

    return out