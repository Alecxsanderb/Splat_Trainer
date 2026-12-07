# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import torch
import torch.utils.checkpoint

from splat.rasterizer.structs import RenderOutput, Projected
from splat.rasterizer.tiles import TILE, bin_and_sort

ALPHA_MIN = 1/255
ALPHA_MAX = 0.99
T_MIN = 1e-4

def pixel_centers(H, W, *, dtype, device):
    """
    Creates a 2D tensor of x, y pixel coordinates for a given image size.
    Args:
        H: height
        W: width
        dtype: data type; keyword only
        device: device type; keyword only
    Returns:
        (H*W, 2) tensor of pixel coordinates
    """
    # create 1D tensors of row and column indicies
    rows = torch.arange(H, dtype=dtype, device=device)
    cols = torch.arange(W, dtype=dtype, device=device)

    # combine into coordinate grid, offset by 0.5 to be the center of the pixels
    i, j = torch.meshgrid(rows, cols, indexing="ij")
    pix = torch.stack((j + 0.5, i + 0.5), dim=-1)

    # flatten into a list of coordinates (2D tensor of shape H*W, 2)
    pix = pix.reshape(-1, 2)

    return pix

def tile_pixels(H, W, *, dtype, device):
    """
    Produces pixels in a tiled tensor layout.
    Args:
        H: height
        W: width
        dtype: data type
        device: device type
    Returns:
        tiled pixel grid
        a mask of pixels to not be rendered (padding at edges of image)
    """
    Tx = (W + (TILE - 1)) // TILE
    Ty = (H + (TILE - 1)) // TILE
    T = Tx * Ty

    Hp = Ty * TILE
    Wp = Tx * TILE

    grid = pixel_centers(Hp, Wp, dtype=dtype, device=device)
    grid = grid.reshape(Ty, TILE, Tx, TILE, 2)

    # tiled pixels
    pix = grid.permute(0, 2, 1, 3, 4).reshape(T, (TILE * TILE), 2)

    # valid mask
    valid = (pix[..., 0] < W) & (pix[..., 1] < H)

    return pix, valid



# renders actual Gaussians, opacity, color, and shape on-screen
# can accept both tiled and dense versions of the render
# B is the id of the tile, K are the Gaussians in the current chunk (chunks are front to back across the scene)
# Essentially this function computes the contribution of the Gaussians in one chunk to each pixel.
# It is called multiple times to compute all chunks and therefore all Gaussians, on each call adding
# that chunk's contribution to the current total. The dense compositor has B=1, while the tiled is
# more dynamic. Sorting, chunking, and tiling are all handled by the caller; i.e the composite_dense()
# and composite_tiled() functions.
def _blend_chunk(
        means2d, 
        conics, 
        opacities, 
        colors, 
        entry_valid, 
        pix, 
        T_run, 
        *, 
        done, 
        exact=False
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor
        ]:
    """
    Computes the color at each pixel for one chunk of Gaussians. This works across the tiled and dense compositors,
    and should only be called by those two methods. Requires Gaussians and pixels to be chunked and tiled beforehand,
    and is looped by the caller to render a full image. 
    Args:
        means2d: (BxKx2, float) gathered 2D centers (x, y) in pixels, depth-sorted along K
        conics:	(BxKx3, float) A, B, C
        opacities: (BxK, float) activated opacity
        colors:	(BxKx3, float) RGB in [0, 1] units
        entry_valid: (BxK, bool) false for padding slots
        pix: (BxPx2, float) pixel centers (x, y), +0.5 convention
        T_run: (BxP, float) transmittance remaining before this chunk
        done: (BxP, bool) pixel already early-terminated
        exact: (keyword-only bool) disables the 1/255 cutoff, the 0.99 clamp and early termination
    Returns:
        rgb_add: (BxPx3)
        T_run_new: (BxP)
        done_new: (BxP)
        w_entry: (BxK)
    """
    # split x and y for means and pixels into separate tensors
    # slicing means2d like this is equivalent to [:, ;, 0], removing the last dimension
    means_x = means2d[..., 0]
    means_y = means2d[..., 1]

    # same slicing convention as above
    pix_x = pix[..., 0]
    pix_y = pix[..., 1]


    # This whole section is computing the Mahalanobis distance from each pixel to each
    # relevant Gaussian (defined as Gaussians belonging to the same tile as the pixel).

    # the pixel offset; how far each pixel is from each relevant Gaussian
    # dimensions added with the None keyword to broadcast correctly
    dx = pix_x[:, None, :] - means_x[:, :, None]
    dy = pix_y[:, None, :] - means_y[:, :, None]

    # the three entries of each Gaussian's conic (see splat.rasterizer.project() docstring for details)
    A, B, C = conics.unbind(-1)

    # adding a trailing dimension to each for broadcasting purposes
    A = A[..., None]
    B = B[..., None]
    C = C[..., None]

    # the actual computation of the Mahalanobis squared distance
    # from one pixel to one Gaussian, the equation is:
    # d^2 = A(pix_x - means_x)^2 + 2B(pix_x - means_x)(pix_y - means_y) + C(pix_y - means_y)^2

    # we use -0.5 * the Mahalanobis squared distance to calculate the color at each pixel
    # I'm honestly not exactly sure why -0.5 * squared Mahalanobis distance, but 3DGS does it
    # and from what I do understand it's necessary for the rendering technique to work
    power = -0.5 * (A * dx **2 + C * dy **2) - B * dx * dy

    # clamping is a guard against infinite gradients in autograd
    power_safe = power.clamp(max=0)
    # alpha is the opacity of each Gaussian at each pixel
    alpha = opacities[..., None] * torch.exp(power_safe)

    # non-exact is default and the mode used in practice
    # it implements a few cutoffs to improve performance, but realistically they look the same
    # specifically, it stops blending once a Gaussian's transmittance is below 1e-4,
    # clamps alpha to 0.99 and below, and renders alphas below 1/255 as 0
    if not exact:
        alpha = alpha.clamp(max=ALPHA_MAX)
        alpha = torch.where(alpha >= ALPHA_MIN, alpha, 0.0)

    # in the tiled compositor, some tiles will run out of Gaussians before others
    # the remaining slots are filled with Gaussian 0 in the compositor to keep the tensors rectangular,
    # and here they are masked out so the placeholders aren't rendered
    mask = entry_valid[..., None] & (power <= 0)
    alpha = torch.where(mask, alpha, 0.0)

    # this is the blending cutoff mentioned earlier
    if not exact:
        with torch.no_grad():
            test = T_run[:, None, :] * torch.cumprod(1 - alpha, dim=1)
            keep = (test >= T_MIN) & ~done[:, None,:]
            done_new = done | ((~keep).any(dim=1))
            
        alpha = torch.where(keep, alpha, 0.0)
    else: # exact
        done_new = done

    # the light left after each Gaussian, as a product along the k-axis (front to back)
    Tl_incl = torch.cumprod(1 - alpha, dim=1)
    # the light reaching each Gaussian
    Tl_excl = torch.cat((torch.ones_like(Tl_incl[:, :1]), Tl_incl[:, :-1]), dim=1)

    # each Gaussian's share of each pixel
    w = alpha * T_run[:, None, :] * Tl_excl

    # each pixel's added color, sum over k of w * that Gaussian's color
    rgb_add = torch.bmm(w.transpose(1, 2), colors)
    # the light left at each pixel after the whole chunk
    T_run_new = T_run * Tl_incl[:, -1, :]

    # this is to measure a Gaussian's contribution to the final image
    # it's a statistic that may be used for optimization later, but it doesn't contribute
    # to the rendering or autograd process, so it's detached
    w_entry = w.detach().sum(dim=2)

    return rgb_add, T_run_new, done_new, w_entry



def composite_dense(
        proj: Projected,
        H,
        W,
        bg,
        *,
        K=64,
        exact=False,
        checkpoint=False,
        return_contrib=False
    ) -> RenderOutput:
    """
    Dense compositor of an image. Dense means the screen is not tiled, so every pixel checks every Gaussian for their contribution
    to the color of that pixel, unless its transmittance is already near 0. The tiled version should render several times faster,
    but this is good to compare against.
    Args:
        proj: the output of project(); all the info about how Gaussians are drawn on screen
        H: height of the view
        W: width of the view
        K: the chunk size for _blend_chunk()
        exact: see _blend_chunk() docstring
        checkpoint: whether to use pytorch checkpointing
        return_contrib: toggle for whether the contribution of each Gaussian should be tracked; only used for potential optimizations
    Returns:
        RenderOutput:
                "image",   H x W x 3, rgb values per pixel
                "final_T", H x W, the remaining transmittance for each pixel
                "means2d", N x 2, float
                "radii",   N, int32
                "contrib"  N, defaults to None
    """

    device = proj.means2d.device
    dtype = proj.means2d.dtype

    # find Gaussians on screen and sort by depth
    ids = torch.nonzero(proj.radii > 0).squeeze(1)
    depths = proj.depths[proj.radii > 0]
    depths_sorted = torch.argsort(depths, stable=True)

    ids = ids[depths_sorted]

    # visible count of Gaussians
    n = ids.shape[0]
    # total count of Gaussians
    N = proj.means2d.shape[0]

    pix = pixel_centers(H, W, dtype=dtype, device=device)[None] # shape is 1xPx2
    P = pix.shape[1]

    T_run = torch.ones(1, P, dtype=dtype, device=device)
    done = torch.zeros(1, P, dtype=torch.bool, device=device)
    rgb = torch.zeros(1, P, 3, dtype=dtype, device=device)
    if return_contrib:
        contrib = torch.zeros(N, dtype=dtype, device=device)
    else:
        contrib = None

    for start in range(0, n, K):
        chunk = ids[start:start+K]

        means2d = proj.means2d[None, chunk]
        conics = proj.conics[None, chunk]
        opacities = proj.opacities[None, chunk]
        colors = proj.colors[None, chunk]

        valid_mask = torch.ones(1, chunk.numel(), dtype=torch.bool, device=device)

        if not checkpoint:
            rgb_add, T_run, done, w_entry = _blend_chunk(
                means2d,
                conics,
                opacities,
                colors,
                valid_mask,
                pix,
                T_run,
                done=done,
                exact=exact
            )
        else:
            rgb_add, T_run, done, w_entry = torch.utils.checkpoint.checkpoint(
                _blend_chunk,
                means2d,
                conics,
                opacities,
                colors,
                valid_mask,
                pix,
                T_run,
                done=done,
                exact=exact,
                use_reentrant=False
            )

        rgb = rgb + rgb_add
        if return_contrib:
            contrib.index_add_(0, chunk, w_entry[0])

    bg = torch.as_tensor(bg, dtype=dtype, device=device)
    image = rgb[0] + T_run[0][:, None] * bg
    final_T = T_run[0]

    return RenderOutput(
            image=image.reshape(H, W, 3),
            final_T=final_T.reshape(H, W),
            means2d=proj.means2d,
            radii=proj.radii,
            contrib=contrib
    )
            

# TODO: finish comments
# TODO: finish docstring
def composite_tiled(
        proj: Projected, 
        H, 
        W, 
        bg, 
        *, 
        K=64, 
        exact=False, 
        checkpoint=False, 
        return_contrib=False
    ) -> RenderOutput:
    """
    Tiled compositor of an image. Tiled means the screen is divided into tiles and
    those tiles store lists of the Gaussians that overlap with them. This way, 
    a pixel only needs to check the Gaussians in its tile to render.
    Args:
        proj: the output of project(); all the info about how Gaussians are drawn on screen
        H: height of the view
        W: width of the view
        bg: background color
        K: the chunk size for _blend_chunk()
        exact: see _blend_chunk() docstring
        checkpoint: whether to use pytorch checkpointing
        return_contrib: toggle for whether the contribution of each Gaussian should be tracked; only used for potential optimizations
    Returns:
        RenderOutput:
                "image",   H x W x 3, rgb values per pixel
                "final_T", H x W, the remaining transmittance for each pixel
                "means2d", N x 2, float
                "radii",   N, int32
                "contrib"  N, defaults to None
    """
    # device, dtype, and number of Gaussians (N)
    device = proj.means2d.device
    dtype = proj.means2d.dtype

    N = proj.means2d.shape[0]

    # get gid-tile pairs
    gauss_ids, ranges, M = bin_and_sort(proj.means2d, proj.radii, proj.depths, H, W)

    # get the tiled pixels
    pix, valid = tile_pixels(H, W, dtype=dtype, device=device)

    # number of tiles
    T = pix.shape[0]

    # number of tiles across the screen horizontally and vertically
    Tx = (W + (TILE - 1)) // TILE
    Ty = (H + (TILE - 1)) // TILE

    # loop bounds
    starts = ranges[:, 0]
    ends = ranges[:, 1]
    lengths = ends - starts

    max_len = int(lengths.max())
    n_chunks = (max_len + K - 1) // K

    # initial state
    T_run = valid.to(dtype)
    done = ~valid
    rgb = torch.zeros(T, (TILE * TILE), 3, device=device, dtype=dtype)
    slot = torch.arange(K, device=device)

    # unused
    if return_contrib:
        contrib = torch.zeros(N, device=device, dtype=dtype)
    else:
        contrib = None

    # loop
    for c in range(n_chunks):
        idx = starts[:, None] + c * K + slot[None, :]
        entry_valid = idx < ends[:, None]

        # safeguard against tiles at the end of gauss_ids
        # if those tiles have less Gaussians than the maximum, we run the risk
        # of pointing to indicies past M, so this guards against that
        idx_safe = torch.where(entry_valid, idx, 0)

        # get gids that are on-screen
        gids = gauss_ids[idx_safe]
        gids = torch.where(entry_valid, gids, 0)

        means2d = proj.means2d[gids]
        conics = proj.conics[gids]
        opacities = proj.opacities[gids]
        colors = proj.colors[gids]

        if not checkpoint:
            rgb_add, T_run, done, w_entry = _blend_chunk(
                means2d,
                conics,
                opacities,
                colors,
                entry_valid,
                pix,
                T_run,
                done=done,
                exact=exact
            )
        else:
            rgb_add, T_run, done, w_entry = torch.utils.checkpoint.checkpoint(
                _blend_chunk,
                means2d,
                conics,
                opacities,
                colors,
                entry_valid,
                pix,
                T_run,
                done=done,
                exact=exact,
                use_reentrant=False
            )

        rgb = rgb + rgb_add
        if return_contrib:
            contrib.index_add_(0, gids.reshape(-1), (w_entry * entry_valid).reshape(-1))

    # add background color
    bg = torch.as_tensor(bg, dtype=dtype, device=device)
    image_tiles = rgb + T_run[..., None] * bg

    # undo the tiling
    image = image_tiles.reshape(Ty, Tx, TILE, TILE, 3).permute(0, 2, 1, 3, 4)
    image = image.reshape(Ty * TILE, Tx * TILE, 3)[:H, :W]

    final_T = T_run.reshape(Ty, Tx, TILE, TILE).permute(0, 2, 1, 3)
    final_T = final_T.reshape(Ty * TILE, Tx * TILE)[:H, :W]

    return RenderOutput(
        image=image,
        final_T=final_T,
        means2d=proj.means2d,
        radii=proj.radii,
        contrib=contrib,
        n_pairs=M
    )
        