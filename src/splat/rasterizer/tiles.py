# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import torch

# tile size
# tiles are squares; this is the length of one side in pixels
TILE = 16

def tile_rects(
        means2d: torch.Tensor, 
        radii: torch.Tensor, 
        Tx, 
        Ty
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor
        ]:
    """
    Finds the rectangle of tiles each Gaussian spans. The tiles overlaping the Gaussian are
    found by drawing a square with the radii value around the centroid.
    Args:
        means2d: centroids of Gaussians; where the centers are on screen
        radii: the maximum extent of each Gaussian's projection
        Tx: number of tiles accross the x axis
        Ty: number of tiles accross the y axis
    Returns:
        x_min: tensor of the minimum tile x-coordinate for each Gaussian
        y_min: tensor of the minimum tile y-coordinate for each Gaussian
        width: tensor of the widths of each Gaussian in tile coordinates
            (how many tiles the Gaussian covers, horizontally)
        count: tensor of the number of tiles each Gaussian overlaps
    """
    # slice pixel coordinates without grad
    u = means2d.detach()[..., 0]
    v = means2d.detach()[..., 1]

    # convert radii to same dtype as means2d
    r = radii.to(dtype=means2d.dtype, copy=True)

    # find the tiles each Gaussian belongs to
    x_min = torch.floor((u - r) / TILE).clamp(min=0, max=Tx).to(dtype=torch.int64)
    y_min = torch.floor((v - r) / TILE).clamp(min=0, max=Ty).to(dtype=torch.int64)

    x_max = torch.ceil((u + r) / TILE).clamp(min=0, max=Tx).to(dtype=torch.int64)
    y_max = torch.ceil((v + r) / TILE).clamp(min=0, max=Ty).to(dtype=torch.int64)

    # finds the width and height of the rectangle of tiles the Gaussian spans
    width = x_max - x_min
    height = y_max - y_min

    # total tiles covered by each Gaussian
    count = width * height
    count = torch.where(radii > 0, count, 0)

    return x_min, y_min, width, count



def expand_pairs(
        x_min: torch.Tensor, 
        y_min: torch.Tensor, 
        width, 
        count: torch.Tensor, 
        Tx
    ) -> tuple[
        torch.Tensor,
        torch.Tensor
    ]:
    """
    Creates two 1D tensors. tile is the tile id corresponding to each Gaussian-tile pair. gid is
    the Gaussian id of each Gaussian-tile pair. Both are of length M, which is the sum of the
    number of tiles each Gaussian covers.
    Args:
        x_min: minimum tile x-coordinate of each Gaussian
        y_min: minimum tile y-coordinate of each Gaussian
        width: the width of each Gaussian, in tile coordinates
        count: the total number of tiles each Gaussian spans
    Returns:
        gid: M-length tensor containing Gaussian ids of each Gaussian-tile pair
        tile: M-length tensor containing tile ids of each Gaussian-tile pair
    """
    N = x_min.shape[0] # number of Gaussians
    M = int(count.sum()) # number of Gaussian-tile pairs
    device = count.device

    # Gaussian ids repeated for each tile they cover
    # so if Gaussian G1 spans 4tiles and Gaussian G2 spans 2 tiles,
    # gid = [1, 1, 1, 1, 2, 2]
    gid = torch.repeat_interleave(torch.arange(N, device=device), count)

    # where each Gaussian's run starts
    # i.e. the index in gid where that Gaussian's id first appears
    offsets = torch.cumsum(count, 0) - count

    # each Gaussian-tile pair's position within its own run
    # arrange(M) creates a 1D tensor of 0 - (M-1), and repeat_interleave(offsets, count)
    # creates a 1D M-length tensor where each Gaussian's run is populated by the
    # offsets described above, so subtracting the offsets from arrage(M) yields
    # the position within the run
    k = torch.arange(M, device=device) - torch.repeat_interleave(offsets, count)

    # the width of each Gaussian indexed to each Gaussian-tile pair
    w = width[gid]

    # each Gaussian-tile pair's x and y coordinates
    tx = x_min[gid] + k % w
    ty = y_min[gid] + k // w

    # those coordinates converted to tile ids
    tile = ty * Tx + tx

    return gid, tile



def sort_pairs(
        gid: torch.Tensor, 
        tile: torch.Tensor, 
        depths: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor
    ]:
    """
    Groups Gaussian-tile pairs by tile, sorted by depth.
    Args:
        gid: Gaussian ids
        tile: tile ids
        depths: z values for each Gaussian
    Returns:
        gauss_ids: M-length tensor of gaussian ids, 
    """
    # sort Gaussian ids by depth
    d = depths[gid]
    order = torch.argsort(d, stable=True)

    # reorder gid and tile by depth
    gid = gid[order]
    tile = tile[order]

    # group by tile
    order = torch.argsort(tile, stable=True)

    gauss_ids = gid[order]
    tile_sorted = tile[order]

    return gauss_ids, tile_sorted


def tile_ranges(tile_sorted, T):
    """
    Find the range of indicies in the list of Gaussians belonging to each tile.
    In other words, a way of denoting the Gaussians that belong to each tile.
    Args:
        tile_sorted: an M-length sorted list of tile ids
        T: total number of tiles
    Returns:
        (T, 2) shape tensor where entry t holds start, end of that tiles run in
            gauss_ids
    """
    counts = torch.bincount(tile_sorted, minlength=T)
    ends = torch.cumsum(counts, 0)
    starts = ends - counts

    return torch.stack((starts, ends), dim=-1)



# TODO: finish docstring
# TODO: finish comments
def bin_and_sort(
        means2d: torch.Tensor, 
        radii, 
        depths, 
        H, 
        W
    ):
    """
    Finds the tiles each Gaussian belongs to. Sorts the Gaussians in each tile by depth
    within that tile.
    Args:
        means2d: Gaussian centroids
        radii: maximum extent of Gaussians
        depths: z axis values
        H: height of image
        W: width
    Returns:
        gauss_ids: M length tensor of Gaussian ids, grouped by tile and ordered by depth
            within that group
        ranges: the range of gauss_ids indicies corresponding to each tile. A Tx2 tensor
            indicating which portion of gauss_ids corresponds to that tile
        M: number of Gaussian-tile pairs
    """
    # compute tile grid size
    Tx = (W + (TILE - 1)) // TILE
    Ty = (H + (TILE - 1)) // TILE
    # number of tiles
    T = Tx * Ty
    with torch.no_grad():
        x_min, y_min, width, count = tile_rects(means2d=means2d.detach(), radii=radii, Tx=Tx, Ty=Ty)
        gid, tile = expand_pairs(x_min, y_min, width, count, Tx)
        gauss_ids, tile_sorted = sort_pairs(gid, tile, depths)
        ranges = tile_ranges(tile_sorted=tile_sorted, T=T)

    # number of Gaussian-tile pairs
    M = gauss_ids.numel()
    return gauss_ids, ranges, M


