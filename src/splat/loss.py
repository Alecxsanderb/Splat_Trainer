# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import torch

import torch.nn.functional as F

WINDOW_SIZE = 11
SIGMA = 1.5
C1 = 0.01 ** 2
C2 = 0.03 ** 2

_WINDOW_CACHE = {}


def _gaussian_window(dtype, device):
    """
    Builds the WINDOW_SIZE x WINDOW_SIZE window of weights that sum to 1, heaviest at the center.
    Weights fall off exponentially, where the center is the top of a bell curve.
    Args:
        dtype: chosen data type
        device: chosen device type
    Returns:
        a 3x1xWINDOW_SIZExWINDOW_SIZE tensor of weights
    """
    # build key and check cache for window
    key = (device, dtype)
    if key in _WINDOW_CACHE:
        return _WINDOW_CACHE[key]

    # find each position's distance from the center pixel
    x = torch.arange(WINDOW_SIZE, dtype=dtype, device=device) - (WINDOW_SIZE // 2)

    # create bell-curve weights
    g = torch.exp(-x ** 2 / (2 * SIGMA ** 2))
    # normalize so they add up to 1
    g = g / g.sum()

    # broadcast into 2d
    # weights still sum to 1 because sum(g) * sum(g) = 1 * 1
    window_2d = g[:, None] * g[None, :]

    # reshape for conv2d later in the pipeline
    # results in 1x1xWINDOW_SIZExWINDOW_SIZE tensor
    window_2d = window_2d.reshape((1, 1, WINDOW_SIZE, WINDOW_SIZE))
    # expand so that there is one set of weights per color channel
    window_2d = window_2d.expand((3, 1, WINDOW_SIZE, WINDOW_SIZE)).contiguous()

    # cache window
    _WINDOW_CACHE[key] = window_2d

    return window_2d


def _blur(t, w):
    """
    Returns a tensor representing the input image, blurred such that each pixel is the Gaussian-
    weighted average of its WINDOW_SIZE x WINDOW_SIZE neighborhood.
    Args:
        t: an image tensor; 1x3xHxW 
        w: the 3x1xWINDOW_SIZE x WINDOW_SIZE window
    Returns:
        F.conv2d(t, w, padding=WINDOW_SIZE // 2, groups=3); 1x3xHxW
    """

    return F.conv2d(t, w, padding=WINDOW_SIZE // 2, groups=3)

def ssim_map(img1: torch.Tensor, img2: torch.Tensor):
    """
    Computes SSIM between a render and ground-truth image at every pixel.
    Structural Similarity Index is an image comparison technique first described in the paper below.
    It offers an objective metric of image similarity inspired by the human eye's sensitivity to
    structural differences. In practice, this is reflected by SSIM's ability to penalize blurry
    edges and textures. These qualities make it very useful for training a splat, where details
    are very important to the final result.

    Z. Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli,
    "Image Quality Assessment: From Error Visibility to Structural Similarity,"
    IEEE Transactions on Image Processing, vol. 13, no. 4, pp. 600-612, April 2004
    Args:
        img1: rendered image
        img2: ground-truth image
    Returns:
        a 1x3xHxW tensor of ssim at every pixel
    """
    # images are tensors of shape HxWx3
    # this changes them to 1x3xHxW, to match the window dims
    x = img1.permute(2, 0, 1)[None]
    y = img2.permute(2, 0, 1)[None]

    # window tensor of weights
    w = _gaussian_window(x.dtype, x.device)

    # replace each pixel with the weighted average of its neighborhood, per channel
    mu_x = _blur(x, w)
    mu_y = _blur(y, w)

    # find the local variance of render and ground-truth
    sigma_x2 = _blur(x * x, w) - mu_x ** 2
    sigma_y2 = _blur(y * y, w) - mu_y ** 2
    # find local covariance between render and ground-truth
    sigma_xy = _blur(x * y, w) - mu_x * mu_y

    # find luminance and contrast-structure factor
    # equation pulled from the paper in the docstring, section 3, formula 13
    num = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    den = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x2 + sigma_y2 + C2)

    return num / den


def ssim(img1, img2):
    """
    For most purposes the mean ssim is adequate, as the authors mention themselves:
    "In practice, one usually requires a single overall quality measure of the entire image."
    (Wang et al. 2004, p. 7)
    """
    return ssim_map(img1=img1, img2=img2).mean()


def loss_fn(render, gt, lam=0.2):
    """
    Final loss function. L1 loss is combined with SSIM to create the final loss function.
    As far as I can tell this is done because SSIM can be insensitive to absolute color
    in some situations (when luminance is high), and L1 doesn't penalize blurring as much.
    So using both in tandem somewhat negates both weaknesses.
    The equation was pulled from section 5 of Kerbl et al. 2023

    B. Kerbl, G. Kopanas, T. Leimkühler and G. Drettakis,
    "3D Gaussian Splatting for Real-Time Radiance Field Rendering," 
    ACM Transactions on Graphics, vol. 42, no. 4, article 139, July 2023 (SIGGRAPH 2023)
    Args:
        render: the rendered image
        gt: the ground-truth image
        lam: lambda, a scaling factor determining how much of the loss is L1 and SSIM
            defaults to 0.2, so L1 is weighted at 80% of the loss term and SSIM 20%.
    Returns:
        loss: combined loss value
        l1: the l1 loss
        s: the ssim loss
    """
    l1 = (render - gt).abs().mean()
    s = ssim(render, gt)
    loss = (1 - lam) * l1 + lam * (1 - s)

    return loss, l1, s