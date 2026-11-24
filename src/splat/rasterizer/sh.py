# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import torch

##########################################################################################################
# I'm not well-versed in the exact math behind spherical harmonics so I won't claim to know exactly how
# these constants are derived, but I know it plays a role in normalizing the coefficients we find later,
# which prevents us from aquiring a value outside of the 0-255 range that rgb requires.
##########################################################################################################

# Zeroth through third order spherical harmonic basis constants.
# Defined in the official 3DGS reference code (utils/sh_utils.py), adapted from Plenoxels (svox2).
# Paper: Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field Rendering" (SIGGRAPH 2023)
C0 = 0.28209479177387814

C1 = 0.4886025119029199

C2 = [
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396
]

C3 = [
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435
]

##########################################################################################################
# This function is also heavily drawn from the 3DGS paper cited above.
# Its somewhat unavoidable since evaluating the spherical harmonics is going to be the same tensor-wise
# arithmetic no matter what, so I used the source as a reference to save time coding.
##########################################################################################################
def eval_sh_degree(degree, coeffs, dirs):
    """
    Evaluates the spherical harmonic functions from the given perspective to give the RGB values from that
    angle. Returns those values in an Nx3 tensor in the same RGB format as the training images.
    Args: 
        degree: an int from 0-3 (SHdegree_active)
        coeffs: Nx16x3. Index k picks the basis function and the last dimension is RGB
        dirs: Nx3 unit vectors, already normalized by the caller
    returns:
        A tensor of Nx3 view-dependent RGB values in the same [0, 1] units as the training images.
            Values are clamped at 0 but not above 1
    """

    if not coeffs.shape[1] >= (degree + 1)**2:
        raise ValueError(f"Coefficients are shape {coeffs.shape[1]} but should be at least {(degree + 1)**2}")

    result = C0 * coeffs[:, 0]

    if degree > 0:

        x = dirs[:, 0:1]
        y = dirs[:, 1:2]
        z = dirs[:, 2:3]
        result = (result - 
                C1 * y * coeffs[:, 1] +
                C1 * z * coeffs[:, 2] -
                C1 * x * coeffs[:, 3]
                )
        
        if degree > 1:

            xx= x * x
            yy= y * y
            zz= z * z

            xy = x * y
            yz = y * z
            xz = x * z

            result = (result +
                    C2[0] * xy * coeffs[:, 4] +
                    C2[1] * yz * coeffs[:, 5] +
                    C2[2] * (2.0 * zz - xx - yy) * coeffs[:, 6] +
                    C2[3] * xz * coeffs[:, 7] +
                    C2[4] * (xx - yy) * coeffs[:, 8]
                    )

            if degree > 2:

                result = (result +
                C3[0] * y * (3 * xx - yy) * coeffs[:, 9] +
                C3[1] * xy * z * coeffs[:, 10] +
                C3[2] * y * (4 * zz - xx - yy)* coeffs[:, 11] +
                C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * coeffs[:, 12] +
                C3[4] * x * (4 * zz - xx - yy) * coeffs[:, 13] +
                C3[5] * z * (xx - yy) * coeffs[:, 14] +
                C3[6] * x * (xx - 3 * yy) * coeffs[:, 15]
                )

    return torch.clamp(result + 0.5, min=0)