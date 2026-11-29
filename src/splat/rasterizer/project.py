# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

import torch

from splat.data.scene import View, Scene
from splat.model import Gaussians
from splat.rasterizer.structs import Projected

from splat.data.geometry import quat_to_rotmat

from splat.rasterizer.sh import eval_sh_degree

# To render an image, Gaussians have their scale and rotation converted to a 3d
# covariance matrix, which expresses how far a gaussian extends in any direction.
# 
# They also have their coordinate converted to camera-relative coordinates, such
# that x and y are horizontal and vertical relative to the screen, and z is depth.
# Along the way, any Gaussians that are too close or behind the camera are marked
# invalid and have their z-values replaced with something 'safe'. More on that 
# in the world_to_camera docstring.
#
# Next, the center of all safe Gaussians is translated to a 2d pixel coordinate,
# denoting where the center is located on the screen. From the center, the 2d
# projection of the covariance matrix needs to be drawn. However, doing just a
# linear projection fails to account for offset from the center of the screen*.
# So we calculate the Jacobian for every gaussian in the field of view, which
# is used to apply a nonlinear stretch when projecting down into 2d.
#
# Finally, the image compositor needs the conic and radius of each Gaussian.
# Gaussian opacity is measured in sigma, or standard deviations. Each 
# 2d covariance matrix expresses how quickly the distribution falls off for
# its Gaussian. So to draw them on screen, the compositor will look at each
# pixel and (if it is in the Gaussian's radius) evaluate the Mahalanobois
# distance, which will tell it the opacity to scale by alpha (which is learned).
# To evaluate the Mahalanobois distance, the inverse of the 2d covariance is
# needed, which can be stored as Cx, Cy, and Cz, since it's symmetrical.
# During this step, we also mark any Gaussians whose 2d covariance has
# a negative determinant as invalid (this basically means they are flat
# or inverted, so we avoid drawing them).

# *Note: I found this difficult to understand, so I want to explain it
        # here. Imagine holding a long cylinder in front of your face such
        # that it is pointing directly away from you. From your perspective,
        # the cylinder appears to be a circle. Now if that cylinder is 
        # held in the same orientation, but a bit to the right, it will appear
        # differently. Instead of a circle, it's more oblong, with the part
        # farthest from you closer to the center of your vision, and appearing
        # thinner compared to the close end.
        #
        # Without the Jacobian, every Gaussian is drawn like the first orientation,
        # as if it were directly in the center of the field of view. With the 
        # Jacobian, they are drawn as the second instance, giving them depth.
 


# calculate shape of Gaussians from scale and rotation
def covariance_3d(scale, rotation):
    """
    Converts tensors containing scale and rotation into a tensor of Nx3x3 where each
    entry N is a matrix describing that Gaussian's shape. We store rotation and
    scale instead of this matrix because the optimizer could push the matrix into
    an invalid shape.
    Args:
        scale: tensor from Gaussian.scale sx, sy, sz
        rotation: tensor of quaternions w, x, y, z
    Returns:
        a tensor of Nx3x3 denoting Gaussian shapes
    """
    # convert quaternions to rotation matrices
    R = quat_to_rotmat(rotation)

    M = torch.einsum("nk,njk->njk", scale, R)
    return torch.matmul(M, M.mT)



# convert world coordinates to camera coordinates
def world_to_camera(xyz, R, t, near=0.2):
    """
    Converts world coordinates of Gaussians into camera-relative coordinates.
    This after this step, finding the depth of a Gaussian relative to the camera
    is simply checking what its z-coordinate is. We also mark which Gaussians are
    not too close/behind the camera and create a tensor that replaces their 
    z-values with near. Doing so prevents rendering bugs and still allows the optimizer
    to function on the whole dataset.
    Args:
        xyz: Gaussian coordinates
        R: rotation matrix
        t: world to camera translation
    Returns:
        t_cam: Gaussian positions in camera coordinates
        valid: all Gaussians that are not too close or behind the camera
        z_safe: a version of the Gaussian z values where all invalid Gaussians
            have z=near, preventing cases where z=0 and the gradient becomes infinite.
            Important to note that z is masked out eventually so the value we select
            is arbitrary, as long as it is not 0.
    """

    t_cam = xyz @ R.T + t
    valid = t_cam[:, -1] > near

    z_safe = torch.clamp(t_cam[:, -1], min=near)

    return t_cam, valid, z_safe


# determines where a Gaussian's center lands on an image
def project_means(t_cam, z_safe, fx, fy, cx, cy):
    """
    Determines where the center of the Gaussians land on the screen. In other words,
    the pixel of that image that contains the center of the Gaussian. fx, fy, cx, cy
    adjust for camera focal length and other intrinsics.
    Args:
        t_cam: coordinates of all Gaussians in camera-coordinates
        z_safe: Gaussian z values where invalid z values are replaced with a nonzero value
        fx, fy, cx, cy: camera parameters
    Returns:
        means2d: Nx2 tensor containing Gaussian coordinates projected onto
            the camera (a 2d plane)
    """

    u = fx * t_cam[:, 0]/z_safe + cx # tensor of x-coordinates of Gaussian centers projected onto camera
    v = fy * t_cam[:, 1]/z_safe + cy # tensor of y-coordinates of Gaussian centers projected onto camera

    return torch.stack((u, v), dim=-1)


def jacobian(t_cam, z_safe, fx, fy, W, H):
    """
    The Jacobian is the matrix of partial derivatives of (u, v) with respect to the camera space.
    It serves to draw the 2d elipse around a given Gaussian, adjusting for perspective. More on 
    this above.
    Args:
        t_cam: Gaussian camera-relative coordinates
        z_safe: z values where 'invalid' entries have been replaced with 'safe' values
        fx: camera focal length parameter x
        fy: camera focal length parameter y
        W: screen width
        H: screen height
    Returns:
        (u, v): Nx2x3 tensor where u and v are rows of the Jacobian for a given Gaussian
    """

    lim_x = 1.3 * W / (2 * fx)
    lim_y = 1.3 * H / (2 * fy)

    x = t_cam[:, 0]
    y = t_cam[:, 1]

    x_c = torch.clamp(x/z_safe, -lim_x, lim_x) * z_safe
    y_c = torch.clamp(y/z_safe, -lim_y, lim_y) * z_safe

    u_0 = fx / z_safe
    u_1 = torch.zeros_like(u_0)
    u_2 = -fx * x_c / (z_safe ** 2)

    v_0 = torch.zeros_like(u_0)
    v_1 = fy / z_safe
    v_2 = -fy * y_c / (z_safe ** 2)

    u = torch.stack((u_0, u_1, u_2), dim=-1)
    v = torch.stack((v_0, v_1, v_2), dim=-1)

    return torch.stack((u, v), dim=1)



def covariance2d(J, R_view, cov3d):
    """
    Rotate the 3d Gaussians into camera axes. Then flatten using the Jacobian transformation
    before returning an 3 N-length tensors of sxx, sxy, and syy. The 2d covariance matrix is 
    of the form: 
        [sxx, sxy]
        [sxy, syy]
    This can be interpeted as sxx assigning width, syy height, and sxy tilt where <0 is up
    and to the right and >0 is down and to the right (positive y is downwards on screens).
    Args:
        J: the tensor of Jacobians
        R_view: the camera's world-to-camera rotation (View.R)
        cov3d: 3d covariance matrices
    Returns:
        sxx, sxy, syy: N length tensors, each containing one of the 2d covariance matrix values
    """

    T = J @ R_view

    sig_prime = T @ cov3d @ T.mT

    sxx = sig_prime[:, 0, 0] + 0.3
    sxy = sig_prime[:, 0, 1]
    syy = sig_prime[:, 1, 1] + 0.3

    return sxx, sxy, syy



def conic_and_radius(sxx, sxy, syy, means2d, valid, W, H):
    """
    Returns the conic and radius values for each Gaussian. Conic being the inverse of 2d covariance,
    and radius being the maximum radius of the 2d projection. The conic is used to calculate the opacity
    of a Gaussian at a given point, and the radius acts as a bounding box for the compositor to check
    (so that a pixel doesn't need to be compared against every Gaussian, just the ones near it).
    Args:
        sxx, sxy, syy: 2d covariance values. Refer to covariance2d docstring
        means2d: the pixel coordinates of each Gaussian's center
        valid: tensor denoting Gaussians in front of the camera
        W: width of the screen
        H: height of the screen
    Returns:
        conics: Nx3 tensor of Cx, Cy, and Cz (entries in sig_prime^-1). The inverse of the 2d covariance matrix
        radii: N length tensor of ints, denoting the length of a Gaussian along its longest axis

    """
    det = sxx * syy - sxy ** 2
    new_valid = valid & (det > 0)
    det_safe = torch.where(new_valid, det, 1)

    conics = torch.stack((syy/det_safe, -sxy/det_safe, sxx/det_safe), dim=-1)

    with torch.no_grad():
        mid = (sxx + syy)/2
        lambda_max = mid + torch.sqrt(torch.clamp((mid ** 2) - det, 0.1))
        r = torch.ceil(3 * torch.sqrt(lambda_max))

        u = means2d[:, 0]
        v = means2d[:, 1]

        on_screen = (u + r > 0) & (u - r < W) & (v + r > 0) & (v - r < H)

        radii = torch.where(new_valid & on_screen, r, 0).to(dtype=torch.int64)

    return conics, radii


def project(gaussians: Gaussians, view: View, *, near=0.2) -> Projected:
    """
    Projects a scene onto the camera.
    Args:
        gaussians: Gaussians to render
        view: the view they are rendered against
        near: the distance at which Gaussians are culled for being too close. Defaults to 0.2
    Returns:
        A Projected NamedTuple. Contains means2d, conics, depths, radii, colors, and opacities
    """

    # check that view dtype and device are the same as the Gaussians
    if view.R.dtype != gaussians.xyz.dtype:
        raise ValueError(f"View datatype is {view.R.dtype} while gaussian dtype is {gaussians.xyz.dtype}")
    if view.t.dtype != gaussians.xyz.dtype:
        raise ValueError(f"View datatype is {view.t.dtype} while gaussian dtype is {gaussians.xyz.dtype}")
    if view.C.dtype != gaussians.xyz.dtype:
        raise ValueError(f"View datatype is {view.C.dtype} while gaussian dtype is {gaussians.xyz.dtype}")

    if view.R.device != gaussians.xyz.device:
        raise ValueError(f"View device is {view.R.device} while gaussian device is {gaussians.xyz.device}")
    if view.t.device != gaussians.xyz.device:
        raise ValueError(f"View device is {view.t.device} while gaussian device is {gaussians.xyz.device}")
    if view.C.device != gaussians.xyz.device:
        raise ValueError(f"View device is {view.C.device} while gaussian device is {gaussians.xyz.device}")

    # extract view parameters
    fx, fy, cx, cy = view.params

    # find 3d covariance (3d shape)
    cov3d = covariance_3d(gaussians.scale, gaussians.rotation)

    # find t_cam, valid, z_safe (camera-relative coordinates, which Gaussians are not culled, and safe z values for the culled ones)
    t_cam, valid, z_safe = world_to_camera(gaussians.xyz, view.R, view.t, near)

    # find 2d coordinates of Gaussian centers
    means2d = project_means(t_cam, z_safe, fx, fy, cx, cy)



    # width and height of screen
    W, H = view.width, view.height

    # find Jacobians
    J = jacobian(t_cam, z_safe, fx, fy, W, H)

    # find 2d covariance matrix
    sxx, sxy, syy = covariance2d(J, view.R, cov3d)

    # find conics and radii (2d covariance matrix inverse and maximum radius of the 2d projection)
    conics, radii = conic_and_radius(sxx, sxy, syy, means2d, valid, W, H)

    # viewing directions from camera to Gaussians, as unit vectors
    dirs = torch.nn.functional.normalize(gaussians.xyz - view.C, dim=-1)
    # SH coefficients
    coeffs = torch.cat((gaussians.features_DC, gaussians.features_rest), dim=1)
    # the color for each Gaussian, as viewed by the camera
    colors = eval_sh_degree(gaussians.SHdegree_active, coeffs, dirs)

    # Gaussian depths and opacities (will be used during compositing)
    depths = t_cam[:, 2]
    opacities = torch.squeeze(gaussians.opacity, dim=-1)

    return Projected(
        means2d = means2d,
        conics = conics,
        depths = depths,
        radii = radii,
        colors = colors,
        opacities = opacities
        )
