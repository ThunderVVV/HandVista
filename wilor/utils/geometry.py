from typing import Optional
import torch
from torch.nn import functional as F

def aa_to_rotmat(theta: torch.Tensor):
    """
    Convert axis-angle representation to rotation matrix.
    Works by first converting it to a quaternion.
    Args:
        theta (torch.Tensor): Tensor of shape (B, 3) containing axis-angle representations.
    Returns:
        torch.Tensor: Corresponding rotation matrices with shape (B, 3, 3).
    """
    norm = torch.norm(theta + 1e-8, p = 2, dim = 1)
    angle = torch.unsqueeze(norm, -1)
    normalized = torch.div(theta, angle)
    angle = angle * 0.5
    v_cos = torch.cos(angle)
    v_sin = torch.sin(angle)
    quat = torch.cat([v_cos, v_sin * normalized], dim = 1)
    return quat_to_rotmat(quat)

def quat_to_rotmat(quat: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion representation to rotation matrix.
    Args:
        quat (torch.Tensor) of shape (B, 4); 4 <===> (w, x, y, z).
    Returns:
        torch.Tensor: Corresponding rotation matrices with shape (B, 3, 3).
    """
    norm_quat = quat
    norm_quat = norm_quat/norm_quat.norm(p=2, dim=1, keepdim=True)
    w, x, y, z = norm_quat[:,0], norm_quat[:,1], norm_quat[:,2], norm_quat[:,3]

    B = quat.size(0)

    w2, x2, y2, z2 = w.pow(2), x.pow(2), y.pow(2), z.pow(2)
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z

    rotMat = torch.stack([w2 + x2 - y2 - z2, 2*xy - 2*wz, 2*wy + 2*xz,
                          2*wz + 2*xy, w2 - x2 + y2 - z2, 2*yz - 2*wx,
                          2*xz - 2*wy, 2*wx + 2*yz, w2 - x2 - y2 + z2], dim=1).view(B, 3, 3)
    return rotMat


def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation to 3x3 rotation matrix.
    Based on Zhou et al., "On the Continuity of Rotation Representations in Neural Networks", CVPR 2019
    Args:
        x (torch.Tensor): (B,6) Batch of 6-D rotation representations.
    Returns:
        torch.Tensor: Batch of corresponding rotation matrices with shape (B,3,3).
    """
    x = x.reshape(-1,2,3).permute(0, 2, 1).contiguous()
    a1 = x[:, :, 0]
    a2 = x[:, :, 1]
    b1 = F.normalize(a1)
    b2 = F.normalize(a2 - torch.einsum('bi,bi->b', b1, a2).unsqueeze(-1) * b1)
    b3 = torch.cross(b1, b2)
    return torch.stack((b1, b2, b3), dim=-1)

def perspective_projection(points: torch.Tensor,
                           translation: torch.Tensor,
                           focal_length: torch.Tensor,
                           camera_center: Optional[torch.Tensor] = None,
                           rotation: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Computes the perspective projection of a set of 3D points.
    Args:
        points (torch.Tensor): Tensor of shape (B, N, 3) containing the input 3D points.
        translation (torch.Tensor): Tensor of shape (B, 3) containing the 3D camera translation.
        focal_length (torch.Tensor): Tensor of shape (B, 2) containing the focal length in pixels.
        camera_center (torch.Tensor): Tensor of shape (B, 2) containing the camera center in pixels.
        rotation (torch.Tensor): Tensor of shape (B, 3, 3) containing the camera rotation.
    Returns:
        torch.Tensor: Tensor of shape (B, N, 2) containing the projection of the input points.
    """
    batch_size = points.shape[0]
    projection_dtype = torch.float32 if points.dtype in (torch.float16, torch.bfloat16) else points.dtype
    with torch.autocast(device_type=points.device.type, enabled=False):
        points = points.to(projection_dtype)
        translation = translation.to(projection_dtype)
        focal_length = focal_length.to(projection_dtype)
        if rotation is None:
            rotation = torch.eye(3, device=points.device, dtype=projection_dtype).unsqueeze(0).expand(batch_size, -1, -1)
        else:
            rotation = rotation.to(projection_dtype)
        if camera_center is None:
            camera_center = torch.zeros(batch_size, 2, device=points.device, dtype=projection_dtype)
        else:
            camera_center = camera_center.to(projection_dtype)
        # Populate intrinsic camera matrix K.
        K = torch.zeros([batch_size, 3, 3], device=points.device, dtype=projection_dtype)
        K[:,0,0] = focal_length[:,0]
        K[:,1,1] = focal_length[:,1]
        K[:,2,2] = 1.
        K[:,:-1, -1] = camera_center

        # Transform points
        camera_points = torch.einsum('bij,bkj->bki', rotation, points)
        camera_points = camera_points + translation.unsqueeze(1)

        # Apply perspective distortion
        normalized_points = camera_points / camera_points[:, :, -1].unsqueeze(-1)

        # Apply camera intrinsics
        projected_points = torch.einsum('bij,bkj->bki', K, normalized_points)

    return projected_points[:, :, :-1]


def safe_camera_scale(scale: torch.Tensor, min_scale: float = 1e-3) -> torch.Tensor:
    finite = torch.isfinite(scale)
    finite_scale = torch.where(finite, scale, torch.zeros_like(scale))
    clamped_scale = finite_scale.clamp_min(min_scale)
    straight_through = (finite_scale - finite_scale.detach()) + clamped_scale.detach()
    fallback = torch.full_like(scale, min_scale)
    return torch.where(finite, straight_through, fallback)


def convert_to_full_img_cam(pred_cam: torch.Tensor,
                            bbox_height: torch.Tensor,
                            bbox_center: torch.Tensor,
                            img_w: torch.Tensor,
                            img_h: torch.Tensor,
                            focal_length: torch.Tensor,
                            min_scale: float = 1e-3) -> torch.Tensor:
    """
    Convert crop weak-perspective camera to full-image perspective translation.
    Transplanted from CameraHMR (core/utils/train_utils.py:convert_to_full_img_cam).
    Args:
        pred_cam (torch.Tensor): (B, 3) weak-perspective [s, tx, ty] predicted on the crop.
        bbox_height (torch.Tensor): (B,) crop bbox height in original-image pixels.
        bbox_center (torch.Tensor): (B, 2) crop bbox center in original-image pixels.
        img_w (torch.Tensor): (B,) original image width.
        img_h (torch.Tensor): (B,) original image height.
        focal_length (torch.Tensor): (B,) real focal length in pixels.
    Returns:
        torch.Tensor: (B, 3) full-image camera translation.
    """
    s, tx, ty = pred_cam[:, 0], pred_cam[:, 1], pred_cam[:, 2]
    s = safe_camera_scale(s, min_scale=min_scale)
    tz = 2. * focal_length / (bbox_height * s + 1e-9)

    cx = 2. * (bbox_center[:, 0] - (img_w / 2.)) / (s * bbox_height + 1e-9)
    cy = 2. * (bbox_center[:, 1] - (img_h / 2.)) / (s * bbox_height + 1e-9)

    cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
    return cam_t


def trans_points2d(points: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """
    Apply a batched 2x3 affine transformation to 2D points.
    Used to map full-image projections back to the crop space (via the `_trans`
    affine produced during cropping) for the crop-space 2D keypoint loss.
    Args:
        points (torch.Tensor): (B, N, 2) input 2D points.
        trans (torch.Tensor): (B, 2, 3) affine matrices (orig image -> crop).
    Returns:
        torch.Tensor: (B, N, 2) transformed 2D points.
    """
    transform_dtype = torch.float32 if points.dtype in (torch.float16, torch.bfloat16) else points.dtype
    with torch.autocast(device_type=points.device.type, enabled=False):
        points = points.to(transform_dtype)
        trans = trans.to(transform_dtype)
        ones = torch.ones((*points.shape[:2], 1), dtype=transform_dtype, device=points.device)
        points_h = torch.cat([points, ones], dim=-1)
        transformed = torch.einsum('bij,bkj->bki', trans, points_h)
    return transformed[..., :2]
