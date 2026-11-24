import torch
from torch import nn
from torch.nn import functional as F


class CommonMotion(nn.Module):
    """Training-only projections and a shared relative rotation readout."""

    def __init__(self, visual_dim, imu_dim, common_dim):
        super().__init__()
        self.visual_projection = nn.Linear(visual_dim, common_dim)
        self.imu_projection = nn.Linear(imu_dim, common_dim)
        self.rotation_head = nn.Linear(common_dim, 3)
        nn.init.normal_(self.rotation_head.weight, std=0.01)
        nn.init.zeros_(self.rotation_head.bias)

    def forward(self, visual_features, imu_features):
        z_visual = F.normalize(self.visual_projection(visual_features), dim=-1)
        z_imu = F.normalize(self.imu_projection(imu_features), dim=-1)
        euler = self.rotation_head(torch.stack((z_visual, z_imu), dim=-2))
        return z_visual, z_imu, euler


def euler_to_matrix(euler):
    """Convert the baseline's [rx, ry, rz] radians to Rz @ Ry @ Rx."""
    rx, ry, rz = euler.unbind(-1)
    cx, sx = rx.cos(), rx.sin()
    cy, sy = ry.cos(), ry.sin()
    cz, sz = rz.cos(), rz.sin()
    row0 = torch.stack((cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx), dim=-1)
    row1 = torch.stack((sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx), dim=-1)
    row2 = torch.stack((-sy, cy * sx, cy * cx), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def squared_rotation_error(prediction, target):
    """Squared SO(3) geodesic angle, equivalent to ||Log(R_gt.T @ R_pred)||²."""
    rotation = euler_to_matrix(target).transpose(-1, -2) @ euler_to_matrix(prediction)
    skew = torch.stack((
        rotation[..., 2, 1] - rotation[..., 1, 2],
        rotation[..., 0, 2] - rotation[..., 2, 0],
        rotation[..., 1, 0] - rotation[..., 0, 1],
    ), dim=-1)
    sin_angle = 0.5 * torch.linalg.vector_norm(skew, dim=-1)
    cos_angle = 0.5 * (rotation.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0)
    return torch.atan2(sin_angle, cos_angle).square()


def common_motion_losses(outputs, pose_targets):
    z_visual, z_imu, euler = outputs
    rotation_target = pose_targets[..., :3].unsqueeze(-2)
    motion = squared_rotation_error(euler, rotation_target).mean()
    alignment = (z_visual - z_imu).square().sum(dim=-1).mean()
    return motion, alignment
