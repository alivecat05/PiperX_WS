"""Batched tensor objectives for SOMA-to-Piper X inverse kinematics."""

from numbers import Integral

import torch


def rotation_vector(matrix):
    """Evaluate the principal SO(3) logarithm, including near half turns."""
    a, b, c = matrix.unbind(dim=-2)
    m00, m01, m02 = a.unbind(dim=-1)
    m10, m11, m12 = b.unbind(dim=-1)
    m20, m21, m22 = c.unbind(dim=-1)
    qs = torch.stack(
        (
            1 + m00 + m11 + m22,
            1 + m00 - m11 - m22,
            1 - m00 + m11 - m22,
            1 - m00 - m11 + m22,
        ),
        dim=-1,
    )
    d0, d1, d2 = m21 - m12, m02 - m20, m10 - m01
    s0, s1, s2 = m01 + m10, m02 + m20, m12 + m21
    candidates = torch.stack(
        (
            torch.stack((qs[..., 0], d0, d1, d2), dim=-1),
            torch.stack((d0, qs[..., 1], s0, s1), dim=-1),
            torch.stack((d1, s0, qs[..., 2], s2), dim=-1),
            torch.stack((d2, s1, s2, qs[..., 3]), dim=-1),
        ),
        dim=-2,
    )
    largest, index = qs.max(dim=-1, keepdim=True)
    quaternion = candidates.gather(-2, index[..., None].expand(*index.shape, 4)).squeeze(-2) / (
        2 * largest.clamp_min(0.5).sqrt()
    )
    quaternion = torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)
    xyz = quaternion[..., 1:]
    norm = torch.linalg.vector_norm(xyz, dim=-1, keepdim=True)
    coefficient = torch.where(
        norm > 1e-7, 2 * torch.atan2(norm, quaternion[..., :1]) / norm.clamp_min(1e-7), 2
    )
    return coefficient * xyz


def rotation_error_jacobian(angle, spatial_jacobian):
    """Apply the inverse left Jacobian of the SO(3) exponential."""
    theta_squared = angle.square().sum(dim=-1, keepdim=True)
    theta = theta_squared.clamp_min(0.01).sqrt()
    coefficient = torch.where(
        theta_squared >= 0.01,
        (1 - theta / (2 * torch.tan(theta / 2))) / theta.square(),
        1 / 12 + theta_squared / 720 + theta_squared.square() / 30240,
    )
    jac = spatial_jacobian.transpose(-2, -1)
    angle = angle.unsqueeze(-2)
    axj = torch.linalg.cross(angle, jac, dim=-1)
    return (jac - 0.5 * axj + coefficient[..., None] * torch.linalg.cross(angle, axj, dim=-1)).transpose(
        -2, -1
    )


def point_jacobian(offset, position_jacobian, spatial_jacobian):
    """Transport a point Jacobian by a world-space rigid offset."""
    additional = torch.linalg.cross(
        spatial_jacobian.transpose(-2, -1), offset.unsqueeze(-2), dim=-1
    ).transpose(-2, -1)
    return position_jacobian + additional


def trajectory_cost(q, residual, joint_smoothing=0.12):
    """The smoothness objective of GraspPath, with the frame axis first."""
    speed = q[1:] - q[:-1]
    acceleration = speed[1:] - speed[:-1]
    return 0.5 * (
        residual.square().sum(dim=(0, -1))
        + 0.016**2 * speed.square().sum(dim=(0, -1))
        + joint_smoothing**2 * acceleration.square().sum(dim=(0, -1))
    )


class CudaGraspObjective:
    """Frame-wise residuals for batched candidate IK and trajectory fitting.

    The supplied rotation matrices are the smoothed grasp frames in robot base
    coordinates. Forward kinematics inputs have shape (frames, ..., data);
    when selecting an integer frame the leading frame dimension is omitted.
    """

    def __init__(
        self,
        positions,
        rotations,
        width,
        offset,
        rotation_scale,
        *,
        crossbar_offset=None,
        crossbar_points=None,
        tip_span=None,
        opening=None,
        crossbar_half_span=0.082,
        device="cuda",
        dtype=torch.float32,
    ):
        def tensor(value):
            return torch.as_tensor(value, device=device, dtype=dtype)

        self.positions = tensor(positions)
        self.rotations = tensor(rotations)
        self.offset = tensor(offset)
        self.rotation_weight = rotation_scale * (
            0.48 + 0.52 * ((0.065 - tensor(width)) / 0.045).clamp(0, 1)
        )
        self.jaw_swap = tensor((-1.0, -1.0, 1.0))
        self.has_crossbar = crossbar_points is not None
        self.crossbar_half_span = crossbar_half_span
        if self.has_crossbar:
            points = tensor(crossbar_points)
            self.crossbar_center = points.mean(dim=-2)
            centered = points - self.crossbar_center.unsqueeze(-2)
            _, _, directions = torch.linalg.svd(centered, full_matrices=False)
            axis = directions[..., 0, :]
            # Use the same axis orientation as the original landmark fit.
            reverse = ((points[..., 2, :] - points[..., 0, :]) * axis).sum(dim=-1, keepdim=True) < 0
            self.crossbar_axis = torch.where(reverse, -axis, axis)
            projections = (centered * self.crossbar_axis.unsqueeze(-2)).sum(dim=-1)
            lo = projections.min(dim=-1).values
            hi = projections.max(dim=-1).values
            self.crossbar_mid = ((lo + hi) / 2).unsqueeze(-1)
            self.crossbar_slide = (self.crossbar_half_span - (hi - lo) / 2).clamp_min(0).unsqueeze(-1)
            self.jaw_to_crossbar = tensor(crossbar_offset) - self.offset
            self.target_half_span = tensor(tip_span) / 2
            self.half_opening = tensor(opening).unsqueeze(-1) / 2

    def evaluate(self, p, rotation, position_jac, spatial_jac, frame_slice=None, branch=None):
        """Return geometric residuals and analytic joint Jacobian.

        Branch 0/1 fixes the symmetric orientation, as in the candidate IK
        search. The trajectory objective selects its nearer branch and applies
        the robust jaw-position penalty and the low-weight fingertip span.
        """
        frames = slice(None) if frame_slice is None else frame_slice
        single = isinstance(frames, Integral) or (isinstance(frames, torch.Tensor) and frames.ndim == 0)
        batch_dimensions = p.ndim - (1 if single else 2)

        def target(data):
            result = data[frames]
            for _ in range(batch_dimensions):
                result = result.unsqueeze(0 if single else 1)
            return result

        goal = target(self.rotations)
        if branch is None:
            # Comparing trace(R_goal^T R) is equivalent to comparing log norms.
            swapped = (rotation[..., :2] * goal[..., :2]).sum(dim=(-2, -1)) < 0
        else:
            swapped = torch.as_tensor(branch, device=p.device, dtype=torch.bool)
        alternate = torch.where(swapped[..., None], self.jaw_swap, 1.0)
        relative = (rotation * alternate.unsqueeze(-2)) @ goal.transpose(-2, -1)
        angle = rotation_vector(relative)
        weight = target(self.rotation_weight)[..., None]
        angle_error = weight * angle
        angle_jac = weight.unsqueeze(-1) * rotation_error_jacobian(angle, spatial_jac)

        pad = rotation @ self.offset
        jaw = p + pad
        jaw_error = jaw - target(self.positions)
        jaw_jac = point_jacobian(pad, position_jac, spatial_jac)
        if branch is None:
            distance = torch.linalg.vector_norm(jaw_error, dim=-1, keepdim=True)
            ratio = 0.004 / distance.clamp_min(0.004)
            gain = 1 + 1.6 * (1 - ratio)
            unit = jaw_error / distance.clamp_min(0.004)
            horizontal = unit.unsqueeze(-2) @ jaw_jac
            radial = unit.unsqueeze(-1) * horizontal
            derivative = (distance > 0.004) * (1.6 * ratio)
            robust_jac = gain.unsqueeze(-1) * jaw_jac + derivative.unsqueeze(-1) * radial
            position_error = gain * jaw_error
        else:
            position_error, robust_jac = jaw_error, jaw_jac
        residuals = [position_error, angle_error]
        jacobians = [robust_jac, angle_jac]

        if self.has_crossbar:
            axis = target(self.crossbar_axis)
            crossbar_delta = rotation @ self.jaw_to_crossbar
            displacement = jaw + crossbar_delta - target(self.crossbar_center)
            along = (displacement * axis).sum(dim=-1, keepdim=True)
            midpoint = target(self.crossbar_mid)
            allowance = target(self.crossbar_slide)
            slide = along - midpoint
            permitted = midpoint + slide.clamp(min=-allowance, max=allowance)
            bar_error = displacement - permitted * axis
            bar_jac = point_jacobian(crossbar_delta, jaw_jac, spatial_jac)
            axial_jac = axis.unsqueeze(-1) * (axis.unsqueeze(-2) @ bar_jac)
            bar_jac = bar_jac - (slide.abs() <= allowance).unsqueeze(-1) * axial_jac

            jaw_axis = rotation[..., 0]
            comparison = jaw_axis if branch is None else goal[..., 0] * alternate[..., :1]
            same_direction = (comparison * axis).sum(dim=-1, keepdim=True) >= 0
            target_axis = torch.where(same_direction, axis, -axis)
            axis_error = self.crossbar_half_span * (jaw_axis - target_axis)
            # The span has no contribution from flange translation.
            jaw_axis_jac = torch.linalg.cross(
                spatial_jac.transpose(-2, -1), jaw_axis.unsqueeze(-2), dim=-1
            ).transpose(-2, -1)
            residuals.extend((bar_error, axis_error))
            jacobians.extend((bar_jac, self.crossbar_half_span * jaw_axis_jac))
            if branch is None:
                half_opening = target(self.half_opening)
                half_span = target(self.target_half_span)
                same_tips = (jaw_axis * half_span).sum(dim=-1, keepdim=True) >= 0
                span_error = half_opening * jaw_axis - torch.where(same_tips, half_span, -half_span)
                residuals.append(0.25 * span_error)
                jacobians.append(0.25 * half_opening.unsqueeze(-1) * jaw_axis_jac)

        return torch.cat(residuals, dim=-1), torch.cat(jacobians, dim=-2)
