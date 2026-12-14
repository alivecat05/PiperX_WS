"""Batched Piper X forward kinematics and spatial Jacobians in Torch."""

import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def _vector(element, attribute, default):
    if element is None or element.get(attribute) is None:
        return np.asarray(default, dtype=float)
    values = np.asarray(element.get(attribute).split(), dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Expected three finite URDF values for {attribute}")
    return values


def _chain(urdf_path):
    """Read the chain ending at link6 in base-to-tip order."""
    root = ET.parse(urdf_path).getroot()
    joints = root.findall("joint")
    by_child = {joint.find("child").get("link"): joint for joint in joints}
    chain = []
    node = "link6"
    visited = set()
    while node in by_child:
        if node in visited:
            raise ValueError("Cyclic Piper X URDF chain")
        visited.add(node)
        joint = by_child[node]
        chain.append(joint)
        node = joint.find("parent").get("link")
    active = {joint for joint in joints if joint.get("type") != "fixed"}
    revolute = {joint for joint in chain if joint.get("type") == "revolute"}
    if len(revolute) != 6 or active != revolute:
        raise ValueError("Expected six serial Piper X revolute joints ending at link6")
    return reversed(chain)


def _skew(vectors):
    x, y, z = vectors.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*x.shape, 3, 3)


class CudaPiperKinematics:
    """Evaluate link6 and its geometric Jacobian entirely on the input device."""

    def __init__(self, urdf_path, device="cuda", dtype=torch.float32):
        self.dtype = dtype
        offsets, orientations, axes, limits = [], [], [], []
        position = np.zeros(3)
        rotation = np.eye(3)
        for joint in _chain(urdf_path):
            origin = joint.find("origin")
            position = position + rotation @ _vector(origin, "xyz", (0.0, 0.0, 0.0))
            rotation = (
                rotation @ Rotation.from_euler("xyz", _vector(origin, "rpy", (0.0, 0.0, 0.0))).as_matrix()
            )
            if joint.get("type") == "fixed":
                continue
            axis = _vector(joint.find("axis"), "xyz", (1.0, 0.0, 0.0))
            length = np.linalg.norm(axis)
            if length == 0:
                raise ValueError("Piper X joint axis must be nonzero")
            limit = joint.find("limit")
            if limit is None or any(limit.get(name) is None for name in ("lower", "upper", "velocity")):
                raise ValueError("Piper X joint requires angle and velocity limits")
            low, high, velocity = (float(limit.get(name)) for name in ("lower", "upper", "velocity"))
            if not np.isfinite([low, high, velocity]).all() or low >= high or velocity <= 0:
                raise ValueError("Invalid Piper X joint angle or velocity limits")
            offsets.append(position)
            orientations.append(rotation)
            axes.append(axis / length)
            limits.append((low, high, velocity))
            position, rotation = np.zeros(3), np.eye(3)

        def tensor(array):
            return torch.as_tensor(np.asarray(array), device=device, dtype=dtype)

        self.low, self.high, self.speed_limits = tensor(limits).T.unbind()
        self.device = self.low.device
        self._offsets = tensor(offsets).unbind()
        self._orientations = tensor(orientations).unbind()
        axes = tensor(axes)
        self._axes = axes.unbind()
        self._axis_outer = axes[..., :, None] * axes[..., None, :]
        self._axis_skew = _skew(axes)
        self._identity = torch.eye(3, device=self.device, dtype=dtype)
        self._axis_complement = self._identity - self._axis_outer
        self._tip_offset = tensor(position)
        self._tip_rotation = tensor(rotation)
        self._has_tip_transform = bool(np.any(position) or np.any(rotation != np.eye(3)))

    def _forward(self, q, jacobians):
        if q.shape[-1:] != (6,) or q.device != self.device or q.dtype != self.dtype:
            raise ValueError("Expected Piper X joint tensor (..., 6) matching kinematics device and dtype")
        cos = torch.cos(q)[..., None, None]
        sin = torch.sin(q)[..., None, None]
        motion = self._axis_outer + cos * self._axis_complement + sin * self._axis_skew
        rotation = self._identity
        position = q.new_zeros((3,))
        joint_positions, world_axes = [], []
        for offset, orientation, axis, turn in zip(
            self._offsets, self._orientations, self._axes, motion.unbind(dim=-3)
        ):
            position = position + rotation @ offset
            rotation = rotation @ orientation
            if jacobians:
                joint_positions.append(position.expand(*q.shape[:-1], 3))
                world_axes.append((rotation @ axis).expand(*q.shape[:-1], 3))
            rotation = rotation @ turn
        if self._has_tip_transform:
            position = position + rotation @ self._tip_offset
            rotation = rotation @ self._tip_rotation
        if not jacobians:
            return position, rotation
        pivots = torch.stack(joint_positions, dim=-2)
        axes = torch.stack(world_axes, dim=-2)
        linear = torch.linalg.cross(axes, position[..., None, :] - pivots, dim=-1)
        return position, rotation, linear.transpose(-1, -2), axes.transpose(-1, -2)

    def evaluate_pose(self, q):
        """Return batched position and rotation matrix for link6."""
        return self._forward(q, jacobians=False)

    def evaluate(self, q):
        """Return position, rotation, position Jacobian and angular Jacobian."""
        return self._forward(q, jacobians=True)
