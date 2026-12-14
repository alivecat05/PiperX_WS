"""Joint-space projection and swept collision checks for dual Piper X trajectories."""

import itertools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
HUMANLABEL = Path(__file__).resolve().parents[2]
ASSETS = HUMANLABEL / "configs/piperx"
MESHES = HUMANLABEL / "model/piperx_replay"
DEPLOYMENT = Path(__file__).with_name("motion_limits.json")
CLEARANCE = 0.00025
SWEEP_SAMPLES = tuple(i / 8 for i in range(1, 8))
# Conservative replay limits for reacquisition and homing.
SMOOTH_ACCELERATION = 2.0
SMOOTH_JERK = 6.0


def vector(values):
    return " ".join(f"{v:.16g}" for v in values)


def quaternion(rotation):
    return vector(np.roll(rotation.as_quat(), 1))


def pose_attributes(origin):
    return {
        "pos": origin.get("xyz"),
        "quat": quaternion(Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))),
    }


class MotionGuard:
    def __init__(self, transforms, urdf=None, gripper=None, *, use_robot_opening=False):
        urdf = urdf or ASSETS / "piper_x_description.urdf"
        gripper = gripper or ASSETS / "piper_x_with_gripper_description.xacro"
        structure, assembly = ET.parse(urdf), ET.parse(gripper)
        config = json.loads(DEPLOYMENT.read_text(encoding="utf-8"))
        arms = config["arms"]
        self.home = np.array([arms[s]["home_waypoints"][-1] for s in SIDES])
        self.box_min = np.array([arms[s]["workspace_min"] for s in SIDES])
        self.box_max = np.array([arms[s]["workspace_max"] for s in SIDES])
        self.width_speed = config.get("inference", {}).get("max_gripper_speed_m_s", 0.05)
        self.base_transform = np.array([np.eye(4), transforms["left"] @ np.linalg.inv(transforms["right"])])
        self.from_world = np.linalg.inv(self.base_transform)

        root = ET.Element("mujoco")
        ET.SubElement(root, "compiler", angle="radian", meshdir=str(MESHES))
        assets = ET.SubElement(root, "asset")
        world = ET.SubElement(root, "worldbody")
        meshes = {
            "base_link": "base_link",
            **{f"link{i}": f"link{i}" for i in range(1, 7)},
            "flange_link": "flange",
            "gripper_base": "gripper_base",
            "gripper_link1": "gripper_link1",
            "gripper_link2": "gripper_link2",
        }
        for name, filename in meshes.items():
            ET.SubElement(assets, "mesh", name=name, file=filename + ".stl")
        finger_mimic = []
        for side, transform in zip(SIDES, self.base_transform):
            base = ET.SubElement(
                world,
                "body",
                name=f"{side}_base_link",
                pos=vector(transform[:3, 3]),
                quat=quaternion(Rotation.from_matrix(transform[:3, :3])),
            )
            ET.SubElement(base, "geom", type="mesh", mesh="base_link")
            parent = base
            for index in range(1, 7):
                joint = structure.find(f"joint[@name='joint{index}']")
                parent = ET.SubElement(
                    parent, "body", name=f"{side}_link{index}", **pose_attributes(joint.find("origin"))
                )
                limit = joint.find("limit")
                ET.SubElement(
                    parent,
                    "joint",
                    name=f"{side}_joint{index}",
                    type="hinge",
                    axis=joint.find("axis").get("xyz"),
                    range=f"{limit.get('lower')} {limit.get('upper')}",
                )
                ET.SubElement(parent, "geom", type="mesh", mesh=f"link{index}")
            bodies = {"link6": parent}
            mimic = []
            for name in ("flange_joint", "gripper_base_joint", "gripper_joint1", "gripper_joint2"):
                joint = assembly.find(f"joint[@name='{name}']")
                child = joint.find("child").get("link")
                body = ET.SubElement(
                    bodies[joint.find("parent").get("link")],
                    "body",
                    name=f"{side}_{child}",
                    **pose_attributes(joint.find("origin")),
                )
                bodies[child] = body
                if joint.get("type") == "prismatic":
                    limit = joint.find("limit")
                    ET.SubElement(
                        body,
                        "joint",
                        name=f"{side}_{name}",
                        type="slide",
                        axis=joint.find("axis").get("xyz"),
                        range=f"{limit.get('lower')} {limit.get('upper')}",
                    )
                    tag = joint.find("mimic")
                    mimic.append([float(tag.get("multiplier")), float(tag.get("offset"))])
                ET.SubElement(body, "geom", type="mesh", mesh=child)
            finger_mimic.append(mimic)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.joints = np.array([[self.model.joint(f"{s}_joint{i}").id for i in range(1, 7)] for s in SIDES])
        self.qpos = self.model.jnt_qposadr[self.joints]
        self.fingers = np.array(
            [[self.model.joint(f"{s}_gripper_joint{i}").id for i in (1, 2)] for s in SIDES]
        )
        self.finger_qpos = self.model.jnt_qposadr[self.fingers]
        self.mimic = np.array(finger_mimic)
        self.tips = [self.model.body(f"{s}_link6").id for s in SIDES]
        self.finger_bodies = [[self.model.body(f"{s}_gripper_link{i}").id for i in (1, 2)] for s in SIDES]
        margin = np.deg2rad([arms[s]["joint_limit_stop_margin_deg"] for s in SIDES])[:, None]
        self.low = self.model.jnt_range[self.joints, 0] + margin
        self.high = self.model.jnt_range[self.joints, 1] - margin
        self.speed = np.array(
            [float(structure.find(f"joint[@name='joint{i}']/limit").get("velocity")) for i in range(1, 7)]
        )
        gripper_limit = float(assembly.find("joint[@name='gripper']/limit").get("upper"))
        self.width_max = np.minimum(gripper_limit, [arms[s]["gripper_max_m"] for s in SIDES])
        if not use_robot_opening:
            self.width_max = np.minimum(self.width_max, 0.07)
        self.home_gripper = self.width_max.copy()
        self.deployment_speed = np.array([arms[s]["joint_max_speed_rad_s"] for s in SIDES])
        self.identifiers = [self.model.body(i).name for i in self.model.geom_bodyid]
        self.geom_side = np.array([SIDES.index(name.split("_", 1)[0]) for name in self.identifiers])
        chain = {
            "base_link": 0,
            **{f"link{i}": i for i in range(1, 7)},
            "flange_link": 7,
            "gripper_base": 7,
            "gripper_link1": 7,
            "gripper_link2": 7,
        }
        level = [chain[name.split("_", 1)[1]] for name in self.identifiers]
        self.pairs = np.array(
            [
                (i, j)
                for i, j in itertools.combinations(range(self.model.ngeom), 2)
                if self.geom_side[i] != self.geom_side[j] or abs(level[i] - level[j]) >= 2
            ]
        )
        i, j = self.pairs.T
        self.radius = self.model.geom_rbound[i] + self.model.geom_rbound[j]
        if np.any(self.home < self.low) or np.any(self.home > self.high):
            raise ValueError("Saved Piper X home violates the configured joint safety margin")
        if self.violations(self.home, self.home_gripper):
            raise ValueError("Saved Piper X home is outside workspace or in collision")

    def set_configuration(self, q, widths):
        self.data.qpos[self.qpos] = q
        self.data.qpos[self.finger_qpos] = self.mimic[:, :, 0] * widths[:, None] + self.mimic[:, :, 1]
        mujoco.mj_kinematics(self.model, self.data)

    def flange_in_base(self):
        xyz = self.data.xpos[self.tips]
        return np.einsum("aij,aj->ai", self.from_world[:, :3, :3], xyz) + self.from_world[:, :3, 3]

    def violations(self, q, widths):
        self.set_configuration(q, widths)
        pose = self.flange_in_base()
        outside = (pose < self.box_min - 1e-8) | (pose > self.box_max + 1e-8)
        result = [((i,), "workspace") for i in range(2) if outside[i].any()]
        i, j = self.pairs.T
        centers = self.data.geom_xpos
        near = np.linalg.norm(centers[i] - centers[j], axis=1) <= self.radius + CLEARANCE
        for i, j in self.pairs[near]:
            dist = mujoco.mj_geomDistance(self.model, self.data, int(i), int(j), 0.01, None)
            if dist < CLEARANCE:
                result.append(
                    (
                        tuple(sorted({self.geom_side[i], self.geom_side[j]})),
                        f"{self.identifiers[i]}/{self.identifiers[j]}",
                    )
                )
        return result

    def poses(self, q, widths):
        positions, matrices, jaws = [], [], []
        for frame, width in zip(q.transpose(1, 0, 2), widths.T):
            self.set_configuration(frame, width)
            positions.append(self.flange_in_base())
            world_rotation = self.data.xmat[self.tips].reshape(2, 3, 3)
            matrices.append(self.from_world[:, :3, :3] @ world_rotation)
            jaws.append(self.data.xpos[self.finger_bodies].mean(axis=1))
        matrix = np.array(matrices).transpose(1, 0, 2, 3)
        quats = Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_quat().reshape(2, -1, 4)
        for side in range(2):
            flip = np.sum(quats[side, :-1] * quats[side, 1:], axis=-1) < 0
            quats[side, 1:] *= np.cumprod(np.where(flip, -1, 1))[:, None]
        return np.array(positions).transpose(1, 0, 2), quats, np.array(jaws).transpose(1, 0, 2)
