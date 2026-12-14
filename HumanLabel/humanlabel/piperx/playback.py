"""Read the frame-aligned CSV, camera mount and corresponding joint solution."""

import argparse
import csv
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

from humanlabel.workflows.piperx_retarget import load_base_transforms

from .piperx_constrained_retarget import TRACE, validate_constraint_trace
from .piperx_motion_constraints import SIDES, MotionGuard


class Playback:
    def __init__(self, episode: Path, labels: Path):
        self.ep = episode
        self.transforms = load_base_transforms(episode / "extrinsics.yaml")
        validate_constraint_trace(labels, "action_correct.csv")
        with np.load(labels / TRACE) as t:
            self.ts = t["timestamps"]
            self.q = t["joints"]
            self.observed = t["observed"]
            self.w = t["gripper_m"]
            self.a = t["action"].reshape(-1, 2, 8).transpose(1, 0, 2)
            if tuple(t["sides"]) != SIDES or not np.array_equal(self.w, self.a[:, :, 7]):
                raise ValueError("Arm order or gripper openings disagree with actions")
        self.n = len(self.ts)
        manifest = json.loads((episode / "manifest.json").read_text(encoding="utf-8-sig"))
        if self.n != manifest["frames"] or not np.isclose(float(manifest["fps"]), 30):
            raise ValueError("Expected one label per frame of a 30 Hz episode")
        with (episode / "timestamps.csv").open(encoding="utf-8-sig", newline="") as f:
            frames = list(csv.DictReader(f))
        if [r["timestamp_unix_s"] for r in frames] != self.ts.tolist() or any(
            int(r["frame_index"]) != i for i, r in enumerate(frames)
        ):
            raise ValueError("Timestamps do not match the source video")
        if not np.allclose(np.diff(self.ts.astype(float)), 1 / 30, rtol=0, atol=1e-5):
            raise ValueError("Expected uniformly sampled 30 Hz timestamps")

        if not all(np.isfinite(a).all() for a in (self.a, self.q, self.w)):
            raise ValueError("Non-finite replay commands")
        self.guard = MotionGuard(self.transforms, use_robot_opening=True)
        self.check()

    def pose(self, i):
        self.guard.set_configuration(self.q[:, i], self.w[:, i])
        mj.mj_forward(self.guard.model, self.guard.data)

    def check(self):
        """Require the joint solution and both finger gaps to reproduce every CSV row."""
        g = self.guard
        fingers = np.asarray(g.finger_bodies)
        for i in range(self.n):
            self.pose(i)
            row = self.a[:, i]
            rot = g.from_world[:, :3, :3] @ g.data.xmat[g.tips].reshape(2, 3, 3)
            gaps = np.linalg.norm(g.data.xpos[fingers[:, 0]] - g.data.xpos[fingers[:, 1]], axis=1)
            for actual, expected in (
                (g.flange_in_base(), row[:, :3]),
                (rot, R.from_quat(row[:, 3:7]).as_matrix()),
                (gaps, row[:, 7]),
            ):
                if not np.allclose(actual, expected, rtol=0, atol=1e-8):
                    raise ValueError(f"MuJoCo forward kinematics disagree with actions at frame {i}")

    def view(self):
        import mujoco.viewer

        self.pose(0)
        with mujoco.viewer.launch_passive(self.guard.model, self.guard.data) as viewer:
            viewer.cam.lookat[:] = self.guard.base_transform[:, :3, 3].mean(axis=0) + [0.30, 0, 0.20]
            viewer.cam.distance = 1.55
            viewer.cam.azimuth = 0
            viewer.cam.elevation = -27
            start = time.monotonic()
            for i in range(self.n):
                if not viewer.is_running():
                    break
                self.pose(i)
                viewer.sync()
                time.sleep(max(0, start + (i + 1) / 30 - time.monotonic()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="Folder with action_correct.csv and action_joint_constraints.npz",
    )
    parser.add_argument("--output", type=Path, help="Save a synchronized comparison MP4")
    parser.add_argument("--view", action="store_true", help="Open the MuJoCo viewer on a graphical desktop")
    parser.add_argument("--max-frames", type=int, help="Limit MP4 preview length")
    args = parser.parse_args(argv)
    src = Playback(args.episode, args.labels)
    print(f"Verified {src.n} frames against MuJoCo forward kinematics")
    if args.output:
        from .render import render

        render(src, args.output, args.max_frames)
    if args.view:
        src.view()
