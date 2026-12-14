"""Regression checks for the frame-aligned Piper X label projection."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .bucket_io import validate_action
from .label_action_correct import validate_robot_action
from .piperx_action_limits import fill_gaps, fit_opening, spline_basis
from .piperx_constrained_retarget import HEADER
from .piperx_robot_targets import (
    align_quaternion_sign,
    grip_events,
    grip_targets,
    standby_weight,
    wrist_branch,
)


class RobotTargets(unittest.TestCase):
    def test_close_and_release_stay_on_frame_under_rate_limit(self):
        t = np.arange(240) / 30.0
        span = np.r_[np.full(70, 0.09), np.full(80, 0.03), np.full(90, 0.088)]
        span[100] = 0.10
        task = "20261207_整理玩具(L1)"
        command, wide = grip_targets(span, task, 0, 0.10, 1 / 30)
        self.assertFalse(wide.any())
        self.assertAlmostEqual(command[100], 0.01048)
        events, level = grip_events(command, task, 0, 0.10, 1 / 30)
        np.testing.assert_array_equal(events, [70, 150])
        basis, h = spline_basis(t)
        opening = basis @ fit_opening(basis, h, command, task, 0, 0.1, 0.05, 1 / 30)
        np.testing.assert_array_equal(np.flatnonzero(np.diff(opening < level)) + 1, events)
        self.assertLessEqual(np.abs(np.diff(opening)).max() * 30, 0.05)

    def test_wide_grasp_needs_openings_on_both_sides(self):
        width = np.repeat([0.092, 0.062, 0.105], [60, 120, 60])
        target, held = grip_targets(width, "整理牙具", 0, 0.1, 1 / 30)
        np.testing.assert_array_equal(np.flatnonzero(held), np.arange(60, 180))
        np.testing.assert_allclose(target[held], 0.0)
        for partial in (width[:180], width[60:], width[60:180]):
            self.assertFalse(grip_targets(partial, "整理牙具", 0, 0.1, 1 / 30)[1].any())

    def test_uncalibrated_task_keeps_measured_span(self):
        width = np.repeat([0.02, 0.056, 0.12], 30)
        target, wide = grip_targets(width, "unknown", 0, 0.1, 1 / 30)
        np.testing.assert_allclose(target, np.minimum(width, 0.1))
        self.assertFalse(wide.any())

    def test_standby_requires_resting_hand(self):
        t = np.arange(150) / 30.0
        xyz = np.tile([0.20, 0.0, 0.03], (len(t), 1))
        home = np.array([0.20, 0.0, 0.21])
        opened = np.full(len(t), 0.08)
        valid = np.ones(len(t), bool)
        np.testing.assert_allclose(standby_weight(t, xyz, opened, home, valid), 1.0)
        for tip, span, keep in (
            (xyz, opened, ~valid),
            (xyz, opened * 0.4, valid),
            (xyz + [0.0, 0.0, 0.1], opened, valid),
            (xyz + [0.3, 0.0, 0.0], opened, valid),
        ):
            self.assertFalse(standby_weight(t, tip, span, home, keep).any())

    def test_whole_clip_wrist_branch_preserves_approach_axis(self):
        seed = np.zeros((20, 6))
        seed[:, 5] = 2.5
        goal = Rotation.from_euler("z", seed[:, 5:6])
        low, high = np.full(6, -3.0), np.full(6, 3.0)
        rotated, swapped = wrist_branch(seed, goal, np.zeros(6), low, high)
        self.assertTrue(swapped)
        np.testing.assert_allclose(rotated.apply([0, 0, 1]), goal.apply([0, 0, 1]))
        np.testing.assert_allclose(seed[:, 5], 2.5 - np.pi)
        seed[:, 5] = 2.5
        seed[-1, 5] = 0.01
        self.assertFalse(wrist_branch(seed, goal, np.zeros(6), low, high)[1])

    def test_quaternion_sign_and_interpolated_gap(self):
        q = -Rotation.identity(10).as_quat().reshape(2, 5, 4)
        align_quaternion_sign(q, Rotation.identity(2))
        np.testing.assert_allclose(q[:, :, 3], 1.0)
        source = np.zeros((5, 8))
        source[:, 3:7] = q[0]
        source[-1, 0] = 0.08
        valid = np.array([True, False, False, False, True])
        source[~valid] = np.nan
        filled = fill_gaps(source, valid, np.arange(5) / 30.0)
        np.testing.assert_allclose(filled[:, 0], np.linspace(0, 0.08, 5))
        np.testing.assert_allclose(filled[:, 3:7], q[0])

    def test_robot_opening_does_not_change_raw_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            ep = Path(folder)
            (ep / "manifest.json").write_text('{"frames":1}')
            (ep / "timestamps.csv").write_text("timestamp_unix_s\n1\n")

            def write(opening):
                with (ep / "action.csv").open("w", newline="") as dest:
                    out = csv.writer(dest)
                    out.writerow(HEADER)
                    out.writerow([1] + [0, 0, 0, 0, 0, 0, 1, opening] * 2)

            write(0.10)
            validate_robot_action(ep)
            with self.assertRaises(ValueError):
                validate_action(ep)
            write(0.101)
            with self.assertRaises(ValueError):
                validate_robot_action(ep)


if __name__ == "__main__":
    unittest.main()
