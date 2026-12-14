"""Frame-preserving Piper X targets fitted to annotated HumanLabel grasps."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

# Median of per-episode median low-opening commands (<45 mm), in meters.
# Estimated from three Piper X demonstrations per task.
# These are target commands, not measured gaps between the finger pads.
CLOSED_M = {
    "收好餐具": (0.0, 0.0),
    "整理玩具": (0.01048, 0.01045),
    "整理牙具": (0.0, 0.0),
    "补充台面纸巾": (0.00034, 0.00306),
    "拿下指定商品": (0.03128, 0.0),
}


def smoothstep(u):
    x = np.clip(u, 0.0, 1.0)
    return x * x * x * (10 + x * (-15 + 6 * x))


def wide_grasp(width, dt):
    """A wide grasp must be bracketed by two distinctly wider openings."""
    held = np.zeros(len(width), dtype=bool)
    context = max(1, round(1.8 / dt))
    edges = np.flatnonzero(np.diff(np.r_[False, width < 0.074, False]))
    for start, stop in edges.reshape(-1, 2):
        if (stop - start) * dt < 1.0 or not start or stop == len(width):
            continue
        inside = width[start:stop]
        # Narrow pinches already have a directly observable close event.
        if np.min(inside) < 0.049 or np.median(inside) > 0.068:
            continue
        before = width[max(0, start - context) : start]
        after = width[stop : stop + context]
        peak = min(np.percentile(before, 90), np.percentile(after, 90))
        if peak >= 0.085 and peak - np.median(inside) >= 0.020:
            held[start:stop] = True
    return held


def closed_target(task, side):
    return next((v[side] for name, v in CLOSED_M.items() if name in task), None)


def grip_targets(span, task, side, maximum, dt):
    """Map sustained pinch/release to a robot command on the source clock."""
    target = closed_target(task, side)
    if target is None:
        return np.clip(span, 0.0, maximum), np.zeros(len(span), bool)
    width = median_filter(span, size=2 * round(0.075 / dt) + 1, mode="nearest")
    # Use both thresholds below the human capture ceiling (70 mm).
    opened = smoothstep((width - 0.045) / 0.014)
    wide = wide_grasp(width, dt)
    opened[wide] = 0.0
    held = np.minimum(width, target)
    return np.clip(held + opened * (maximum - held), 0.0, maximum), wide


def grip_events(command, task, side, maximum, dt):
    """Locate sustained changes of grasp intent on the original frame grid."""
    closed = closed_target(task, side)
    if closed is None or closed >= maximum:
        return np.empty(0, dtype=int), None
    midpoint = (closed + maximum) / 2
    held = median_filter(command < midpoint, 2 * round(0.14 / dt) + 1, mode="nearest")
    return np.flatnonzero(np.diff(held)) + 1, midpoint


def standby_weight(t, jaw, span, home_jaw, valid):
    """Require sustained, observed, stationary, open hands in the near-table rest area."""
    dt = np.median(np.diff(t))
    smooth = gaussian_filter1d(jaw, 0.13 / dt, axis=0, mode="nearest")
    speed = np.linalg.norm(np.gradient(smooth, t, axis=0), axis=1)
    near = np.linalg.norm(smooth[:, :2] - home_jaw[:2], axis=1) < 0.17
    quiet = near & (smooth[:, 2] < 0.08) & (speed < 0.10) & (span >= 0.056)
    quiet = median_filter(quiet.astype(float), 2 * round(0.16 / dt) + 1, mode="nearest") > 0.5
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    weight = np.zeros_like(t)
    for start, end in edges.reshape(-1, 2):
        if np.count_nonzero(valid[start:end]) * dt < 0.75:
            continue
        # Blend on the idle side of the reach. No motion is time-shifted.
        ramp_in = 1.0 if start == 0 else smoothstep((t - t[start] + 0.42) / 2.15)
        ramp_out = 1.0 if end == len(t) else smoothstep((t[end - 1] - t + 0.42) / 2.15)
        weight = np.maximum(weight, ramp_in * ramp_out)
    return weight * smoothstep((span - 0.045) / 0.011)


def elbow_preference(seed, idle, width, vertical, dt):
    """Bias near-vertical upper arms away from vertical, less during a grasp."""
    tilt = seed[:, 1] - vertical
    direction = np.tanh(gaussian_filter1d(tilt, 0.33 / dt, mode="nearest") / np.deg2rad(4.0))
    target = vertical + direction * np.maximum(abs(tilt), np.deg2rad(39.0))
    free = np.clip((width - 0.035) / 0.035, 0.0, 1.0)
    weight = (0.024 + 0.023 * free) * (1.0 - idle)
    return gaussian_filter1d(target, 0.20 / dt, mode="nearest"), weight


def wrist_branch(seed, goal, home, low, high):
    """Choose one whole-clip finger assignment. Never switch a wrist mid-grasp."""
    angle = seed[:, 5]
    # Add a half-turn about the tool axis, then wrap back to [-pi, pi).
    other = np.remainder(angle, 2 * np.pi) - np.pi
    if (
        np.all((other > low[5]) & (other < high[5]))
        and np.max(np.abs(np.diff(other))) < np.pi
        and np.mean(abs(other - home[5])) < np.mean(abs(angle - home[5]))
    ):
        seed[:, 5] = other
        return goal * Rotation.from_rotvec([0.0, 0.0, np.pi]), True
    return goal, False


def align_quaternion_sign(quats, home):
    """Choose the continuous xyzw representative closest to the robot home."""
    for side, ref in enumerate(home.as_quat(canonical=True)):
        if np.median(quats[side] @ ref) < 0.0:
            quats[side] *= -1


def separate_arms(guard, q, widths, t):
    """Try small, smooth base yaw corrections, subject to full path revalidation."""
    import mujoco

    cross = guard.geom_side[guard.pairs[:, 0]] != guard.geom_side[guard.pairs[:, 1]]
    pairs = guard.pairs[cross]
    radii = guard.radius[cross]

    def clear(index, shift):
        pose = q[:, index].copy()
        pose[:, 0] += (shift, -shift)
        guard.set_configuration(pose, widths[:, index])
        centers = guard.data.geom_xpos
        delta = centers[pairs[:, 0]] - centers[pairs[:, 1]]
        near = np.linalg.norm(delta, axis=1) < radii + 0.001
        return all(
            mujoco.mj_geomDistance(guard.model, guard.data, int(a), int(b), 0.002, None) >= 0.001
            for a, b in pairs[near]
        )

    near = np.array([i for i in range(len(t)) if not clear(i, 0.0)], dtype=int)
    correction = np.zeros(len(t))
    if len(near):
        # Merge overlapping ramps so a short gap never causes a flicker.
        ramp = 1.05
        for group in np.split(near, np.flatnonzero(np.diff(t[near]) > 2 * ramp) + 1):
            interval = range(group[0], group[-1] + 1)
            shift = next(
                (
                    sign * angle
                    for angle in (0.002, 0.004, 0.008, 0.012, 0.018, 0.024)
                    for sign in (1, -1)
                    if all(clear(i, sign * angle) for i in interval)
                ),
                None,
            )
            if shift is None:
                raise ValueError(f"Unable to separate both arms near {t[group[0]]:.3f} s")
            distance = np.maximum(t[group[0]] - t, t - t[group[-1]])
            correction += shift * smoothstep(1.0 - distance / ramp)
        q[0, :, 0] += correction
        q[1, :, 0] -= correction
    return correction
