"""Constrain HumanLabel base-frame flange actions without changing their timeline."""

import json
import runpy

import numpy as np
import osqp
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation, Slerp

from humanlabel.workflows.piperx_retarget import (
    PiperKinematics,
    flange_to_jaw_midpoint,
    skew,
)

from .piperx_motion_constraints import (
    ASSETS,
    DEPLOYMENT,
    HUMANLABEL,
    SIDES,
    SMOOTH_ACCELERATION,
    SMOOTH_JERK,
    SWEEP_SAMPLES,
    MotionGuard,
)
from .piperx_robot_targets import (
    align_quaternion_sign,
    elbow_preference,
    grip_events,
    grip_targets,
    separate_arms,
    standby_weight,
    wrist_branch,
)

TELEOP = HUMANLABEL.parent / "PiperX_Teleop"
SDK = runpy.run_path(str(TELEOP / "vendor/pyAgxArm-master/pyAgxArm/api/constants.py"))
MDH = np.array(SDK["ROBOT_MDH_PRESET"]["piper_x"])
BOUNDS = np.array([SDK["ROBOT_JOINT_LIMIT_PRESET_RAD"]["piper_x"][f"joint{i}"] for i in range(1, 7)])


def inverse_flange(xyz, rotation, *, tool_length=None):
    """Piper X inverse on the forward wrist, home elbow branch of the SDK MDH chain."""
    d, a, _, offset = MDH.T
    axes = rotation.as_matrix()
    z = axes[:, :, 2]
    wrist = xyz - (d[5] if tool_length is None else tool_length) * z
    j1 = np.arctan2(wrist[:, 1], wrist[:, 0])
    zero = np.zeros(len(j1))
    radial = np.stack((-np.cos(j1), -np.sin(j1), zero), axis=1)
    normal = np.stack((-np.sin(j1), np.cos(j1), zero), axis=1)
    vertical = np.array([0.0, 0.0, 1.0])

    def dot(x, y):
        return np.sum(x * y, axis=1)

    pitch = np.arctan2(z[:, 2], dot(z, radial))
    j5 = np.arcsin(np.clip(-dot(z, normal), -1.0, 1.0))
    along = np.cos(pitch)[:, None] * radial + np.sin(pitch)[:, None] * vertical
    x0 = -np.sin(j5)[:, None] * along - np.cos(j5)[:, None] * normal
    x = axes[:, :, 0]
    j6 = np.arctan2(dot(x, np.cross(z, x0)), dot(x, x0))
    elbow = wrist - a[4] * along
    u, v = dot(elbow, radial), elbow[:, 2] - d[0]
    cosine = (u * u + v * v - a[2] ** 2 - a[3] ** 2) / (2 * a[2] * a[3])
    if tool_length is None and np.any(np.abs(cosine) > 1 + 1e-8):
        raise ValueError("Piper X replay leaves the reachable elbow workspace")
    theta3 = np.arccos(np.clip(cosine, -1.0, 1.0))
    theta2 = np.arctan2(v, u) - np.arctan2(a[3] * np.sin(theta3), a[2] + a[3] * np.cos(theta3))
    angles = np.stack(
        (j1, theta2 - offset[1], theta3 - offset[2], pitch - theta2 - theta3 - offset[3], j5, j6), axis=1
    )
    return (angles + np.pi) % (2 * np.pi) - np.pi


def sdk_fk(joints):
    """Forward check using the SDK modified Denavit-Hartenberg parameters."""
    matrix = np.broadcast_to(np.eye(4), (len(joints), 4, 4)).copy()
    for angles, (d, a, alpha, offset) in zip(joints.T, MDH, strict=True):
        link = np.broadcast_to(np.eye(4), matrix.shape).copy()
        link[:, :3, :3] = Rotation.from_euler(
            "XZ", np.column_stack((np.full(len(angles), alpha), angles + offset))
        ).as_matrix()
        link[:, :3, 3] = [a, -d * np.sin(alpha), d * np.cos(alpha)]
        matrix = matrix @ link
    return matrix[:, :3, 3], Rotation.from_matrix(matrix[:, :3, :3])


def approach(home, first, count):
    """Teleop positions both arms by linear TCP interpolation and SLERP."""
    start, orientation = home
    goal, rotation = first
    fractions = np.linspace(0.0, 1.0, count)
    xyz = start + fractions[:, None] * (goal - start)
    rot = Slerp([0.0, 1.0], Rotation.concatenate([orientation, rotation]))(fractions)
    return inverse_flange(xyz, rot)


def approach_constraints(guard, side, arm, initial, design):
    xyz, rot = sdk_fk(guard.home)
    home = (xyz[side], rot[side])

    def solve(q):
        return approach(home, arm.evaluate(q), 81).ravel()

    angles = solve(initial)
    low, high = np.tile(guard.low[side] + 0.004, 81), np.tile(guard.high[side] - 0.004, 81)
    near = (angles < low + 0.02) | (angles > high - 0.02)
    if not near.any():
        return []
    jac = np.stack([(solve(initial + step) - angles) / 1e-6 for step in np.eye(6) * 1e-6], axis=1)[near]
    offset = jac @ initial - angles[near]
    return [(sparse.csr_matrix(jac) @ design[:6], low[near] + offset, high[near] + offset)]


class SupportPlane:
    """Check moving meshes against z=0 in the corresponding arm's base."""

    def __init__(self, guard):
        from scipy.spatial import ConvexHull

        self.vertices = {}
        self.tools = [[], []]
        model, data = guard.model, guard.data
        for geom, mesh in enumerate(model.geom_dataid):
            if guard.identifiers[geom].endswith("_base_link"):
                continue
            start = model.mesh_vertadr[mesh]
            points = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
            self.vertices[geom] = points[ConvexHull(points).vertices].astype(float)
            if "_gripper_" not in guard.identifiers[geom]:
                continue
            i = guard.geom_side[geom]
            points_trimmed = self.vertices[geom]

            def at(width):
                guard.set_configuration(guard.home, np.full(2, width))
                world = points_trimmed @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
                return (world - data.xpos[guard.tips[i]]) @ data.xmat[guard.tips[i]].reshape(3, 3)

            closed = at(0.0)
            self.tools[i].append((closed, (at(0.05)[0] - closed[0]) / 0.05))

    def constraints(self, i, xyz, rot, widths, fitted, controls):
        # The lowest vertex of each finger or housing supplies a local plane cut.
        up = rot.as_matrix()[:, 2]
        result = []
        for vertices, slide in self.tools[i]:
            contact = vertices[np.argmin(up @ vertices.T, axis=1)] + widths[:, None] * slide
            offset = rot.apply(contact)
            height = xyz[:, 2] + offset[:, 2]
            normal = np.zeros((len(xyz), 6))
            normal[:, 2] = 1.0
            normal[:, 3] = offset[:, 1]
            normal[:, 4] = -offset[:, 0]
            rows = np.arange(len(xyz))
            grad = (
                sparse.csr_matrix(
                    (normal.ravel(), (rows.repeat(6), np.arange(normal.size))),
                    shape=(len(rows), normal.size),
                )
                @ fitted
            )
            result.append((grad, grad @ controls - height + 0.002, np.full(len(rows), np.inf)))
        return result

    def check(self, guard):
        data = guard.data
        axis = guard.from_world[:, 2, :3][guard.geom_side]
        lower = np.sum(data.geom_xpos * axis, axis=1) + guard.from_world[guard.geom_side, 2, 3]
        near = np.flatnonzero(lower - guard.model.geom_rbound < 0.001)
        for geom in near:
            if geom in self.vertices:
                up = axis[geom] @ data.geom_xmat[geom].reshape(3, 3)
                height = lower[geom] + np.min(self.vertices[geom] @ up)
                if height < 0.001:
                    raise ValueError(
                        f"{guard.identifiers[geom]} at {height * 1000:.2f} mm over mounting plane"
                    )


def fill_gaps(values, valid, times):
    """Interpolate each arm independently. Hold the closest target at open ends."""
    known = np.flatnonzero(valid)
    if not known.size:
        raise ValueError("No observed HumanLabel action for one arm")
    filled = values.copy()
    if len(known) == 1:
        filled[:] = values[known[0]]
    elif not valid.all():
        for j in (0, 1, 2, 7):
            filled[:, j] = np.interp(times, times[known], values[known, j])
        rotations = Slerp(times[known], Rotation.from_quat(values[known, 3:7]))
        filled[~valid, 3:7] = rotations(np.clip(times[~valid], *times[known[[0, -1]]])).as_quat()
    return filled


def spline_basis(t, samples=None):
    # A uniform cubic spline has derivatives in the convex hull of the
    # corresponding control-point differences divided by the knot spacing.
    intervals = max(1, round(t[-1] / 0.15))
    h = t[-1] / intervals
    if samples is None:
        samples = t
    basis = BSpline.design_matrix(samples / t[-1] * intervals, np.arange(-3, intervals + 4), 3)
    return sparse.csc_matrix(basis), h


def bounded_fit(design, target, low, high, rates, h, extra=()):
    dim = len(low)
    count = design.shape[1] // dim
    mat = sparse.eye(count * dim, format="csc")
    constraints = [(mat, np.tile(low, count), np.tile(high, count)), *extra]
    for order, rate in enumerate(rates, 1):
        mat = mat[dim:] - mat[:-dim]
        limit = np.broadcast_to(rate, (count - order, dim)).ravel() * h**order * 0.99
        # Teleop approaches the start separately and holds both endpoints.
        if order == 1 and count >= 7:
            limit[: 2 * dim] = 0.0
            limit[-2 * dim :] = 0.0
        constraints.append((mat, -limit, limit))
    operators, lower, upper = zip(*constraints)
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.triu(design.T @ design, format="csc"),
        q=-design.T @ target,
        A=sparse.vstack(operators, format="csc"),
        l=np.concatenate(lower),
        u=np.concatenate(upper),
        verbose=False,
        polishing=True,
        eps_abs=1e-6,
        eps_rel=1e-6,
        max_iter=30000,
    )
    result = solver.solve(raise_error=False)
    if result.info.status_val not in (1, 2) or not np.isfinite(result.x).all():
        raise ValueError(f"Piper X action limit solver failed: {result.info.status}")
    return result.x


def linearize(arm, q):
    xyz, rotations = np.empty((len(q), 3)), np.empty((len(q), 4))
    jac = np.empty((len(q), 6, 6))
    for i, frame in enumerate(q):
        xyz[i], orientation = arm.evaluate(frame)
        rotations[i] = orientation.as_quat()
        jac[i, :3] = arm.position_jacobian
        jac[i, 3:] = arm.rotation_jacobian
    return xyz, Rotation.from_quat(rotations), jac


def speed_constraints(matrix, q, delta, dt, speed):
    """Linearize the per-interval norm along the current direction of motion."""
    length = np.linalg.norm(delta, axis=1)
    rows = np.flatnonzero(length > 0.8 * speed * dt)
    if not len(rows):
        return []
    # Only constrain intervals close to their limit. Verify exact norms after FK.
    index = (3 * rows[:, None] + np.arange(3)).ravel()
    direction = delta[rows] / length[rows, None]
    projection = sparse.kron(sparse.eye(len(rows)), np.ones((1, 3)), format="csr")
    jac = projection @ (matrix[index + 3] - matrix[index]).multiply(direction.ravel()[:, None])
    offset = np.sum(direction * np.diff((matrix @ q).reshape(-1, 3), axis=0)[rows], axis=1) - length[rows]
    bound = 0.96 * speed * dt[rows]
    return [(jac, offset - bound, offset + bound)]


def fit_opening(basis, h, command, task, side, maximum, speed, dt):
    """Keep the midpoint of each open/close transition between its source frames."""
    events, midpoint = grip_events(command, task, side, maximum, dt)
    design, target = basis, command
    if events.size:
        # Soft anchors yield to speed/acceleration limits on very short grasps.
        anchors = (basis[events - 1] + basis[events]) * 0.5
        weight = 40.0
        design = sparse.vstack((basis, weight * anchors), format="csc")
        target = np.r_[command, np.full(len(events), weight * midpoint)]
    return bounded_fit(design, target, [0.0], [maximum], [speed, 0.35, 1.0], h)


def limit_arm(guard, plane, side, values, times, cfg, task, observed):
    arm = PiperKinematics(ASSETS / "piper_x_description.urdf")
    basis, h = spline_basis(times)
    design = sparse.kron(basis, sparse.eye(6), format="csc")
    max_width = guard.width_max[side]
    frame_dt = np.median(np.diff(times))
    command, wide = grip_targets(values[:, 7], task, side, max_width, frame_dt)
    width = fit_opening(basis, h, command, task, side, max_width, guard.width_speed, frame_dt)
    widths = np.clip(basis @ width, 0.0, max_width)
    goal = Rotation.from_quat(values[:, 3:7])
    seed = inverse_flange(values[:, :3], goal, tool_length=0.035)
    low, high = guard.low[side] + 0.005, guard.high[side] - 0.005
    low[3], high[3] = low[3] + 0.012, high[3] - 0.012
    low[4], high[4] = max(low[4], -1.20), min(high[4], 1.20)
    low[2] = max(low[2], -MDH[2, 3] + 0.05)
    home = guard.home[side]
    goal, swap = wrist_branch(seed, goal, home, low, high)
    offset = flange_to_jaw_midpoint(ASSETS / "piper_x_with_gripper_description.xacro")
    home_xyz, home_rot = arm.evaluate(home)
    jaw = values[:, :3] + goal.apply(offset)
    idle = standby_weight(
        times, jaw, np.where(wide, 0.0, values[:, 7]), home_xyz + home_rot.apply(offset), observed
    )
    seed = seed + idle[:, None] * (home - seed)
    pos = values[:, :3].copy()
    transit = idle > 0
    if transit.any():
        pos[transit], goal[transit], _ = linearize(arm, seed[transit])
    desired_jaw = pos + goal.apply(offset)
    elbow, weight = elbow_preference(seed, idle, widths, np.pi / 2 - MDH[1, 3], frame_dt)
    shoulder = design[1::6].multiply(weight[:, None])
    speed = np.minimum(guard.speed, guard.deployment_speed[side])
    rates = [speed, 0.82 * SMOOTH_ACCELERATION, 0.70 * SMOOTH_JERK]
    controls = bounded_fit(design, np.clip(seed, low, high).ravel(), low, high, rates, h)
    dt = np.diff(times)
    min_xyz, max_xyz = guard.box_min[side] + 0.0005, guard.box_max[side] - 0.0005
    for iteration in range(12):
        q = (design @ controls).reshape(-1, 6)
        xyz, rot, jac = linearize(arm, q)
        error = np.column_stack((pos - xyz, (goal * rot.inv()).as_rotvec()))
        indices = np.arange(len(q))
        jacobian = sparse.bsr_matrix((jac, indices, np.arange(len(q) + 1)), shape=(q.size, q.size))
        fitted = (jacobian @ design).tocsr()
        cart = fitted[(6 * indices[:, None] + np.arange(3)).ravel()]
        angular = fitted[(6 * indices[:, None] + np.arange(3, 6)).ravel()]
        shift = cart @ controls - xyz.ravel()
        extra = [(cart, shift + np.tile(min_xyz, len(q)), shift + np.tile(max_xyz, len(q)))]
        extra += plane.constraints(side, xyz, rot, widths, fitted, controls)
        extra += approach_constraints(guard, side, arm, q[0], design)
        extra += speed_constraints(cart, controls, np.diff(xyz, axis=0), dt, cfg["max_speed_m_s"])
        extra += speed_constraints(
            angular, controls, (rot[1:] * rot[:-1].inv()).as_rotvec(), dt, cfg["max_rotation_rad_s"]
        )
        # Keep the source frame's grasp point fixed when the tool must tilt.
        pad = rot.apply(offset)
        tool_jac = jac[:, :3] - skew(pad) @ jac[:, 3:]
        jaw_fit = (
            sparse.bsr_matrix((tool_jac, indices, np.arange(len(q) + 1)), shape=(3 * len(q), q.size))
            @ design
        )
        wrist = np.tile([0.32, 0.32, 0.32, 0.062, 0.062, 0.062], len(q))
        prior = (0.012 + 0.055 * idle).repeat(6)
        objective = sparse.vstack(
            (
                jaw_fit,
                fitted.multiply(wrist[:, None]),
                shoulder,
                design.multiply(prior[:, None]),
                0.017 * design,
            ),
            format="csc",
        )
        target = np.r_[
            jaw_fit @ controls + (desired_jaw - xyz - pad).ravel(),
            wrist * (error.ravel() + fitted @ controls),
            weight * elbow,
            prior * seed.ravel(),
            0.017 * q.ravel(),
        ]
        updated = bounded_fit(objective, target, low, high, rates, h, extra)
        change = np.max(np.abs(updated - controls))
        controls = 0.5 * (updated + controls) if iteration > 0 and change > 0.01 else updated
        if change < 2e-4:
            break
    replay_times = interleave(times)
    replay, _ = spline_basis(times, replay_times)
    return (
        replay @ controls.reshape(-1, 6),
        np.clip(replay @ width, 0.0, max_width),
        dict(standby=idle, gripper_target_m=command, wrist_swapped=swap, wide_grasp=wide),
    )


def interleave(times):
    return np.r_[np.column_stack((times[:-1], (times[:-1] + times[1:]) / 2)).ravel(), times[-1]]


def check_range(values, low, high, name):
    bad = ~np.isfinite(values) | (values < low - 1e-8) | (values > high + 1e-8)
    if bad.any():
        raise ValueError(f"{name} outside limits at {np.argwhere(bad)[0].tolist()}")


def check_ticks(trajectory, config):
    """Run the Teleop sampler at nominal controller ticks including both holds."""
    hz = config["control_hz"]
    ticks = np.arange(-3, int(np.ceil(trajectory.duration * hz)) + 4) / hz
    actions = np.array([trajectory.sample(t) for t in ticks])
    peaks = {}
    for i, side in enumerate(SIDES):
        part = actions[:, i * 8 : i * 8 + 8]
        angles = inverse_flange(part[:, :3], Rotation.from_quat(part[:, 3:7]))
        maximum = config["arms"][side].get("joint_max_speed_rad_s", 2.0)
        rates = (maximum, SMOOTH_ACCELERATION, SMOOTH_JERK)
        peaks[side] = []
        for order, bound in enumerate(rates, 1):
            value = np.abs(np.diff(angles, n=order, axis=0)) * hz**order
            check_range(value, 0.0, bound, f"{side} Teleop joint derivative order {order}")
            peaks[side].append(float(value.max()))
    return peaks


def check_path(guard, plane, q, width, times, config):
    """Check the exported joint solution and the interpolated Cartesian replay."""
    pos, quat, _ = guard.poses(q, width)
    home_xyz, home_rot = sdk_fk(guard.home)
    align_quaternion_sign(quat, home_rot)
    steps = len(SWEEP_SAMPLES) + 1
    dense_t = np.r_[
        (times[:-1, None] + np.diff(times)[:, None] * np.arange(steps) / steps).ravel(), times[-1]
    ]
    dense_q, dense_w, starts, report = [], [], [], {}
    for i, side in enumerate(SIDES):
        cfg = config["arms"][side]
        rot = Rotation.from_quat(quat[i])
        dt = np.diff(times)
        rotation_speed = (rot[1:] * rot[:-1].inv()).magnitude() / dt
        linear_speed = np.linalg.norm(np.diff(pos[i], axis=0), axis=1) / dt
        opening_speed = np.abs(np.diff(width[i])) / dt
        check_range(pos[i], guard.box_min[i], guard.box_max[i], f"{side} workspace")
        check_range(width[i], 0.0, guard.width_max[i], f"{side} width")
        check_range(linear_speed, 0.0, cfg["max_speed_m_s"], f"{side} translation rate")
        check_range(rotation_speed, 0.0, cfg["max_rotation_rad_s"], f"{side} angular rate")
        check_range(opening_speed, 0.0, guard.width_speed, f"{side} gripper rate")
        check_range(q[i], guard.low[i], guard.high[i], f"{side} joint angles")
        dense_xyz = np.stack([np.interp(dense_t, times, x) for x in pos[i].T], axis=1)
        dense_rot = Slerp(times, rot)(dense_t)
        sdk_q = inverse_flange(dense_xyz, dense_rot)
        start = approach((home_xyz[i], home_rot[i]), (pos[i, 0], rot[0]), 501)
        check_range(start, guard.low[i], guard.high[i], f"{side} home approach")
        starts.append(start)
        actual, angles = sdk_fk(sdk_q)
        check_range(np.linalg.norm(actual - dense_xyz, axis=1), 0.0, 1e-7, "SDK position FK")
        check_range((angles * dense_rot.inv()).magnitude(), 0.0, 1e-7, "SDK rotation FK")
        check_range(sdk_q, guard.low[i], guard.high[i], f"{side} SDK IK")
        limit = np.minimum(guard.deployment_speed[i], guard.speed)
        check_range(
            np.abs(np.diff(sdk_q, axis=0)) / np.diff(dense_t)[:, None],
            0.0,
            limit,
            f"{side} interpolated joint speed",
        )
        # Every CSV row must retain a continuous branch on the real arm model.
        check_range(np.abs(sdk_q[::steps] - q[i]), 0.0, 0.02, f"{side} SDK/URDF joint disagreement")
        dense_q.append(sdk_q)
        dense_w.append(np.interp(dense_t, times, width[i]))
        peak = []
        for order, bound in enumerate((limit, SMOOTH_ACCELERATION, SMOOTH_JERK), 1):
            largest = 0.0
            for joints in (q[i], sdk_q[::steps]):
                sample_t = times
                for _ in range(order):
                    joints = np.diff(joints, axis=0) / np.diff(sample_t)[:, None]
                    sample_t = (sample_t[1:] + sample_t[:-1]) / 2
                check_range(np.abs(joints), 0.0, bound, f"{side} joint derivative order {order}")
                largest = max(largest, float(np.max(np.abs(joints))))
            peak.append(largest)
        report[side] = dict(
            max_tcp_m_s=float(linear_speed.max()),
            max_rotation_rad_s=float(rotation_speed.max()),
            max_gripper_m_s=float(opening_speed.max()),
            max_joint_rad_s=peak[0],
            max_acceleration_rad_s2=peak[1],
            max_jerk_rad_s3=peak[2],
            min_sdk_margin_deg=float(
                np.rad2deg(np.minimum(sdk_q - BOUNDS[:, 0], BOUNDS[:, 1] - sdk_q).min())
            ),
        )
    for joints, openings in (
        (q, width),
        (np.stack(dense_q), np.stack(dense_w)),
        (np.stack(starts), np.tile(guard.home_gripper[:, None], (1, 501))),
    ):
        for i, (frame, opening) in enumerate(zip(joints.transpose(1, 0, 2), openings.T)):
            problems = guard.violations(frame, opening)
            if problems:
                raise ValueError(
                    f"Piper X workspace/mesh violation at sample {i}/{len(openings.T)}: {problems}"
                )
            plane.check(guard)
    return pos, quat, report


def limit_actions(transforms, stamps, commands, observed, *, task="", diagnostics=None, pinch=None):
    config = json.loads(DEPLOYMENT.read_text())
    guard = MotionGuard(transforms, use_robot_opening=True)
    plane = SupportPlane(guard)
    if any(np.any(config["arms"][side]["tcp_offset"]) for side in SIDES):
        raise ValueError("HumanLabel flange actions require a zero TCP offset")
    margin = np.deg2rad([config["arms"][s]["joint_limit_stop_margin_deg"] for s in SIDES])[:, None]
    guard.low = np.maximum(guard.low, BOUNDS[:, 0] + margin)
    guard.high = np.minimum(guard.high, BOUNDS[:, 1] - margin)
    times = np.array(stamps, dtype=float)
    if len(times) < 4 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected at least four frames and increasing finite timestamps")
    times -= times[0]
    if commands.shape != (len(times), 16) or observed.shape != (2, len(times)):
        raise ValueError("Expected a pair of base-frame actions per video frame")
    originals = commands.reshape(-1, 2, 8).transpose(1, 0, 2)
    paths, targets = [], []
    for i, side in enumerate(SIDES):
        valid = observed[i] & np.isfinite(originals[i]).all(1)
        valid &= np.linalg.norm(originals[i, :, 3:7], axis=1) > 1e-8
        original = originals[i].copy()
        if pinch is not None:
            original[:, 7] = pinch[i]
        target = fill_gaps(original, valid, times)
        targets.append(target)
        paths.append(limit_arm(guard, plane, i, target, times, config["arms"][side], task, valid))
    joints, openings, details = zip(*paths)
    replay_q, replay_w = np.stack(joints), np.stack(openings)
    separation = separate_arms(guard, replay_q, replay_w, interleave(times))
    if diagnostics is not None:
        diagnostics.update({key: np.stack([v[key] for v in details]) for key in details[0]})
        diagnostics["separation_rad"] = separation[::2]
    q, widths = replay_q[:, ::2], replay_w[:, ::2]
    rp, rr, replay_report = check_path(guard, plane, replay_q, replay_w, interleave(times), config)
    replay = np.concatenate((rp, rr, replay_w[..., None]), axis=2).transpose(1, 0, 2).reshape(-1, 16)
    pos, quat, report = check_path(guard, plane, q, widths, times, config)
    for i, side in enumerate(SIDES):
        target = targets[i]
        events, midpoint = grip_events(
            details[i]["gripper_target_m"], task, i, guard.width_max[i], np.median(np.diff(times))
        )
        if midpoint is not None:
            actual = np.flatnonzero(np.diff(widths[i] < midpoint)) + 1
            report[side].update(
                gripper_midpoint_m=midpoint,
                target_transition_frames=events.tolist(),
                command_transition_frames=actual.tolist(),
            )
        pos_delta = np.linalg.norm(pos[i] - target[:, :3], axis=1)
        angle = (Rotation.from_quat(quat[i]) * Rotation.from_quat(target[:, 3:7]).inv()).magnitude()
        offset = flange_to_jaw_midpoint(ASSETS / "piper_x_with_gripper_description.xacro")
        tip = pos[i] + Rotation.from_quat(quat[i]).apply(offset)
        source_tip = target[:, :3] + Rotation.from_quat(target[:, 3:7]).apply(offset)
        engaged = observed[i] & ((target[:, 7] < 0.045) | details[i]["wide_grasp"])
        if engaged.any():
            delta = np.linalg.norm(tip[engaged] - source_tip[engaged], axis=1)
            report[side]["grasp_midpoint_delta_mm_p50_p95_max"] = np.percentile(
                delta * 1000, [50, 95, 100]
            ).tolist()
        report[side].update(
            position_change_mm_p50_p95_max=np.percentile(1000 * pos_delta, [50, 95, 100]).tolist(),
            rotation_change_deg_p50_p95_max=np.percentile(np.rad2deg(angle), [50, 95, 100]).tolist(),
        )
    flat = np.concatenate((pos, quat, widths[..., None]), axis=2).transpose(1, 0, 2).reshape(-1, 16)
    np.testing.assert_allclose(replay[::2], flat, atol=1e-10, rtol=0)
    return flat, q, widths, report, replay, replay_report
