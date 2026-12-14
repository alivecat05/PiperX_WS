"""Small data types, pose mapping, and time-alignment rules."""
from collections import deque
from dataclasses import dataclass
from itertools import product
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = ("head", "left_wrist", "right_wrist")
ARMS = ("left", "right")
VECTOR_NAMES = [f"{side}.{field}" for side in ARMS
                for field in ("x", "y", "z", "qx", "qy", "qz", "qw", "gripper_m")]
ACTION_SEMANTICS = "absolute TCP target + gripper width; last host-dispatched command <= observation time"


@dataclass(frozen=True)
class Sample:
    t: float  # Host monotonic seconds, never wall clock or headset clock.
    value: object


class History:
    def __init__(self, capacity=240):
        self.items = deque(maxlen=capacity)
        self.lock = Lock()

    def add(self, t, value):
        with self.lock:
            if self.items and t <= self.items[-1].t:
                return  # Do not renew cached feedback or accept clock regressions.
            self.items.append(Sample(t, value))

    def snapshot(self):
        with self.lock:
            return list(self.items)

    def latest(self):
        with self.lock:
            return self.items[-1] if self.items else None

    def select(self, t, tolerance, causal=False):
        items = self.snapshot()
        if causal:
            items = [x for x in items if x.t <= t]
        sample = min(items, key=lambda x: abs(x.t - t), default=None)
        return sample if sample and abs(sample.t - t) <= tolerance else None

    def fps(self, now, window=2.):
        items = [x for x in self.snapshot() if now - window <= x.t <= now]
        if len(items) < 2 or now - items[-1].t > .5:
            return 0.
        return (len(items) - 1) / (items[-1].t - items[0].t)


def pose_to_vector(pose6, width):
    return [*pose6[:3], *Rotation.from_euler("xyz", pose6[3:]).as_quat(), width]


def vector_to_pose(vector):
    return [*vector[:3], *Rotation.from_quat(vector[3:7]).as_euler("xyz")]


class PoseMapper:
    """Relative pose clutch: each press captures fresh controller/TCP origins."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.basis = np.array(cfg["xr_to_base"], dtype=float)
        if not (np.allclose(self.basis.T @ self.basis, np.eye(3), atol=1e-6)
                and np.isclose(np.linalg.det(self.basis), 1)):
            raise ValueError("xr_to_base must be a right-handed 3x3 rotation")
        self.anchor = None
        self.orientation_offset = None
        self.calibration_id = 0
        self.target = None
        self.requested_target = None
        self.rate_limited = False

    def release(self, state):
        self.anchor = None
        self.orientation_offset = None
        self.target = list(state)
        self.requested_target = list(state)
        self.rate_limited = False

    def calibrate(self, hand, state):
        """Define the current controller/TCP pair as aligned without moving it."""
        hand_r = Rotation.from_quat(hand["quaternion"])
        basis_r = Rotation.from_matrix(self.basis)
        mapped_hand = basis_r*hand_r*basis_r.inv()
        self.orientation_offset = mapped_hand.inv()*Rotation.from_quat(state[3:7])
        self.anchor = (np.array(hand["position"], dtype=float), hand_r, list(state))
        self.target = list(state)
        self.requested_target = list(state)
        self.rate_limited = False
        self.calibration_id += 1

    def calibration_status(self):
        return {"calibrated": self.anchor is not None, "id": self.calibration_id,
                "xr_to_base": self.basis.tolist(),
                "zone_center_xr": self.anchor[0].tolist() if self.anchor else None,
                "hand_reference_quaternion": self.anchor[1].as_quat().tolist() if self.anchor else None,
                "tcp_reference_quaternion": list(self.anchor[2][3:7]) if self.anchor else None,
                "orientation_offset_quaternion": (self.orientation_offset.as_quat().tolist()
                                                   if self.orientation_offset is not None else None)}

    def _smoothing_alpha(self, error, scale, dt):
        fixed_tau = self.cfg.get("pose_smoothing_s", 0.)
        tremor_tau = self.cfg.get("tremor_smoothing_s", .04)
        # Strong damping close to the held target, with a shorter response time
        # for deliberate displacement. This changes response, never pose scale.
        adaptive_tau = (max(min(.01, tremor_tau), tremor_tau/(1+(error/scale)**2))
                        if tremor_tau > 0 else 0.)
        tau = max(fixed_tau, adaptive_tau)
        return -np.expm1(-dt/tau) if tau > 0 else 1.

    def update(self, hand, state, dt):
        width = (1 - hand["trigger"]) * self.cfg["gripper_max_m"]
        if not hand["grip"]:
            if self.anchor is not None or self.target is None:
                self.release(self.target if self.target is not None else state)
            self.target[7] = width
            self.requested_target = list(self.target)
            return list(self.target)
        if self.anchor is None:
            self.calibrate(hand, state)
            self.target[7] = width
            return list(self.target)  # Clutch press itself never moves the robot.
        origin_p, origin_r, origin_tcp = self.anchor
        position = np.array(origin_tcp[:3]) + self.cfg["position_scale"] * self.basis @ (
            np.array(hand["position"]) - origin_p)
        requested_position = position.copy()
        position = np.clip(position, self.cfg["workspace_min"], self.cfg["workspace_max"])
        delta = position - self.target[:3]
        # Filter throughout the clutch, not only before the first deliberate motion.
        distance = np.linalg.norm(delta)
        deadband = self.cfg.get("position_deadband_m", .001)
        alpha = self._smoothing_alpha(distance, max(3*deadband, .003), dt)
        delta *= alpha * max(0., 1-deadband/max(distance, 1e-12))
        limit = self.cfg["max_speed_m_s"] * dt
        self.rate_limited = np.linalg.norm(delta) > limit + 1e-9
        position = np.array(self.target[:3]) + delta * min(1., limit / max(np.linalg.norm(delta), 1e-9))
        basis_r = Rotation.from_matrix(self.basis)
        desired_r = (basis_r*Rotation.from_quat(hand["quaternion"])*basis_r.inv()
                     * self.orientation_offset)
        self.requested_target = [*requested_position, *desired_r.as_quat(), width]
        current_r = Rotation.from_quat(self.target[3:7])
        rotvec = (desired_r * current_r.inv()).as_rotvec()
        angle = np.linalg.norm(rotvec)
        deadband = self.cfg.get("rotation_deadband_rad", np.deg2rad(.5))
        alpha = self._smoothing_alpha(angle, max(2*deadband, np.deg2rad(1)), dt)
        rotvec *= alpha * max(0., 1-deadband/max(angle, 1e-12))
        self.rate_limited |= np.linalg.norm(rotvec) > self.cfg["max_rotation_rad_s"] * dt + 1e-9
        rotvec *= min(1., self.cfg["max_rotation_rad_s"] * dt / max(np.linalg.norm(rotvec), 1e-9))
        quaternion = (Rotation.from_rotvec(rotvec) * current_r).as_quat()
        # Keep quaternion sign continuous within the episode.
        if np.dot(quaternion, self.target[3:7]) < 0:
            quaternion = -quaternion
        self.target = [*position, *quaternion, width]
        return list(self.target)


class Synchronizer:
    def __init__(self, cameras, states, actions, cfg, period=1/30):
        self.cameras, self.states, self.actions, self.cfg = cameras, states, actions, cfg
        self.period = period
        self.last_frames = {}
        self.rejection = None

    def _reject(self, reason):
        self.rejection = reason
        return None

    def sample(self, t):
        cfg = self.cfg
        self.rejection = None
        self.waiting_for_camera = False
        tolerance = min(self.period, cfg["camera_tolerance_ms"] / 1000)
        candidates = {}
        for name, hist in self.cameras.items():
            history = hist.snapshot()
            near = [x for x in history if abs(x.t-t) <= tolerance + 1e-9
                    and x.value.get("sequence", x.value["frame_number"]) > self.last_frames.get(name, -1)]
            if cfg.get("require_sdk_timestamps", True):
                if near and any(x.value.get("timestamp_basis") == "host_receive" for x in near):
                    near = [x for x in near if x.value.get("timestamp_basis") != "host_receive"]
                    if not near:
                        return self._reject(f"camera_clock_not_synchronized:{name}")
            if not near:
                self.waiting_for_camera = not history or history[-1].t < t + tolerance
                return self._reject(f"camera_missing_or_reused:{name}")
            candidates[name] = near
        actions = {name: hist.select(t, min(self.period, cfg["action_max_age_ms"] / 1000), causal=True)
                   for name, hist in self.actions.items()}
        if not all(actions.values()):
            return self._reject("action_missing_or_stale")
        state_tolerance = min(self.period, cfg["state_tolerance_ms"] / 1000)
        state_candidates = {name: [x for x in hist.snapshot() if abs(x.t-t) <= state_tolerance
            and x.value["source_timestamps"] and all(abs(stamp-t) <= state_tolerance
            for stamp in x.value["source_timestamps"].values())] for name, hist in self.states.items()}
        if not all(state_candidates.values()):
            return self._reject("state_missing_or_stale")
        # Prefer the next unused frames over skipping ahead to improve an already valid span.
        # This preserves 30 real frames/s for asynchronous cameras instead of greedily reusing one.
        def score(group):
            stamps = [x.t for x in group]
            return ((sum(stamps) if self.last_frames else sum(abs(stamp-t) for stamp in stamps)),
                    max(stamps)-min(stamps))
        frames, states = None, None
        for group in sorted(product(*(candidates[n] for n in CAMERAS)), key=score):
            camera_stamps = [x.t for x in group]
            if max(camera_stamps)-min(camera_stamps) > min(self.period, cfg["camera_span_ms"]/1000) + 1e-9:
                continue
            stamps = camera_stamps + [x.t for x in actions.values()]
            low, high = max(stamps)-self.period, min(stamps)+self.period
            matched = {n: min((x for x in items if all(low-1e-9 <= stamp <= high+1e-9
                for stamp in x.value["source_timestamps"].values())), key=lambda x: abs(x.t-t), default=None)
                for n, items in state_candidates.items()}
            if not all(matched.values()):
                continue
            all_stamps = stamps + [stamp for x in matched.values() for stamp in x.value["source_timestamps"].values()]
            if max(all_stamps)-min(all_stamps) > self.period + 1e-9:
                continue
            frames, states = dict(zip(CAMERAS, group)), matched
            break
        if frames is None:
            return self._reject("timestamp_span_exceeds_one_frame")
        ids = {name: x.value.get("sequence", x.value["frame_number"]) for name, x in frames.items()}
        self.last_frames = ids
        return {
            "timestamp_monotonic_s": t,
            "synchronization_span_s": max(all_stamps)-min(all_stamps),
            "action": [v for side in ARMS for v in actions[side].value],
            "observation.state": [v for side in ARMS for v in states[side].value["vector"]],
            "joints": {side: states[side].value["joints"] for side in ARMS},
            "source_timestamps": {
                "cameras": {n: x.t for n, x in frames.items()},
                "states": {n: x.value["source_timestamps"] for n, x in states.items()},
                "actions": {n: x.t for n, x in actions.items()},
            },
            "camera_metadata": {n: {k: v for k, v in x.value.items() if k != "bgr"}
                                for n, x in frames.items()},
            "images": {n: x.value["bgr"] for n, x in frames.items()},
        }

