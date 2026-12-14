"""Apply Piper X replay limits after the standard HumanLabel base-frame export."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from humanlabel.export import HEADER

from .piperx_action_limits import limit_actions
from .piperx_motion_constraints import SIDES

TRACE = "action_joint_constraints.npz"
CONSTRAINT_VERSION = "humanlabel-action-piperx-v3"


def project_rows(rows, timestamp_file, soma, transforms):
    with timestamp_file.open(newline="", encoding="utf-8-sig") as stream:
        frames = list(csv.DictReader(stream))
    stamps = [r["timestamp_unix_s"] for r in frames]
    if [r[0] for r in rows] != stamps or any(int(r["frame_index"]) != i for i, r in enumerate(frames)):
        raise ValueError("Original actions and video timeline disagree")
    with np.load(soma) as source:
        if not np.array_equal(source["grid_index"], [int(r["grid_index"]) for r in frames]):
            raise ValueError("SOMA grid differs from the video timeline")
        order = [source["sides"].tolist().index(s) for s in SIDES]
        observed = source["model_valid"][order].astype(bool)
        # Capture fingertip distances before the HumanLabel export clips at 70 mm.
        joints = source["native_joints25_camera_m"][order]
        pinch = np.linalg.norm(joints[:, :, 4] - joints[:, :, 9], axis=-1)
    observed &= np.array([r.get("sample_valid", "true").lower() not in ("false", "0") for r in frames])
    values = np.array([[float(x) if x != "" else np.nan for x in row[1:]] for row in rows])
    if values.shape != (len(stamps), 16):
        raise ValueError("Original HumanLabel actions must have 16 channels")
    observed &= np.isfinite(values.reshape(-1, 2, 8)).all(2).T
    observed &= np.linalg.norm(values.reshape(-1, 2, 8)[:, :, 3:7], axis=2).T > 1e-8
    observed &= np.isfinite(pinch)
    manifest = json.loads((timestamp_file.parent / "manifest.json").read_text())
    diagnostics = {}
    actions, q, widths, report, replay, report_2x = limit_actions(
        transforms,
        stamps,
        values,
        observed,
        task=manifest.get("task", ""),
        diagnostics=diagnostics,
        pinch=pinch,
    )
    report["robot_targets"] = dict(
        task=manifest.get("task", ""),
        wrist_swapped=diagnostics["wrist_swapped"].tolist(),
        wide_grasp_frames=diagnostics["wide_grasp"].sum(axis=1).tolist(),
        standby_frames=(diagnostics["standby"] > 0.95).sum(axis=1).tolist(),
    )
    trace = dict(
        **diagnostics,
        pinch_m=pinch,
        version=CONSTRAINT_VERSION,
        timestamps=stamps,
        sides=SIDES,
        joints=q,
        gripper_m=widths,
        observed=observed,
        original_action=values,
        action=actions,
        replay_2x=replay,
        checks=json.dumps({"video": report, "double_rate": report_2x}),
    )
    return [[stamp, *action] for stamp, action in zip(stamps, actions, strict=True)], trace


class ConstrainedRetargeter:
    def __init__(self, original):
        self.original = original
        self.transforms = original.transforms

    def actions(self, folder, timestamp_file):
        self.original.transforms = self.transforms
        original_rows = self.original.actions(folder, timestamp_file)
        rows, trace = project_rows(original_rows, timestamp_file, folder / "soma.npz", self.transforms)
        episode = timestamp_file.parent
        pending = episode / "action_joint_constraints.tmp"
        with pending.open("wb") as stream:
            np.savez_compressed(stream, **trace)
        pending.replace(episode / TRACE)
        return rows


def validate_constraint_trace(episode, filename="action.csv"):
    with (episode / filename).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError("Unexpected Piper X action columns")
        rows = list(reader)
    with np.load(episode / TRACE) as trace:
        if trace["version"].item() != CONSTRAINT_VERSION:
            raise ValueError("Missing the current dual-arm constraint validation")
        if not np.array_equal(trace["timestamps"], [row[0] for row in rows]):
            raise ValueError("Constrained joint trace timestamps disagree with the action CSV")
        if not np.array_equal(trace["action"], np.array([row[1:] for row in rows], dtype=float)):
            raise ValueError("Action CSV does not match the collision-checked joint trace")


def main(argv=None):
    """Local single-clip export. The original action file is never replaced."""
    import argparse
    from decimal import Decimal

    from humanlabel.export import write_csv
    from humanlabel.workflows.piperx_retarget import load_base_transforms

    from .piperx_action_limits import TELEOP, check_ticks

    sys.path.insert(0, str(TELEOP))
    from piperx_teleop.replay import ReplayTrajectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "episode", type=Path, help="Prepared episode with timestamps.csv and extrinsics.yaml"
    )
    parser.add_argument("--original", required=True, type=Path, help="HumanLabel label-parallel flange CSV")
    parser.add_argument("--soma", required=True, type=Path, help="Matching HumanLabel soma.npz")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    dest = args.output
    config = json.loads((TELEOP / "config.json").read_text())
    if any(np.any(config["arms"][s]["tcp_offset"]) for s in SIDES):
        raise ValueError("Teleop must use a zero TCP offset with the HumanLabel flange convention")
    fps = float(json.loads((args.episode / "manifest.json").read_text())["fps"])
    if not np.isclose(fps * 2, config["control_hz"]):
        raise ValueError("This local dual-rate export expects two control ticks per video frame")
    label = dest / "action_correct.csv"
    replay = dest / f"replay_{config['control_hz']}hz.csv"
    if args.original.resolve() in (label.resolve(), replay.resolve()):
        raise ValueError("Use an output folder separate from the original actions")
    with args.original.open(encoding="utf-8-sig", newline="") as stream:
        source = csv.reader(stream)
        if next(source, None) != HEADER:
            raise ValueError("Expected a HumanLabel base-frame action CSV")
        rows = list(source)
    transforms = load_base_transforms(args.episode / "extrinsics.yaml")
    limited, trace = project_rows(rows, args.episode / "timestamps.csv", args.soma, transforms)
    stamps = trace["timestamps"]
    timeline = []
    for a, b in zip(stamps, stamps[1:]):
        timeline.extend((a, str((Decimal(a) + Decimal(b)) / 2)))
    timeline.append(stamps[-1])
    dest.mkdir(exist_ok=True, parents=True)
    commands = [[s, *v] for s, v in zip(timeline, trace["replay_2x"], strict=True)]
    report = json.loads(trace["checks"])
    for path, data in ((label, limited), (replay, commands)):
        staged = path.with_suffix(".pending")
        write_csv(staged, HEADER, data)
        trajectory = ReplayTrajectory.load(str(staged), config)
        trajectory.check_speed(config, 1.0)
        if path == replay:
            report["teleop_tick_peaks_speed_acceleration_jerk"] = check_ticks(trajectory, config)
    for path in (label, replay):
        path.with_suffix(".pending").replace(path)
    np.savez_compressed(dest / TRACE, **trace)
    observed = trace["observed"]
    write_csv(
        dest / "frame_sources.csv",
        ["frame_index", "timestamp_unix_s", "left_observed", "right_observed"],
        ([i, s, *observed[:, i].astype(int)] for i, s in enumerate(stamps)),
    )
    report.update(
        frames=len(stamps),
        replay_samples=len(commands),
        video_fps=fps,
        both_observed=int(observed.all(0).sum()),
        teleop_speed_factor=1.0,
        assumed_plane="z=0 in each arm base",
        hardware_run=False,
    )
    (dest / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Checked {len(stamps)} labels and {len(commands)} Teleop commands")


if __name__ == "__main__":
    main()
