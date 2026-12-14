"""Selected files and frame checks shared by bucket labeling."""

import csv
import json
import math
import os
import subprocess

from humanlabel.export import HEADER


def rclone(*args, capture_output=False):
    env = {
        name: value
        for name, value in os.environ.items()
        if name.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
    }
    return subprocess.run(
        ("rclone", *args),
        check=True,
        env=env,
        capture_output=capture_output,
        text=True,
        encoding="utf-8",
    ).stdout


def file_selection(path, entries):
    path.write_text("".join(f"{entry}\n" for entry in entries), encoding="utf-8")
    return ("--files-from-raw", str(path))


def validate_action(episode, *, max_openings=(0.07, 0.07)):
    manifest = json.loads((episode / "manifest.json").read_text(encoding="utf-8-sig"))
    with (
        (episode / "timestamps.csv").open(newline="", encoding="utf-8-sig") as stamps,
        (episode / "action.csv").open(newline="", encoding="utf-8-sig") as actions,
    ):
        source = list(csv.DictReader(stamps))
        rows = csv.reader(actions)
        if next(rows, None) != HEADER:
            raise ValueError(f"{episode}: unexpected action.csv header")
        if not source or len(source) != manifest["frames"]:
            raise ValueError(f"{episode}: source frame count disagrees with manifest")
        for index, frame in enumerate(source):
            row = next(rows, [])
            if len(row) != len(HEADER) or row[0] != frame["timestamp_unix_s"]:
                raise ValueError(f"{episode}: invalid action or timestamp at frame {index}")
            values = list(map(float, row))
            if not all(map(math.isfinite, values)):
                raise ValueError(f"{episode}: non-finite action at frame {index}")
            for start, maximum in zip((4, 12), max_openings, strict=True):
                if abs(math.hypot(*values[start : start + 4]) - 1) > 1e-5:
                    raise ValueError(f"{episode}: invalid quaternion at frame {index}")
                if not 0 <= values[start + 4] <= maximum + 1e-7:
                    raise ValueError(f"{episode}: invalid gripper opening at frame {index}")
        if next(rows, None) is not None:
            raise ValueError(f"{episode}: action.csv has extra frames")
