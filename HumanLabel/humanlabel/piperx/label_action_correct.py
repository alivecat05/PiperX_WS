"""Screen and label the selected Human bucket task types with matched calibration."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

from .bucket_io import file_selection, rclone, validate_action
from .piperx_motion_constraints import DEPLOYMENT, HUMANLABEL

WORK = HUMANLABEL / "result/action_correct_bulk"
CATEGORIES = ("收好餐具", "整理玩具", "整理牙具", "补充台面纸巾", "拿下指定商品")
DESTINATION = "action_correct.csv"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_robot_action(episode):
    arms = read_json(DEPLOYMENT)["arms"]
    validate_action(episode, max_openings=tuple(arms[s]["gripper_max_m"] for s in ("left", "right")))


def save_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def inventory(work, source, tasks, transfers):
    """Snapshot only selected metadata, leaving all videos for their batches."""
    names = ("manifest.json", "metadata.json", "head_rectification.json")
    selected = []
    rows = []
    listing = rclone(
        "lsf", source, "-R", "--files-only", "--format", "ps", "--separator", "\t", capture_output=True
    )
    for row in listing.splitlines():
        path, size = row.rsplit("\t", 1)
        if "/" not in path:
            continue
        task = path.split("/")[0]
        if tasks and task not in tasks:
            continue
        if not any(category in task for category in CATEGORIES):
            continue
        if ".." in Path(path).parts or Path(path).is_absolute():
            raise ValueError(f"Invalid remote path {path!r}")
        if path.rsplit("/", 1)[-1] in names:
            selected.append(path)
        rows.append(row)
    if selected:
        selection = file_selection(work / "sidecars.txt", selected)
        rclone(
            "copy",
            source,
            str(work / "metadata"),
            *selection,
            "--no-traverse",
            "--transfers",
            str(transfers),
            "--checksum",
        )
    (work / "inventory.tsv").write_text("".join(row + "\n" for row in rows), encoding="utf-8")


def plans(work, calibration_dir, overwrite=False):
    exclude_file = work / "excluded_black.json"
    excluded = set(read_json(exclude_file)) if exclude_file.exists() else set()
    files = defaultdict(dict)
    for line in (work / "inventory.tsv").read_text(encoding="utf-8").splitlines():
        path, size = line.rsplit("\t", 1)
        folder, name = path.rsplit("/", 1)
        if any(category in folder.split("/", 1)[0] for category in CATEGORIES):
            files[folder][name] = int(size)
    calibration = {}
    for path in calibration_dir.glob("intrinsics*.json"):
        data = read_json(path)
        head = data.get("head", data)
        serial = str(head["serial"])
        if serial in calibration:
            raise ValueError(f"Multiple intrinsics files for camera {serial}")
        calibration[serial] = path
    for folder, objects in sorted(files.items()):
        if folder in excluded:
            continue
        video = "head_correct.mp4" if objects.get("head_correct.mp4", 0) else "head.mp4"
        if not objects.get(video, 0) or (not overwrite and objects.get(DESTINATION, 0)):
            continue
        is_clip = "/clips/" in folder
        manifest = "metadata.json" if is_clip else "manifest.json"
        timing = "source_timestamps.csv" if is_clip else "timestamps.csv"
        metadata = read_json(work / "metadata" / folder / manifest)
        record = metadata.get("source_recording_metadata", metadata)
        camera = record["config"]["cameras"]["head"]
        serial = str(camera["serial"])
        if serial not in calibration:
            raise ValueError(f"{folder}: missing intrinsics for camera {serial}")
        intrinsics = calibration[serial]
        rectification = work / "metadata" / folder / "head_rectification.json"
        if video == "head_correct.mp4":
            rect = read_json(rectification)
            digest = hashlib.sha256(intrinsics.read_bytes()).hexdigest()
            if str(rect["head_serial"]) != serial or rect["intrinsics_sha256"] != digest:
                raise ValueError(
                    f"{folder}: corrected video calibration disagrees with capture camera {serial}"
                )
        if not objects.get(timing, 0):
            raise ValueError(f"{folder}: missing {timing}")
        yield {
            "folder": folder,
            "video": video,
            "timing": timing,
            "manifest": manifest,
            "serial": serial,
            "intrinsics": str(intrinsics),
            "clip": is_clip,
        }


def prepare_calibration(entry, sidecars, episode):
    import numpy as np
    import yaml
    from scipy.linalg import rq

    intrinsics = Path(entry["intrinsics"])
    extrinsics = intrinsics.parent / "extrinsics.yaml"
    if entry["video"] == "head.mp4":
        return intrinsics, extrinsics, None

    rect = read_json(sidecars / "head_rectification.json")
    camera_original = np.asarray(rect["output_camera_matrix"])
    projection = np.asarray(rect["pixel_homography"]) @ camera_original
    camera, rotation = rq(projection)
    signs = np.diag(np.where(np.diag(camera) >= 0, 1, -1))
    camera, rotation = camera @ signs, signs @ rotation
    camera /= camera[2, 2]
    if not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError("Invalid rectified camera rotation")
    pinhole = camera.copy()
    pinhole[0, 1] = 0
    deskew = (pinhole @ np.linalg.inv(camera))[:2]
    width, height = rect["resolution"]
    camera_file = episode / "intrinsics.json"
    save_json(
        camera_file,
        {
            "width": width,
            "height": height,
            "serial": entry["serial"],
            "distortion_model": "none",
            "dist_coeffs": [0] * 5,
            "camera_matrix": pinhole.tolist(),
        },
    )
    bases = yaml.safe_load(extrinsics.read_text(encoding="utf-8"))
    old_to_new = np.eye(4)
    old_to_new[:3, :3] = rotation
    for key in ("T_Head_LeftBase", "T_Head_RightBase"):
        bases[key] = (old_to_new @ np.asarray(bases[key])).tolist()
    mount_file = episode / "extrinsics.yaml"
    mount_file.write_text(yaml.safe_dump(bases), encoding="utf-8")
    return camera_file, mount_file, deskew


def normalize_timestamps(entry, source, sidecars, episode):
    metadata = read_json(sidecars / entry["manifest"])
    input_file = source / entry["timing"]
    if not entry["clip"]:
        shutil.copyfile(input_file, episode / "timestamps.csv")
        save_json(episode / "manifest.json", metadata)
        return metadata["frames"], metadata["fps"]

    with input_file.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = [name for name in reader.fieldnames if name != "clip_frame"]
        rows = list(reader)
    if len(rows) != metadata["frames"]:
        raise ValueError("Source timing row count does not match clip metadata")
    for index, row in enumerate(rows):
        if int(row.pop("clip_frame")) != index:
            raise ValueError("Clip timing rows are out of order")
        row["frame_index"] = index
    with (episode / "timestamps.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)
    valid = sum(row["sample_valid"].lower() == "true" for row in rows)
    manifest = dict(metadata["source_recording_metadata"])
    manifest.update(
        frames=len(rows),
        fps=metadata["output_fps"],
        valid_frames=valid,
        placeholder_frames=len(rows) - valid,
        video_duration_s=metadata["duration_seconds"],
    )
    save_json(episode / "manifest.json", manifest)
    return manifest["frames"], manifest["fps"]


def normalize_video(video, target, deskew, frames, fps):
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != frames:
            raise ValueError("Video could not be opened or frame count differs from timestamps")
        if abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.01:
            raise ValueError("Video FPS differs from timestamps")
        if deskew is None:
            target.symlink_to(video)
            return
        temporary = target.with_name("staged_head.mp4")
        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            str(temporary),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin:
                for _ in range(frames):
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("Corrected video ended during pinhole conversion")
                    encoder.stdin.write(cv2.warpAffine(frame, deskew, (width, height)).tobytes())
            if encoder.wait():
                raise subprocess.CalledProcessError(encoder.returncode, command)
        temporary.replace(target)
    finally:
        cap.release()


def has_black_frames(video):
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "2",
            "-noautorotate",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-vf",
            "blackdetect=d=0:pic_th=0.995:pix_th=0.02,metadata=print:key=lavfi.black_start:file=-",
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return b"lavfi.black_start=" in result.stdout


def prepare(entry, episode, source, sidecars):
    episode.mkdir(parents=True, exist_ok=True)
    marker = episode / "ready.json"
    if marker.exists():
        data = read_json(marker)
        return tuple(data) if data else None
    video = source / entry["video"]
    if has_black_frames(video):
        save_json(marker, None)
        return None
    frames, fps = normalize_timestamps(entry, source, sidecars, episode)
    camera, mount, deskew = prepare_calibration(entry, sidecars, episode)
    target = episode / "head.mp4"
    target.unlink(missing_ok=True)
    normalize_video(video, target, deskew, frames, fps)
    result = str(episode), str(camera), str(mount)
    save_json(marker, result)
    return result


def label_with_calibration(item):
    from humanlabel.utils.camera import load_head_calibration
    from humanlabel.workflows import parallel_pipeline
    from humanlabel.workflows.piperx_retarget import load_base_transforms

    from .piperx_constrained_retarget import (
        ConstrainedRetargeter,
        validate_constraint_trace,
    )

    episode, camera, mount = map(Path, item)
    worker = parallel_pipeline._worker
    worker.intrinsics = load_head_calibration(camera)
    if not isinstance(worker.retargeter, ConstrainedRetargeter):
        worker.retargeter = ConstrainedRetargeter(worker.retargeter)
    worker.retargeter.transforms = load_base_transforms(mount)
    worker.label(episode)
    validate_constraint_trace(episode)


def annotate(items, workers_per_gpu):
    if not items:
        return {}
    import torch

    from humanlabel.workflows.parallel_pipeline import PIPERX_ASSETS, initialize_worker
    from humanlabel.workflows.piperx_retarget import load_base_transforms

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    count = torch.cuda.device_count()
    if not count:
        raise RuntimeError("No CUDA GPUs available")
    devices = visible.split(",")[:count] if visible is not None else [str(i) for i in range(count)]
    slots = (devices * workers_per_gpu)[: len(items)]
    threads = max(1, min(8, len(os.sched_getaffinity(0)) // len(slots)))
    context = mp.get_context("spawn")
    transforms = load_base_transforms(Path(items[0][2]))
    piperx = (
        transforms,
        PIPERX_ASSETS / "piper_x_description.urdf",
        PIPERX_ASSETS / "piper_x_with_gripper_description.xacro",
    )
    print(f"HumanLabel: {len(items)} videos, {len(set(slots))} GPUs, {len(slots)} workers", flush=True)
    errors = {}
    with TemporaryDirectory(prefix="action-correct-") as folder:
        workspace = Path(folder)
        queue = context.SimpleQueue()
        for device in slots:
            queue.put(device)
        ready = context.Value("i", 0)
        with ProcessPoolExecutor(
            max_workers=len(slots),
            mp_context=context,
            initializer=initialize_worker,
            initargs=(queue, workspace, threads, ready, None, True, piperx, False),
        ) as pool:
            futures = {pool.submit(label_with_calibration, item): item for item in items}
            for index, future in enumerate(as_completed(futures), 1):
                item = futures[future]
                try:
                    future.result()
                    validate_robot_action(Path(item[0]))
                except Exception as exc:
                    errors[item] = f"{type(exc).__name__}: {exc}"
                    print(f"Failed {item[0]}: {errors[item]}", flush=True)
                if index % 8 == 0 or index == len(items):
                    print(f"HumanLabel {index}/{len(items)} finished, {len(errors)} failed", flush=True)
        queue.close()
        if len(errors) == len(items) and list(workspace.glob("startup-*.error")):
            detail = next(workspace.glob("startup-*.error")).read_text(encoding="utf-8")
            raise RuntimeError(detail)
    return errors


def process_batch(remote, work, batch, entries, workers, transfers, overwrite=False, keep_playback=False):
    from .piperx_constrained_retarget import TRACE, validate_constraint_trace

    batch.mkdir(parents=True, exist_ok=True)
    status_file = batch / "results.json"
    existing = read_json(status_file) if status_file.exists() else {}
    done = {
        folder: status for folder, status in existing.items() if status["state"] in ("uploaded", "black")
    }
    pending = [(i, entry) for i, entry in enumerate(entries) if entry["folder"] not in done]
    if not pending:
        return done
    inputs = batch / "input"
    missing = [
        f"{e['folder']}/{name}"
        for _, e in pending
        for name in (e["video"], e["timing"])
        if not (inputs / e["folder"] / name).is_file()
    ]
    if missing:
        selection = file_selection(batch / "download.txt", missing)
        rclone(
            "copy",
            remote,
            str(inputs),
            *selection,
            "--no-traverse",
            "--transfers",
            str(transfers),
            "--stats",
            "30s",
        )
    items = {}
    with ThreadPoolExecutor(max_workers=min(16, len(pending))) as pool:
        futures = {
            pool.submit(
                prepare,
                entry,
                batch / "data" / f"episode_{index:04d}",
                inputs / entry["folder"],
                work / "metadata" / entry["folder"],
            ): entry["folder"]
            for index, entry in pending
        }
        for future in as_completed(futures):
            folder = futures[future]
            try:
                item = future.result()
            except Exception as exc:
                done[folder] = {"state": "failed", "reason": f"{type(exc).__name__}: {exc}"}
                print(f"Preparation failed {folder}: {exc}", flush=True)
                continue
            if item is None:
                done[folder] = {"state": "black"}
            else:
                items[item] = folder
    print(
        f"{batch.name}: {len(items)} labelable, {sum(v['state'] == 'black' for v in done.values())} black",
        flush=True,
    )
    save_json(status_file, done)
    pending_labels = [
        item
        for item in items
        if any(not (Path(item[0]) / name).is_file() for name in ("action.csv", TRACE))
    ]
    errors = annotate(pending_labels, workers)
    retry = [
        item
        for item, error in errors.items()
        if "CUDA kernel build failed" in error or "No usable SOMA" in error
    ]
    if retry and workers > 1:
        errors.update(annotate(retry, 1))
    output = batch / "upload"
    actions = []
    for item, folder in items.items():
        episode = Path(item[0])
        try:
            validate_robot_action(episode)
            validate_constraint_trace(episode)
        except (OSError, ValueError, KeyError) as exc:
            done[folder] = {"state": "failed", "reason": errors.get(item, str(exc))}
            continue
        if keep_playback:
            # Keep a self-contained replay next to the joint trace, including the deskewed video.
            for src, name in (
                (item[1], "intrinsics.json"),
                (item[2], "extrinsics.yaml"),
                (episode / "action.csv", DESTINATION),
            ):
                if Path(src) != episode / name:
                    shutil.copyfile(src, episode / name)
            head = episode / "head.mp4"
            if head.is_symlink():
                staged = episode / "head.staged.mp4"
                shutil.copyfile(head, staged)
                staged.replace(head)
        relative = f"{folder}/{DESTINATION}"
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(episode / "action.csv", target)
        actions.append(relative)
    if actions:
        selection = file_selection(batch / "upload.txt", actions)
        policy = () if overwrite else ("--immutable",)
        rclone(
            "copy",
            str(output),
            remote,
            *selection,
            "--no-traverse",
            "--checksum",
            *policy,
            "--s3-no-check-bucket",
            "--transfers",
            str(transfers),
            "--stats",
            "30s",
        )
        rclone("check", str(output), remote, *selection, "--one-way", "--download")
        for action in actions:
            done[action.rsplit("/", 1)[0]] = {"state": "uploaded"}
    save_json(status_file, done)
    for _, entry in pending:
        if done[entry["folder"]]["state"] in ("black", "uploaded"):
            (inputs / entry["folder"] / entry["video"]).unlink(missing_ok=True)
    for item, folder in items.items():
        if not keep_playback and done[folder]["state"] == "uploaded":
            (Path(item[0]) / "head.mp4").unlink(missing_ok=True)
    print(
        f"{batch.name}: {sum(v['state'] == 'uploaded' for v in done.values())} verified, "
        f"{sum(v['state'] == 'black' for v in done.values())} black, "
        f"{sum(v['state'] == 'failed' for v in done.values())} failed",
        flush=True,
    )
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="rclone root containing task directories")
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        help="Exact top-level folder name, repeatable. Defaults to all five task families.",
    )
    parser.add_argument(
        "--calibration-dir", type=Path, required=True, help="Contains extrinsics.yaml and intrinsics*.json"
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Read metadata and prepare the plan without downloading video or uploading labels",
    )
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument(
        "--keep-playback",
        action="store_true",
        help="Keep prepared video, calibration and matched CSV with the local trace",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--transfers", type=int, default=24)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.workers_per_gpu, args.transfers) <= 0:
        parser.error("batch size, workers and transfers must be positive")
    import cv2

    from .piperx_constrained_retarget import CONSTRAINT_VERSION

    cv2.setNumThreads(1)
    work = args.work_dir.resolve()
    run = work / "run"
    run.mkdir(exist_ok=True, parents=True)
    calibration_dir = args.calibration_dir.resolve()
    calibration_files = [
        calibration_dir / "extrinsics.yaml",
        *sorted(calibration_dir.glob("intrinsics*.json")),
    ]
    scope = dict(
        source=args.source,
        tasks=sorted(set(args.task)),
        keep_playback=args.keep_playback,
        calibration={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in calibration_files},
    )
    plan_file = run / "plan.json"
    if plan_file.exists():
        plan = read_json(plan_file)
        if plan.get("scope") != scope:
            parser.error("source, task or calibrations changed, use a fresh --work-dir")
        if plan["batch_size"] != args.batch_size or plan.get("overwrite", False) != args.overwrite:
            parser.error("batch size or overwrite setting disagrees with the existing run")
        if plan.get("constraint_version") != CONSTRAINT_VERSION:
            parser.error("the existing run uses a different trajectory constraint version")
    else:
        inventory(work, args.source, args.task, args.transfers)
        entries = list(plans(work, calibration_dir, args.overwrite))
        batches = [entries[i : i + args.batch_size] for i in range(0, len(entries), args.batch_size)]
        plan = {
            "scope": scope,
            "batch_size": args.batch_size,
            "overwrite": args.overwrite,
            "constraint_version": CONSTRAINT_VERSION,
            "batches": batches,
        }
        save_json(plan_file, plan)
    print(f"{sum(map(len, plan['batches']))} videos in {len(plan['batches'])} batches", flush=True)
    if args.plan_only:
        return
    totals = defaultdict(int)
    for number, entries in enumerate(plan["batches"], 1):
        statuses = process_batch(
            args.source,
            work,
            run / f"batch-{number:04d}",
            entries,
            args.workers_per_gpu,
            args.transfers,
            args.overwrite,
            args.keep_playback,
        )
        for status in statuses.values():
            totals[status["state"]] += 1
    print(dict(totals), flush=True)
    if totals["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    raise SystemExit(main())
