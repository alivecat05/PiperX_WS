"""Level a tabletop video using a reference image and Brown-Conrady intrinsics.

Usage: python rectify_head_video.py reference.jpg head.mp4 intrinsics.json
Requires av (PyAV), numpy, opencv-python, and FFmpeg/ffprobe on PATH. Outputs
head_correct.mp4 next to the input unless --output is given. The reference
provides table framing and may come from a different camera. Use an image
with a bright tabletop and visible far and side edges against a darker scene.
"""

import argparse
from collections import deque
import json
import math
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np


def probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, check=True,
    )
    data = json.loads(result.stdout)
    video = next((stream for stream in data["streams"] if stream["codec_type"] == "video"), None)
    if video is None:
        raise ValueError(f"No video stream in {path}")
    audio = [stream["codec_name"] for stream in data["streams"] if stream["codec_type"] == "audio"]
    return video, {**data["format"], "audio_codecs": audio}


def read_intrinsics(path, size):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    data = data.get("head", data)
    if data.get("distortion_model", "brown_conrady").lower() != "brown_conrady":
        raise ValueError("Use Brown-Conrady intrinsics for this video camera")
    if (data.get("width", size[0]), data.get("height", size[1])) != size:
        raise ValueError(f"Intrinsic calibration resolution must match the video {size[0]}x{size[1]}")
    matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(data["dist_coeffs"], dtype=np.float64).reshape(-1)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[2], [0, 0, 1]) or min(matrix[0, 0], matrix[1, 1]) <= 0 or
            distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all()):
        raise ValueError("Invalid camera_matrix or dist_coeffs")
    return matrix, distortion


def table_quad(image):
    """Find far corners and extrapolate the two sides to the bottom image row."""
    height, width = image.shape[:2]
    image = cv2.resize(image, (1280, 800))
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    binary = (gray > 75).astype(np.uint8) * 255
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count < 2 or stats[1:, cv2.CC_STAT_AREA].max() < 100000:
        raise ValueError("No large bright tabletop found")
    region = (labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8) * 255
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(region, contours, -1, 255, cv2.FILLED)
    edges = cv2.Canny(region, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, 25, minLineLength=28, maxLineGap=20)
    if lines is None:
        raise ValueError("No tabletop edges found")
    top, left, right = [], [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = int(x2 - x1), int(y2 - y1)
        length = math.hypot(dx, dy)
        if abs(dx) >= 28 and abs(dy / dx) < 0.22 and 90 < (y1 + y2) / 2 < 390:
            slope = dy / dx
            intercept = y1 - slope * x1
            level = slope * 640 + intercept
            if 130 < level < 380:
                top.append((level, length, slope, intercept))
        if abs(dy) > 150:
            slope = dx / dy
            intercept = x1 - slope * y1
            near = slope * 799 + intercept
            if -0.95 < slope < -0.22 and (x1 + x2) / 2 < 600 and -180 < near < 250:
                left.append((length, slope, intercept))
            if 0.22 < slope < 0.95 and (x1 + x2) / 2 > 700 and 1000 < near < 1500:
                right.append((length, slope, intercept))
    if not (top and left and right):
        raise ValueError("Cannot identify all three tabletop edges")
    _, left_slope, left_offset = max(left)
    _, right_slope, right_offset = max(right)

    def corners(slope, intercept):
        points = []
        for side_slope, side_offset in [(left_slope, left_offset), (right_slope, right_offset)]:
            y = (slope * side_offset + intercept) / (1 - slope * side_slope)
            points.append((side_slope * y + side_offset, y))
        return points

    # Keep the upper boundary candidates, then favor the one with the most
    # supporting pixels. This also works when a prop hides part of the edge.
    minimum_length = min(45, max(line[1] for line in top))
    upper = min(candidate[0] for candidate in top if candidate[1] >= minimum_length)
    fits = []
    for level, length, slope, intercept in top:
        if abs(level - upper) > 30:
            continue
        (lx, ly), (rx, ry) = corners(slope, intercept)
        if not (150 < lx < 600 and 750 < rx < 1150 and 100 < ly < 390 and 100 < ry < 390 and 400 < rx - lx < 850):
            continue
        xs = np.arange(int(lx) + 15, int(rx) - 15)
        ys = np.rint(xs * slope + intercept).astype(int)
        # Reject pixels along holes or objects below the actual tabletop edge.
        samples = region[90:390, xs] > 0
        border = np.argmax(samples, axis=0) + 90
        support = samples.any(axis=0) & (abs(border - ys) <= 7)
        if support.sum() >= 30:
            fits.append((int(support.sum()), length, xs[support], border[support]))
    if not fits:
        raise ValueError("Too little visible far edge to estimate its angle")
    _, _, xs, ys = max(fits, key=lambda fit: fit[:2])
    for _ in range(3):
        slope, intercept = np.polyfit(xs, ys, 1)
        keep = abs(ys - (slope * xs + intercept)) <= 2.5
        if keep.sum() < 30 or np.ptp(xs[keep]) < 29:
            break
        xs, ys = xs[keep], ys[keep]
    far = corners(slope, intercept)
    quad = np.array([*far, (right_slope * 799 + right_offset, 799),
                     (left_slope * 799 + left_offset, 799)], dtype=np.float32)
    return quad * np.array([(width - 1) / 1279, (height - 1) / 799], dtype=np.float32)


def sample_quad(video, stream, duration, matrix, distortion):
    width, height = stream["width"], stream["height"]
    quads = []
    for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-threads", "1", "-ss", f"{duration * fraction:.9f}", "-noautorotate", "-i", str(video),
             "-map", "0:v:0", "-frames:v", "1", "-pix_fmt", "bgr24", "-threads", "1", "-f", "rawvideo", "pipe:1"],
            capture_output=True, check=True,
        )
        if len(result.stdout) != width * height * 3:
            continue
        image = np.frombuffer(result.stdout, np.uint8).reshape(height, width, 3)
        try:
            quads.append(table_quad(cv2.undistort(image, matrix, distortion)))
        except ValueError:
            continue
    if len(quads) < 2:
        raise ValueError("Need at least two sampled frames with visible tabletop edges")
    quads = np.asarray(quads)
    drift = np.linalg.norm(quads[:, None] - quads[None, :], axis=-1).max(axis=-1)
    compatible = drift <= 0.016 * math.hypot(width, height)
    agreement = compatible[compatible.sum(axis=1).argmax()]
    if int(agreement.sum()) <= len(quads) // 2:
        raise ValueError("Table edge estimates disagree. Use a fixed view with clear tabletop edges")
    return np.median(quads[agreement], axis=0)


def sample_maps(matrix, distortion, geometry, output_matrix, size, sample_scale):
    # Keep pixel centers aligned when drawing on a denser output grid.
    center_offset = (sample_scale - 1) / 2
    scale_matrix = np.array([[sample_scale, 0, center_offset], [0, sample_scale, center_offset], [0, 0, 1]])
    scaled_size = tuple(dimension * sample_scale for dimension in size)
    return cv2.initUndistortRectifyMap(matrix, distortion, geometry, scale_matrix @ output_matrix,
                                      scaled_size, cv2.CV_32FC1)


def map_for(source, reference, matrix, distortion, size, *, sample_scale=1):
    width, height = size
    far_width = reference[1, 0] - reference[0, 0]
    far_y = float(np.mean(reference[:2, 1]))
    near_width = reference[2, 0] - reference[3, 0]
    center = (width - 1) / 2
    lower_start = int(height * 0.65)
    lower_matrix = matrix.copy()
    lower_matrix[1, 2] -= lower_start
    matrix_inverse = np.linalg.inv(matrix)
    for offset in range(4, 71, 2):
        near_y = height - 1 - offset * height / 800
        points = source.copy()
        for far, near in [(0, 3), (1, 2)]:
            along = (near_y - source[far, 1]) / (source[near, 1] - source[far, 1])
            points[near] = source[far] + along * (source[near] - source[far])
        for step in range(28):
            bottom_width = near_width + step * width / 128
            target = np.float32([(center - far_width / 2, far_y), (center + far_width / 2, far_y),
                                 (center + bottom_width / 2, height - 1), (center - bottom_width / 2, height - 1)])
            homography = cv2.getPerspectiveTransform(points, target)
            geometry = matrix_inverse @ homography @ matrix
            x, y = cv2.initUndistortRectifyMap(matrix, distortion, geometry, lower_matrix,
                                                (width, height - lower_start), cv2.CV_32FC1)
            if ((x >= 2) & (x <= width - 3) & (y >= 2) & (y <= height - 3)).all():
                x, y = sample_maps(matrix, distortion, geometry, matrix, size, sample_scale)
                # Check the outer samples of each output pixel as well. The
                # cubic interpolation kernel needs neighboring source pixels.
                lower_x, lower_y = x[lower_start * sample_scale:], y[lower_start * sample_scale:]
                if ((lower_x >= 1) & (lower_x < width - 2) &
                        (lower_y >= 1) & (lower_y < height - 2)).all():
                    return x, y
    raise ValueError("Cannot match the reference framing while keeping the lower image in bounds")


def encode_rectified(video, output, maps, size):
    """Sample at 2x resolution, then average 2x2 samples for each output pixel."""
    map1, map2 = cv2.convertMaps(*maps, cv2.CV_16SC2)
    with av.open(str(video)) as source, av.open(str(output), mode="w") as target:
        source_stream = source.streams.video[0]
        rate, time_base = source_stream.average_rate, source_stream.time_base
        if not rate or not time_base:
            raise ValueError("Video frame rate or time base is unavailable")
        stream = target.add_stream("libx264", rate=Fraction(rate), options={"preset": "fast", "crf": "16", "bf": "0"})
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = time_base
        pending = deque()

        def mux(packets):
            for packet in packets:
                pts, duration = pending.popleft()
                if packet.pts != pts:
                    raise ValueError("Unexpected frame reordering during encoding")
                if duration:
                    packet.duration = duration
                target.mux(packet)

        for frame in source.decode(source_stream):
            if frame.pts is None or frame.time_base != time_base:
                raise ValueError("Cannot preserve the source frame timestamp")
            warped = cv2.remap(frame.to_ndarray(format="bgr24"), map1, map2, cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT)
            downsampled = cv2.resize(warped, size, interpolation=cv2.INTER_AREA)
            encoded_frame = av.VideoFrame.from_ndarray(downsampled, format="bgr24").reformat(format="yuv420p")
            encoded_frame.pts = frame.pts
            encoded_frame.time_base = time_base
            pending.append((frame.pts, frame.duration))
            mux(stream.encode(encoded_frame))
        mux(stream.encode())
        if pending:
            raise ValueError("Encoder did not return all source frames")


def rectify(reference_path, video, intrinsics, output):
    stream, container = probe(video)
    size = (stream["width"], stream["height"])
    if any(d % 2 or d * 2 >= 32767 for d in size):
        raise ValueError("Video dimensions must be even and below 16384 pixels")
    duration = float(stream.get("duration", container.get("duration", 0)))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Video duration is unavailable")
    matrix, distortion = read_intrinsics(intrinsics, size)
    image = cv2.imdecode(np.fromfile(reference_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read reference image: {reference_path}")
    height, width = image.shape[:2]
    reference = table_quad(image) * np.float32([(size[0] - 1) / (width - 1), (size[1] - 1) / (height - 1)])
    source = sample_quad(video, stream, duration, matrix, distortion)
    maps = map_for(source, reference, matrix, distortion, size, sample_scale=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="rectify-", dir=output.parent) as temp:
        folder = Path(temp)
        corrected_video = folder / "video.mp4"
        encode_rectified(video, corrected_video, maps, size)
        target = folder / "output.mp4"
        audio_options = []
        for index, codec in enumerate(container["audio_codecs"]):
            codec = "copy" if codec in {"aac", "mp3", "alac", "ac3", "eac3"} else "aac"
            audio_options.extend([f"-c:a:{index}", codec])
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror", "-copyts",
             "-i", str(corrected_video), "-i", str(video), "-map", "0:v:0", "-map", "1:a?",
             "-c:v", "copy", *audio_options, "-avoid_negative_ts", "disabled", "-movflags", "+faststart", str(target)], check=True,
        )
        actual, _ = probe(target)
        if (actual["width"], actual["height"]) != size:
            raise ValueError("Output resolution differs from input")
        if stream.get("nb_frames", "N/A") != "N/A" and actual.get("nb_frames") != stream["nb_frames"]:
            raise ValueError("Output frame count differs from input")
        tolerance = max(float(Fraction(stream["time_base"])), float(Fraction(actual["time_base"])))
        if "duration" in stream and abs(float(actual["duration"]) - duration) > tolerance + 1e-6:
            raise ValueError(f"Output video duration {actual['duration']} s differs from input {duration} s")
        if output.exists():
            raise FileExistsError(output)
        target.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path, help="Reference image with visible tabletop edges")
    parser.add_argument("video", type=Path, help="Input video")
    parser.add_argument("intrinsics", type=Path, help="Camera calibration JSON, either the head object or a JSON with a head field")
    parser.add_argument("--output", type=Path, help="Output MP4 (default: <video stem>_correct.mp4)")
    args = parser.parse_args()
    output = args.output or args.video.with_name(args.video.stem + "_correct.mp4")
    if output.exists() or output.suffix.lower() != ".mp4":
        parser.exit(1, f"Error: output must be a new .mp4 file: {output}\n")
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        parser.exit(1, "Error: install FFmpeg and add ffmpeg and ffprobe to PATH\n")
    cv2.setNumThreads(min(4, os.cpu_count() or 1))
    try:
        print(rectify(args.reference, args.video, args.intrinsics, output))
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode("utf-8", errors="replace").strip() if error.stderr else str(error)
        parser.exit(1, f"Error: {detail}\n")
    except (OSError, KeyError, ValueError, ZeroDivisionError, av.error.FFmpegError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
