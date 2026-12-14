"""Export synchronized human and PiPER X command panels as a 30 fps MP4."""

import ctypes as ct
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .piperx_motion_constraints import MESHES

W, H = 720, 450
BAND = 54
mat = MESHES / "materials"


@lru_cache(None)
def rasterizer():
    if not (mat / "surface.so").exists():
        raise FileNotFoundError("Run python -m humanlabel.piperx.assets --visual first")
    lib = ct.CDLL(str(mat / "surface.so"))
    lib.draw.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int] + [ct.c_void_p] * 3
    lib.draw.restype = None
    return lib.draw


def arr(a, dtype=np.float32):
    return np.ascontiguousarray(a, dtype)


def view_axes(world, yaw, elev):
    lateral = world[1, :3, 3] - world[0, :3, 3]
    lateral = lateral / np.linalg.norm(lateral)
    forward = np.array([1.0, 0, 0])
    forward -= lateral * (lateral @ forward)
    forward /= np.linalg.norm(forward)
    up = np.cross(lateral, forward)
    a, b = np.deg2rad([yaw, elev])
    right = np.cos(a) * lateral + np.sin(a) * forward
    depth = np.cos(a) * forward - np.sin(a) * lateral
    return np.array([right, -np.sin(b) * depth - np.cos(b) * up, np.cos(b) * depth - np.sin(b) * up])


@lru_cache(None)
def geometry():
    chunks = []
    spans = {}
    offset = 0
    with np.load(mat / "visual.npz") as shapes:
        for key in shapes.files:
            data = shapes[key]
            if (
                data.ndim != 2
                or data.shape[1] != 9
                or data.dtype != np.float32
                or not np.isfinite(data).all()
                or len(data) % 3
            ):
                raise ValueError(f"Bad surface {key}")
            spans["flange_link" if key == "flange" else key] = (offset, len(data))
            chunks.append(data)
            offset += len(data)
    return arr(np.vstack(chunks)), spans


def neutral(w, h):
    y, x = np.mgrid[0:h, 0:w]
    L = 205.0 + 13.0 * (y / h) - 16.0 * ((x / w - 0.5) ** 2 + (y / h - 0.5) ** 2)
    return arr(L[..., None] + np.array([-5.0, 0.0, 4.0]), np.uint8)


class Display:
    def __init__(self, src):
        self.draw = rasterizer()
        self.src = src
        self.world = src.guard.base_transform
        self.g = src.guard
        self.m = self.g.model
        self.d = self.g.data
        self.front = self.camera(0, 27)
        self.geometry, spans = geometry()
        self.spans = arr([spans[n.split("_", 1)[1]] for n in self.g.identifiers], np.int32)
        self.bodies = self.m.geom_bodyid
        self.whole = np.arange(len(self.bodies))

    def camera(self, az, el):
        basis = view_axes(self.world, az, el)
        spans = []
        for i in range(self.src.n):
            self.src.pose(i)
            r = self.d.geom_xmat.reshape(-1, 3, 3)
            ext = np.abs(basis @ r) @ self.m.geom_aabb[:, 3:, None]
            center = (self.d.geom_xpos + (r @ self.m.geom_aabb[:, :3, None])[..., 0]) @ basis.T
            spans.extend([center - ext[..., 0], center + ext[..., 0]])
        box = np.vstack(spans)
        lo, hi = box.min(axis=0), box.max(axis=0)
        scale = min((W - 32) / (hi[0] - lo[0]), (H - 30) / (hi[1] - lo[1]))
        shift = np.array([W / 2, H / 2, 0]) - scale * (lo + hi) / 2
        ortho = basis * scale
        y, x = np.mgrid[:H, :W]
        base = neutral(W, H).astype(float)
        im = Image.fromarray(base.astype("u1"))
        d = ImageDraw.Draw(im)

        def proj(u, v):
            return tuple((ortho @ np.array([u, v, 0.0]) + shift)[:2])

        for u in np.arange(-1.50, 1.51, 0.1):
            d.line([proj(-1.5, u), proj(1.5, u)], fill=(194, 200, 205))
            d.line([proj(u, -1.5), proj(u, 1.5)], fill=(194, 200, 205))
        base = np.array(im).astype(float) * 0.50 + base * 0.50
        for t in self.world:
            bx, by, _ = ortho @ t[:3, 3] + shift
            d2 = ((x - bx) / 36) ** 2 + ((y - by) / 17) ** 2
            base -= np.expand_dims(65.0 * np.exp(-0.6 * d2) + 18.0 * np.exp(-0.095 * d2), -1)
        return ortho, shift, arr(base, np.uint8)

    def draw_parts(self, indices, ortho, shift, bg):
        ids = self.bodies[indices]
        spans = np.ascontiguousarray(self.spans[indices])
        T = np.empty((len(ids), 3, 4), np.float32)
        T[:, :, :3] = 2 * ortho @ self.d.xmat[ids].reshape(-1, 3, 3)
        T[:, :, 3] = 2 * (self.d.xpos[ids] @ ortho.T + shift) - 0.5
        buf = np.empty_like(bg)
        self.draw(
            bg.shape[1],
            bg.shape[0],
            bg.ctypes.data,
            buf.ctypes.data,
            len(indices),
            spans.ctypes.data,
            self.geometry.ctypes.data,
            T.ctypes.data,
        )
        return Image.fromarray(buf)

    def mesh(self, cam):
        return self.draw_parts(self.whole, *cam)


def text(page, x, y, caption, color=(237, 243, 248), scale=0.63):
    cv2.putText(page, caption, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, 1, cv2.LINE_AA)


def render(src, out, max_frames):
    cv2.setNumThreads(1)
    video = src.ep / "head.mp4"
    if out.resolve() == video.resolve() or out.suffix.lower() != ".mp4":
        raise ValueError("Choose a separate .mp4 output")
    command = Display(src)
    count = src.n if max_frames is None else min(src.n, max_frames)
    if count < 1:
        raise ValueError("No frames requested")
    out.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=out.parent, suffix=".mp4", delete=False) as partial:
        temp = Path(partial.name)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W * 2}x{H + BAND}",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "4",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    cap = cv2.VideoCapture(str(video))
    try:
        if (
            not cap.isOpened()
            or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != src.n
            or abs(cap.get(cv2.CAP_PROP_FPS) - 30) > 0.01
        ):
            raise ValueError("Video length or fps does not match labels")
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            with proc.stdin:
                for i in range(count):
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Video ended at frame {i}")
                    page = np.full((H + BAND, W * 2, 3), (18, 30, 42), "u1")
                    page[BAND:, :W] = cv2.cvtColor(
                        cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
                    )
                    src.pose(i)
                    page[BAND:, W:] = command.mesh(command.front)
                    if not src.observed[:, i].all():
                        cv2.rectangle(page, (15, 70), (193, 105), (18, 30, 42), -1)
                        text(page, 27, 94, "Interpolated", (255, 183, 118))
                    text(page, 20, 33, "Human")
                    text(
                        page,
                        335,
                        33,
                        f"{i + 1:04d} / {src.n:04d}      {i / 30:.2f} s      30 fps",
                        (174, 193, 208),
                        0.57,
                    )
                    text(page, W + 20, 33, "PiPER X    /    Command")
                    text(
                        page,
                        W + 405,
                        33,
                        f"L {src.w[0, i] * 1000:5.1f}    R {src.w[1, i] * 1000:5.1f} mm",
                        (125, 217, 246),
                    )
                    page[BAND - 3 : BAND, : round(W * 2 * (i + 1) / src.n)] = (94, 210, 190)
                    proc.stdin.write(page.tobytes())
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        temp.replace(out)
    finally:
        cap.release()
        temp.unlink(missing_ok=True)
    print(f"Wrote {count} frames to {out}")
