"""Read face materials and normals from the manufacturer COLLADA files in SI link frames."""

import argparse
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .piperx_motion_constraints import MESHES

HERE = Path(__file__).resolve().parent
P = MESHES / "materials"
URL = "https://raw.githubusercontent.com/agilexrobotics/agx_arm_urdf/680fa925cd00db7e2628563d2edc5540963045de/"


def prepare(visual, source):
    for path, digest in json.loads((HERE / "meshes.json").read_text()).items():
        is_visual = path.endswith(".dae")
        if is_visual and not visual:
            continue
        f = (P if is_visual else MESHES) / Path(path).name
        f.parent.mkdir(exist_ok=True, parents=True)
        if f.exists():
            data = f.read_bytes()
        elif source is not None:
            data = (source / path).read_bytes()
        else:
            with urlopen(URL + path, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected mesh digest for {f}")
        if not f.exists():
            f.write_bytes(data)


def floats(s):
    return np.fromstring(s, dtype=float, sep=" ")


def read(name):
    buf = (P / (name + ".dae")).read_bytes()
    root = ET.fromstring(buf)
    for n in root.iter():
        n.tag = n.tag.split("}")[-1]
    assert root.find("./asset/up_axis").text == "Z_UP"
    assert float(root.find("./asset/unit").get("meter")) == 1.0
    diff = {n.get("id"): floats(n.find(".//diffuse/color").text)[:3] for n in root.findall(".//effect")}
    mat = {n.get("id"): diff[n.find("instance_effect").get("url")[1:]] for n in root.findall(".//material")}
    faces = {n.get("id"): n.find("mesh") for n in root.findall(".//geometry")}
    chunks = []

    def emit(n, parent):
        t = parent @ floats(n.find("matrix").text).reshape(4, 4)
        for geom in n.findall("instance_geometry"):
            targets = {
                x.get("symbol"): mat[x.get("target")[1:]] for x in geom.findall(".//instance_material")
            }
            m = faces[geom.get("url")[1:]]
            arrays = {
                a.get("id"): floats(a.find("float_array").text).reshape(
                    -1, int(a.find(".//accessor").get("stride"))
                )
                for a in m.findall("source")
            }
            for arr in m.findall("vertices"):
                arrays[arr.get("id")] = arrays[arr.find("input").get("source")[1:]]
            for f in m.findall("triangles"):
                idx = {
                    q.get("semantic"): (int(q.get("offset")), arrays[q.get("source")[1:]])
                    for q in f.findall("input")
                }
                points = np.fromstring(f.find("p").text, dtype="i4", sep=" ").reshape(
                    -1, max(q[0] for q in idx.values()) + 1
                )

                def get(key):
                    i, src = idx[key]
                    return src[points[:, i]]

                verts = get("VERTEX") @ t[:3, :3].T + t[:3, 3]
                normals = get("NORMAL") @ np.linalg.inv(t[:3, :3])
                normals /= np.maximum(1e-18, np.linalg.norm(normals, axis=1, keepdims=True))
                colors = np.broadcast_to(targets[f.get("material")], verts.shape) * 255
                if np.linalg.det(t[:3, :3]) < 0:
                    verts = verts.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3)
                    normals = normals.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3)
                chunks.append(np.c_[verts, normals, colors].astype("f4"))
        for child in n.findall("node"):
            emit(child, t)

    for node in root.findall("./library_visual_scenes/visual_scene/node"):
        emit(node, np.eye(4))
    data = np.concatenate(chunks)
    assert np.isfinite(data).all()
    assert len(data) // 3 == sum(int(v.get("count")) for v in root.findall(".//triangles"))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Also download the DAE materials and build the optional CPU renderer",
    )
    parser.add_argument("--source", type=Path, help="Optional local checkout of agx_arm_urdf")
    args = parser.parse_args()
    prepare(args.visual, args.source)
    if args.visual:
        data = {
            Path(f).stem: read(Path(f).stem)
            for f in json.loads((HERE / "meshes.json").read_text())
            if f.endswith(".dae")
        }
        np.savez(P / "visual.npz", **data)
        subprocess.run(
            [
                "g++",
                "-O3",
                "-ffast-math",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(HERE / "surface.cpp"),
                "-o",
                str(P / "surface.so"),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
