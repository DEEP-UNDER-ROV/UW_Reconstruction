#!/usr/bin/env python3
import argparse
import re
import struct
from pathlib import Path

import numpy as np


def read_images_bin(path):
    images = []
    with open(path, "rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            image_id = struct.unpack("<i", f.read(4))[0]
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            camera_id = struct.unpack("<i", f.read(4))[0]
            name = b""
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name += ch
            num_points2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(num_points2d * 24, 1)
            images.append({
                "id": image_id,
                "name": name.decode(),
                "q_wxyz": np.array([qw, qx, qy, qz]),
                "t": np.array([tx, ty, tz]),
            })
    return images


def read_images_txt(path):
    images = []
    lines = [l for l in open(path) if not l.startswith("#") and l.strip()]
    for line in lines[0::2]:
        e = line.split()
        images.append({
            "id": int(e[0]),
            "name": e[9],
            "q_wxyz": np.array([float(v) for v in e[1:5]]),
            "t": np.array([float(v) for v in e[5:8]]),
        })
    return images


def quat_to_rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat_xyzw(R):
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def timestamp_from_name(name):
    stem = Path(name).stem
    if re.fullmatch(r"\d+(\.\d+)?", stem):
        value = float(stem)
        return value * 1e-9 if value > 1e14 else value
    return None


def natural_key(name):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


def main():
    parser = argparse.ArgumentParser(description="Export COLMAP camera trajectory (camera-to-world) to TUM format")
    parser.add_argument("sparse_dir", help="folder with images.bin or images.txt, e.g. sparse/0")
    parser.add_argument("output", help="output trajectory file, e.g. colmap_traj.txt")
    parser.add_argument("--fps", type=float, default=0.0,
                        help="if names have no timestamp, use index/fps as time (0 = plain index)")
    args = parser.parse_args()

    sparse = Path(args.sparse_dir)
    if (sparse / "images.bin").exists():
        images = read_images_bin(sparse / "images.bin")
    else:
        images = read_images_txt(sparse / "images.txt")

    images.sort(key=lambda im: natural_key(im["name"]))
    stamps = [timestamp_from_name(im["name"]) for im in images]
    use_name_time = all(s is not None for s in stamps)

    with open(args.output, "w") as out:
        out.write("# timestamp tx ty tz qx qy qz qw  (camera-to-world)\n")
        for index, im in enumerate(images):
            R_cw = quat_to_rot(im["q_wxyz"])
            R_wc = R_cw.T
            center = -R_wc @ im["t"]
            q = rot_to_quat_xyzw(R_wc)
            if use_name_time:
                t = stamps[index]
            elif args.fps > 0:
                t = index / args.fps
            else:
                t = float(index)
            out.write(f"{t:.9f} {center[0]:.9f} {center[1]:.9f} {center[2]:.9f} "
                      f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")

    print(f"{len(images)} registered images -> {args.output}")
    print("time source:", "image names" if use_name_time else ("index/fps" if args.fps > 0 else "index"))


if __name__ == "__main__":
    main()
