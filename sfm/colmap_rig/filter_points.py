#!/usr/bin/env python3
# filter_points.py <model_in> <model_out>   removes floating particles from a sparse model, rig and poses untouched.
#   --min-frames 3     seen at this many different moments (one frame = all cameras at one time)
#   --min-dist 0.3     metres, drop points closer than this to every camera that saw them
#   --sor-k 16 --sor-std 1.0      statistical outlier removal on the k nearest neighbours
#   --radius 0 --min-neighbours 8   keep points with enough neighbours within radius in metres, off by default (depends on point density)
#   --every 1          then keep only every n-th remaining point (thins a model)
# also writes <model_out>/points.ply for viewing.
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def colmap_convert(src, dst, kind):
    os.makedirs(dst, exist_ok=True)
    subprocess.run(["colmap", "model_converter", "--input_path", src, "--output_path", dst,
                    "--output_type", kind], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def data_lines(path):
    return [l.rstrip("\n") for l in open(path) if not l.startswith("#")]


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def knn(xyz, k):
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        sys.exit("needs scipy: pip install scipy")
    tree = cKDTree(xyz)
    d, _ = tree.query(xyz, k=k + 1, workers=-1)
    return tree, d[:, 1:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_in")
    p.add_argument("model_out")
    p.add_argument("--min-frames", type=int, default=3)
    p.add_argument("--min-dist", type=float, default=0.3)
    p.add_argument("--sor-k", type=int, default=16)
    p.add_argument("--sor-std", type=float, default=1.0)
    p.add_argument("--radius", type=float, default=0.0)
    p.add_argument("--min-neighbours", type=int, default=8)
    p.add_argument("--every", type=int, default=1)
    args = p.parse_args()

    tmp = tempfile.mkdtemp(prefix="filter_points_")
    src = args.model_in
    if not os.path.isfile(os.path.join(src, "images.txt")):
        src = os.path.join(tmp, "in")
        colmap_convert(args.model_in, src, "TXT")

    img_lines = data_lines(os.path.join(src, "images.txt"))
    frame_of, centre_of = {}, {}
    for header in img_lines[0::2]:
        v = header.split()
        iid = int(v[0])
        q, t = np.array(v[1:5], float), np.array(v[5:8], float)
        centre_of[iid] = -rotation(q).T @ t
        frame_of[iid] = os.path.basename(v[9])

    pt_lines = data_lines(os.path.join(src, "points3D.txt"))
    ids, xyz, frames_seen, nearest = [], [], [], []
    for line in pt_lines:
        v = line.split()
        if not v:
            continue
        pos = np.array(v[1:4], float)
        obs = [int(i) for i in v[8::2]]
        ids.append(int(v[0]))
        xyz.append(pos)
        frames_seen.append(len({frame_of[i] for i in obs}))
        nearest.append(min(np.linalg.norm(pos - centre_of[i]) for i in obs) if obs else 0.0)
    ids, xyz = np.array(ids), np.array(xyz)
    frames_seen, nearest = np.array(frames_seen), np.array(nearest)
    n = len(ids)
    keep = np.ones(n, bool)

    def report(name, mask):
        removed = int((keep & ~mask).sum())
        keep[:] &= mask
        print(f"{name:<34} removes {removed:>9}  ({100 * removed / n:5.1f}%)  left {int(keep.sum())}")

    print(f"{n} points in")
    report(f"seen in < {args.min_frames} frames", frames_seen >= args.min_frames)
    report(f"closer than {args.min_dist} m to its cameras", nearest >= args.min_dist)
    if args.sor_k > 0 and keep.sum() > args.sor_k:
        sub = np.where(keep)[0]
        _, d = knn(xyz[sub], args.sor_k)
        mean = d.mean(axis=1)
        ok = np.zeros(n, bool)
        ok[sub] = mean <= mean.mean() + args.sor_std * mean.std()
        report(f"sparse neighbourhood (k={args.sor_k}, {args.sor_std} std)", ok)
    if args.radius > 0 and args.min_neighbours > 0 and keep.sum() > args.min_neighbours:
        sub = np.where(keep)[0]
        from scipy.spatial import cKDTree
        counts = np.array([len(c) - 1 for c in cKDTree(xyz[sub]).query_ball_point(xyz[sub], args.radius, workers=-1)])
        ok = np.zeros(n, bool)
        ok[sub] = counts >= args.min_neighbours
        report(f"< {args.min_neighbours} neighbours within {args.radius} m", ok)

    if args.every > 1:
        sub = np.where(keep)[0]
        ok = np.zeros(n, bool)
        ok[sub[::args.every]] = True
        report(f"thinned to every {args.every}th point", ok)

    kept = set(ids[keep].tolist())
    out_txt = os.path.join(tmp, "out")
    os.makedirs(out_txt, exist_ok=True)
    for name in os.listdir(src):
        if name not in ("images.txt", "points3D.txt"):
            shutil.copy2(os.path.join(src, name), out_txt)
    with open(os.path.join(out_txt, "points3D.txt"), "w") as f:
        for line in pt_lines:
            v = line.split()
            if v and int(v[0]) in kept:
                f.write(line + "\n")
    with open(os.path.join(out_txt, "images.txt"), "w") as f:
        for header, obs in zip(img_lines[0::2], img_lines[1::2]):
            v = obs.split()
            for i in range(2, len(v), 3):
                if v[i] != "-1" and int(v[i]) not in kept:
                    v[i] = "-1"
            f.write(header + "\n" + " ".join(v) + "\n")

    colmap_convert(out_txt, args.model_out, "BIN")
    rgb = np.array([[int(c) for c in l.split()[4:7]] for l in pt_lines if l.split() and int(l.split()[0]) in kept],
                   np.uint8)
    pts = xyz[keep].astype(np.float32)
    with open(os.path.join(args.model_out, "points.ply"), "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(pts), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = pts, rgb
        f.write(rec.tobytes())
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{int(keep.sum())} of {n} points kept -> {args.model_out} (and points.ply)")


if __name__ == "__main__":
    main()
