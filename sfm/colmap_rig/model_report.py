#!/usr/bin/env python3
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np


def analyze(path):
    out = subprocess.run(["colmap", "model_analyzer", "--path", path], capture_output=True, text=True)
    text = out.stdout + out.stderr
    def grab(label, cast):
        m = re.search(label + r":\s*([0-9.]+)", text)
        return cast(m.group(1)) if m else 0
    return {"frames": grab("Registered frames", int), "images": grab("Registered images", int),
            "points": grab("Points", int), "error": grab("Mean reprojection error", float)}


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sparse_dir")
    p.add_argument("--total-frames", type=int, default=0)
    p.add_argument("--expected-baseline", type=float, default=0.09488)
    args = p.parse_args()

    models = sorted((d for d in os.listdir(args.sparse_dir) if d.isdigit()), key=int)
    if not models:
        print(f"no model in {args.sparse_dir}")
        return 1
    stats = {m: analyze(os.path.join(args.sparse_dir, m)) for m in models}
    print(f"{'model':>5} {'frames':>7} {'images':>7} {'points':>8} {'error px':>9}")
    for m in models:
        s = stats[m]
        print(f"{m:>5} {s['frames']:>7} {s['images']:>7} {s['points']:>8} {s['error']:>9.3f}")
    best = max(models, key=lambda m: stats[m]["images"])
    best_path = os.path.join(args.sparse_dir, best)
    registered = sum(s["frames"] for s in stats.values())
    if args.total_frames:
        print(f"registered {registered}/{args.total_frames} frames over {len(models)} models, "
              f"largest is model {best} with {stats[best]['frames']} "
              f"({100 * stats[best]['frames'] / args.total_frames:.0f}%)")
    if len(models) > 1:
        print("WARN   the sequence split into several models, only the largest is used downstream")

    txt = tempfile.mkdtemp(prefix="colmap_txt_")
    subprocess.run(["colmap", "model_converter", "--input_path", best_path, "--output_path", txt,
                    "--output_type", "TXT"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("cameras of the largest model (id model width height params):")
    for line in open(os.path.join(txt, "cameras.txt")):
        if not line.startswith("#"):
            print("  " + line.strip())

    centres = {}
    lines = [l for l in open(os.path.join(txt, "images.txt")) if not l.startswith("#")]
    for header in lines[0::2]:
        v = header.split()
        q, t = np.array(v[1:5], float), np.array(v[5:8], float)
        centres[v[9]] = -rotation(q).T @ t
    for other in ("infra2", "rgb"):
        d = [np.linalg.norm(c - centres[n.replace("infra1/", other + "/", 1)])
             for n, c in centres.items()
             if n.startswith("infra1/") and n.replace("infra1/", other + "/", 1) in centres]
        if d:
            print(f"infra1-{other} distance: mean {np.mean(d) * 1000:.2f} mm, "
                  f"min {np.min(d) * 1000:.2f}, max {np.max(d) * 1000:.2f} over {len(d)} frames")
            if other == "infra2":
                mean = float(np.mean(d))
                constant = (np.max(d) - np.min(d)) < 0.01 * mean
                factor = args.expected_baseline / mean
                if abs(factor - 1) > 0.01 and constant:
                    print(f"NOTE   rig held but the model is scaled, multiply the model by {factor:.5f} for metres")
                elif abs(factor - 1) > 0.01:
                    print(f"WARN   baseline varies between frames and differs from {args.expected_baseline * 1000:.2f} mm, "
                          f"the rig constraint did not hold and the scale is not metric")
                if constant:
                    with open(os.path.join(args.sparse_dir, "metric_scale.txt"), "w") as f:
                        f.write(f"{factor:.8f}\n")

    with open(os.path.join(args.sparse_dir, "best_model.txt"), "w") as f:
        f.write(best_path + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
