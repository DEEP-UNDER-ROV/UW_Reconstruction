#!/usr/bin/env python3
import argparse
import os
import subprocess
import tempfile

import cv2
import numpy as np


def to_text_model(model_dir):
    if os.path.isfile(os.path.join(model_dir, "images.txt")):
        return model_dir
    out = tempfile.mkdtemp(prefix="colmap_txt_")
    subprocess.run(["colmap", "model_converter", "--input_path", model_dir, "--output_path", out,
                    "--output_type", "TXT"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image_path", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--prefix", default="rgb/")
    p.add_argument("--keep-unseen", action="store_true")
    args = p.parse_args()

    model = to_text_model(args.model)

    ids, xyz, old_rgb = [], [], []
    for line in open(os.path.join(model, "points3D.txt")):
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        ids.append(int(v[0]))
        xyz.append([float(v[1]), float(v[2]), float(v[3])])
        old_rgb.append([int(v[4]), int(v[5]), int(v[6])])
    index = {pid: i for i, pid in enumerate(ids)}
    xyz = np.array(xyz)
    old_rgb = np.array(old_rgb, dtype=np.float64)
    colour_sum = np.zeros((len(ids), 3))
    count = np.zeros(len(ids))

    lines = [l for l in open(os.path.join(model, "images.txt")) if not l.startswith("#")]
    used = 0
    for header, points in zip(lines[0::2], lines[1::2]):
        name = header.split()[9]
        if not name.startswith(args.prefix):
            continue
        image = cv2.imread(os.path.join(args.image_path, name), cv2.IMREAD_COLOR)
        if image is None:
            print(f"cannot read {name}, skipped")
            continue
        used += 1
        v = points.split()
        obs = np.array(v, dtype=np.float64).reshape(-1, 3)
        obs = obs[obs[:, 2] >= 0]
        h, w = image.shape[:2]
        u = np.clip(np.round(obs[:, 0] - 0.5).astype(int), 0, w - 1)
        r = np.clip(np.round(obs[:, 1] - 0.5).astype(int), 0, h - 1)
        rows = np.array([index.get(int(i), -1) for i in obs[:, 2]])
        ok = rows >= 0
        np.add.at(colour_sum, rows[ok], image[r[ok], u[ok], ::-1])
        np.add.at(count, rows[ok], 1)

    seen = count > 0
    colours = np.where(seen[:, None], colour_sum / np.maximum(count, 1)[:, None], old_rgb.mean(1, keepdims=True))
    keep = np.ones(len(ids), bool) if args.keep_unseen else seen
    pts, cols = xyz[keep], np.clip(np.round(colours[keep]), 0, 255).astype(np.uint8)

    with open(args.output, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(pts), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = pts, cols
        f.write(rec.tobytes())
    print(f"{used} colour images, {int(seen.sum())}/{len(ids)} points seen by the colour camera, "
          f"wrote {len(pts)} points to {args.output}")


if __name__ == "__main__":
    main()
