#!/usr/bin/env python3
# why does stereo depth fail? contrast, row alignment and how much each filter in water_correct.py throws away
import argparse
import os

import cv2
import numpy as np

from water_correct import load_rig

p = argparse.ArgumentParser()
p.add_argument("work")
p.add_argument("--frames", type=int, default=12)
p.add_argument("--zmin", type=float, default=0.3)
p.add_argument("--zmax", type=float, default=6.0)
p.add_argument("--min-texture", type=float, default=3.0)
p.add_argument("--clahe", type=float, default=3.0)
args = p.parse_args()

rig = load_rig(os.path.join(args.work, "rig_config.json"))
left_dir, right_dir = os.path.join(args.work, "images", "infra1"), os.path.join(args.work, "images", "infra2")
names = sorted(os.listdir(left_dir))
names = names[::max(1, len(names) // args.frames)][:args.frames]
mask_path = os.path.join(args.work, "masks", "infra1_mask.png")
mask = cv2.imread(mask_path, 0) if os.path.isfile(mask_path) else None
ndisp = int(np.ceil(rig["f"] * rig["baseline"] / args.zmin / 16.0)) * 16
print(f"f {rig['f']:.1f} px, baseline {rig['baseline'] * 1000:.1f} mm, disparity search 0..{ndisp} px "
      f"({args.zmin} m = {rig['f'] * rig['baseline'] / args.zmin:.0f} px, {args.zmax} m = {rig['f'] * rig['baseline'] / args.zmax:.0f} px)")
print(f"{'frame':18s} {'mean':>5s} {'contrast':>8s} {'texture':>7s} | {'matches':>7s} {'dy px':>6s} {'dx px':>6s} | "
      f"{'sgbm':>5s} {'+texture':>8s} {'+consist':>8s} {'+range':>6s}")

sift = cv2.SIFT_create(2000)
rows, best = [], (-1, None)
for name in names:
    left, right = cv2.imread(os.path.join(left_dir, name), 0), cv2.imread(os.path.join(right_dir, name), 0)
    if args.clahe > 0:
        eq = cv2.createCLAHE(clipLimit=args.clahe, tileGridSize=(8, 8))
        left, right = eq.apply(left), eq.apply(right)
    inside = np.ones(left.shape, bool) if mask is None else mask > 0
    smooth = cv2.GaussianBlur(left.astype(np.float32), (0, 0), 1.5)
    mean = cv2.boxFilter(smooth, -1, (15, 15))
    texture = np.sqrt(np.maximum(cv2.boxFilter(smooth * smooth, -1, (15, 15)) - mean * mean, 0))

    dy = dx = float("nan")
    count = 0
    ka, da = sift.detectAndCompute(left, None)
    kb, db = sift.detectAndCompute(right, None)
    if da is not None and db is not None and len(ka) > 10 and len(kb) > 10:
        good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.7 * n.distance]
        count = len(good)
        if count >= 8:
            d = np.array([np.array(ka[m.queryIdx].pt) - np.array(kb[m.trainIdx].pt) for m in good])
            dx, dy = float(np.median(d[:, 0])), float(np.median(d[:, 1]))

    disp = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=5, P1=200, P2=800, disp12MaxDiff=1,
                                 uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY).compute(left, right).astype(np.float32) / 16.0
    v0 = (disp > 0.5) & inside
    v1 = v0 & (texture > args.min_texture)
    v2 = v1 & (np.abs(disp - cv2.medianBlur(disp, 5)) < 1.0)
    depth = rig["f"] * rig["baseline"] / np.maximum(disp, 0.5)
    v3 = v2 & (depth > args.zmin) & (depth < args.zmax)
    n = inside.sum()
    print(f"{name:18s} {left[inside].mean():5.0f} {left[inside].std():8.1f} {np.median(texture[inside]):7.2f} | "
          f"{count:7d} {dy:6.2f} {dx:6.1f} | {100 * v0.sum() / n:4.0f}% {100 * v1.sum() / n:7.0f}% "
          f"{100 * v2.sum() / n:7.0f}% {100 * v3.sum() / n:5.0f}%")
    rows.append((left[inside].std(), np.median(texture[inside]), count, dy, dx, v0.sum() / n, v1.sum() / n, v3.sum() / n))
    if v0.sum() / n > best[0]:
        colour = cv2.applyColorMap(np.clip(disp / ndisp * 255 * 2, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        colour[~v0] = 0
        best = (v0.sum() / n, np.hstack([cv2.cvtColor(left, cv2.COLOR_GRAY2BGR), cv2.cvtColor(right, cv2.COLOR_GRAY2BGR), colour]))

r = np.array(rows, float)
out = os.path.join(args.work, "water", "stereo_check_clahe.png" if args.clahe > 0 else "stereo_check.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
if best[1] is not None:
    cv2.imwrite(out, best[1])
print()
dy = np.nanmedian(np.abs(r[:, 3])) if np.isfinite(r[:, 3]).any() else float("nan")
if not np.isfinite(dy):
    print("too few feature matches between left and right to check the row alignment")
elif dy > 1.0:
    print(f"rows are off by {dy:.1f} px between left and right. the pair is not row aligned, block matching cannot work")
else:
    print(f"row alignment ok ({dy:.2f} px)")
if np.nanmedian(r[:, 4]) < 0:
    print("disparity is negative, left and right are swapped")
if np.median(r[:, 5]) < 0.2:
    print("the matcher itself finds little, before any filter")
elif np.median(r[:, 6]) < 0.5 * np.median(r[:, 5]):
    print(f"the texture filter removes most of it (median texture {np.median(r[:, 1]):.2f}, threshold {args.min_texture}). "
          f"try --min-texture {max(0.3, np.median(r[:, 1]) * 0.4):.1f}")
print(f"left | right | disparity of the best frame: {out}")
