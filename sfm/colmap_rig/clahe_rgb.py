#!/usr/bin/env python3
# contrast-enhanced copy of the colour images for feature matching only. colours for dense stay the originals
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2

p = argparse.ArgumentParser()
p.add_argument("work")
p.add_argument("--clip", type=float, default=3.0)
args = p.parse_args()

src, dst = os.path.join(args.work, "images"), os.path.join(args.work, "images_sfm")
os.makedirs(os.path.join(dst, "rgb"), exist_ok=True)
# colmap does not walk into linked folders, so link every file
for cam in ("infra1", "infra2"):
    folder = os.path.join(dst, cam)
    if os.path.islink(folder):
        os.remove(folder)
    os.makedirs(folder, exist_ok=True)
    for name in os.listdir(os.path.join(src, cam)):
        link = os.path.join(folder, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join("..", "..", "images", cam, name), link)
mask_path = os.path.join(args.work, "masks", "rgb_mask.png")
empty = cv2.imread(mask_path, 0) == 0 if os.path.isfile(mask_path) else None


def one(name):
    lab = cv2.cvtColor(cv2.imread(os.path.join(src, "rgb", name)), cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=args.clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if empty is not None and empty.shape == out.shape[:2]:
        out[empty] = 0
    cv2.imwrite(os.path.join(dst, "rgb", name), out)


names = sorted(os.listdir(os.path.join(src, "rgb")))
with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
    list(pool.map(one, names))
print(f"{len(names)} colour images enhanced for sfm in {dst}/rgb")
