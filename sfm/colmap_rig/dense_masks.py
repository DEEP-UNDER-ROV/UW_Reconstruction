#!/usr/bin/env python3
import argparse
import os

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("dense_dir")
p.add_argument("--erode", type=int, default=5)
args = p.parse_args()

image_root = os.path.join(args.dense_dir, "images")
mask_root = os.path.join(args.dense_dir, "masks")
close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.erode + 1, 2 * args.erode + 1))
count, covered = 0, 0.0
for folder, _, files in os.walk(image_root):
    for name in files:
        image = cv2.imread(os.path.join(folder, name), cv2.IMREAD_UNCHANGED)
        if image is None:
            continue
        valid = (image.reshape(image.shape[0], image.shape[1], -1).max(axis=2) > 0).astype(np.uint8) * 255
        # dark scene pixels inside the valid area are not border
        valid = cv2.morphologyEx(valid, cv2.MORPH_CLOSE, close)
        valid = cv2.erode(valid, erode, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        out = os.path.join(mask_root, os.path.relpath(folder, image_root))
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(os.path.join(out, name + ".png"), valid)
        count += 1
        covered += float((valid > 0).mean())
print(f"{count} dense masks in {mask_root}, mean valid area {100 * covered / max(count, 1):.1f}%")
