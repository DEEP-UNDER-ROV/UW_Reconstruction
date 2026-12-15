#!/usr/bin/env python3
import argparse
import csv
import os
import sys

import cv2
import numpy as np

EXPECTED_SIZE = {"infra1": (848, 480), "infra2": (848, 480), "color": (1280, 720)}
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--cameras", nargs="+", default=["infra1", "infra2", "color"])
    p.add_argument("--min-frames", type=int, default=20)
    p.add_argument("--gap-factor", type=float, default=2.5)
    args = p.parse_args()

    problems, warnings = [], []
    names = {}
    for camera in args.cameras:
        folder = os.path.join(args.dataset, camera)
        if not os.path.isdir(folder):
            problems.append(f"missing folder {folder}")
            continue
        names[camera] = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS))
        print(f"{camera:7s} {len(names[camera])} images")
    if problems:
        print("\n".join("ERROR  " + m for m in problems))
        return 1

    common = sorted(set.intersection(*(set(v) for v in names.values())))
    print(f"paired  {len(common)} frames present in every camera")
    for camera, files in names.items():
        missing = sorted(set(files) - set(common))
        if missing:
            shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
            warnings.append(f"{camera}: {len(missing)} unpaired frames will be dropped ({shown})")
    if len(common) < args.min_frames:
        problems.append(f"only {len(common)} paired frames")

    for camera in names:
        if not common:
            break
        sizes = set()
        for name in (common[0], common[len(common) // 2], common[-1]):
            image = cv2.imread(os.path.join(args.dataset, camera, name), cv2.IMREAD_UNCHANGED)
            if image is None:
                problems.append(f"{camera}: cannot read {name}")
                continue
            sizes.add((image.shape[1], image.shape[0]))
        print(f"{camera:7s} size {sorted(sizes)}")
        expected = EXPECTED_SIZE.get(camera)
        if len(sizes) > 1:
            problems.append(f"{camera}: mixed image sizes {sorted(sizes)}")
        elif expected and sizes and sizes != {expected}:
            problems.append(f"{camera}: size {sizes.pop()} does not match the calibration {expected}")

    csv_path = os.path.join(args.dataset, "frames.csv")
    if os.path.isfile(csv_path):
        stamps = {}
        for row in csv.DictReader(open(csv_path)):
            stamps.setdefault(os.path.basename(row["file"]), {})[row["file"].split("/")[0]] = float(row["stamp_sec"])
        t = np.array([min(stamps[n].values()) for n in common if n in stamps])
        spread = np.array([max(stamps[n].values()) - min(stamps[n].values()) for n in common if n in stamps])
        if len(t) > 2:
            dt = np.diff(t)
            median = float(np.median(dt))
            print(f"timing  {t[-1] - t[0]:.1f} s, median step {median:.3f} s ({1 / median:.2f} fps), "
                  f"max step {dt.max():.3f} s")
            print(f"sync    max stamp spread inside a frame {spread.max() * 1000:.2f} ms")
            if (dt <= 0).any():
                problems.append("timestamps are not increasing, the frame order is wrong")
            gaps = np.where(dt > args.gap_factor * median)[0]
            if len(gaps):
                shown = ", ".join(f"{common[i]} (+{dt[i]:.1f}s)" for i in gaps[:8])
                warnings.append(f"{len(gaps)} time gaps, the reconstruction may split there: {shown}")
            if spread.max() > 0.02:
                warnings.append(f"cameras differ by up to {spread.max() * 1000:.0f} ms inside one frame")
            if median > 0.5:
                warnings.append(f"only {1 / median:.1f} frames per second, consecutive frames may overlap too little")
    else:
        warnings.append("no frames.csv, timing not checked")

    for m in warnings:
        print("WARN   " + m)
    for m in problems:
        print("ERROR  " + m)
    print("check " + ("FAILED" if problems else "passed"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
