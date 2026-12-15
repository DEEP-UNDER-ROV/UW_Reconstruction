#!/usr/bin/env python3
# make_image_list.py <work_dir> --slice first:last     writes <work_dir>/image_list_<first>_<last>.txt for IMAGE_LIST
#   --model-images images.txt keeps only images registered in that model, --output sets the file
# make_image_list.py <work_dir> --registered images.txt  prints which frame indices a model registered
# indices count the sorted infra1 frames from 0, last excluded. first:last:step takes every step-th frame
import argparse
import os
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work_dir")
    p.add_argument("--slice")
    p.add_argument("--registered")
    p.add_argument("--max-gap", type=int, default=30)
    p.add_argument("--model-images", help="images.txt of a model, keep only images registered in it")
    p.add_argument("--output")
    args = p.parse_args()

    images = os.path.join(args.work_dir, "images")
    cameras = sorted(d for d in os.listdir(images) if os.path.isdir(os.path.join(images, d)))
    frames = sorted(os.listdir(os.path.join(images, "infra1")))
    print(f"{len(frames)} frames, cameras: {' '.join(cameras)}")

    if args.registered:
        index = {name: i for i, name in enumerate(frames)}
        seen = set()
        for line in open(args.registered):
            for token in line.split():
                if token.startswith("infra1/") and token[7:] in index:
                    seen.add(index[token[7:]])
        if not seen:
            sys.exit("no infra1 names found in " + args.registered)
        ids = sorted(seen)
        print(f"{len(ids)} registered frames, runs (gaps up to {args.max_gap} joined):")
        start = prev = ids[0]
        for i in ids[1:] + [None]:
            if i is None or i - prev > args.max_gap:
                inside = sum(1 for k in ids if start <= k <= prev)
                print(f"  {start}:{prev + 1}  {inside} registered of {prev + 1 - start}")
                start = i
            prev = i

    if args.slice:
        parts = [int(v) if v else None for v in args.slice.split(":")] + [None]
        first, last, step = parts[0], parts[1], parts[2]
        chosen = frames[first:last:step]
        if not chosen:
            sys.exit("slice is empty")
        registered = None
        if args.model_images:
            registered = set()
            for line in open(args.model_images):
                if not line.startswith("#"):
                    registered.update(t for t in line.split() if "/" in t)
        out = args.output or os.path.join(args.work_dir, f"image_list_{first or 0}_{last or len(frames)}.txt")
        written = 0
        with open(out, "w") as f:
            for cam in cameras:
                have = set(os.listdir(os.path.join(images, cam)))
                for name in chosen:
                    if name in have and (registered is None or f"{cam}/{name}" in registered):
                        f.write(f"{cam}/{name}\n")
                        written += 1
        if not written:
            sys.exit("no images left in the slice")
        print(f"{len(chosen)} frames ({chosen[0]} .. {chosen[-1]}), {written} images -> {out}")


if __name__ == "__main__":
    main()
