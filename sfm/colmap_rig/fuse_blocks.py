#!/usr/bin/env python3
# fuse_blocks.py <dense_dir> --output fused.ply [--prefix rgb/] [--block 150] [--overlap 0] [--min-pixels 5] [--mask-path dir]
# runs colmap stereo_fusion on consecutive blocks of frames and merges the parts into one ply.
# each block loads fully into memory and fuses multithreaded, no cache.
import argparse
import os
import subprocess
import sys
from collections import defaultdict


def read_ply(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            header.append(line)
            if line.strip() == b"end_header":
                break
        body = f.read()
    count = next(int(l.split()[2]) for l in header if l.startswith(b"element vertex"))
    return header, count, body


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dense_dir")
    p.add_argument("--output", required=True)
    p.add_argument("--prefix", default="")
    p.add_argument("--block", type=int, default=150)
    p.add_argument("--overlap", type=int, default=0)
    p.add_argument("--min-pixels", type=int, default=5)
    p.add_argument("--mask-path")
    args = p.parse_args()

    stereo = os.path.join(args.dense_dir, "stereo")
    full = os.path.join(stereo, "fusion_all.cfg")
    names = [l.strip() for l in open(full) if l.strip() and l.strip().startswith(args.prefix)]
    if not names:
        sys.exit("no images with prefix " + repr(args.prefix) + " in " + full)
    by_frame = defaultdict(list)
    for n in names:
        by_frame[os.path.basename(n)].append(n)
    frames = sorted(by_frame)

    parts_dir = os.path.join(args.dense_dir, "fusion_parts")
    os.makedirs(parts_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.output))[0]
    step = max(1, args.block)
    starts = list(range(0, len(frames), step))
    parts = []
    try:
        for k, s in enumerate(starts):
            chunk = frames[max(0, s - args.overlap):s + step + args.overlap]
            out = os.path.join(parts_dir, f"{tag}_{k:03d}.ply")
            parts.append(out)
            if os.path.isfile(out):
                print(f"block {k + 1}/{len(starts)} done already")
                continue
            with open(os.path.join(stereo, "fusion.cfg"), "w") as f:
                for fr in chunk:
                    f.write("\n".join(by_frame[fr]) + "\n")
            print(f"block {k + 1}/{len(starts)}: frames {chunk[0]} .. {chunk[-1]}", flush=True)
            cmd = ["colmap", "stereo_fusion", "--workspace_path", args.dense_dir, "--workspace_format", "COLMAP",
                   "--input_type", "geometric", "--StereoFusion.min_num_pixels", str(args.min_pixels),
                   "--StereoFusion.use_cache", "0", "--output_path", out + ".tmp"]
            if args.mask_path:
                cmd += ["--StereoFusion.mask_path", args.mask_path]
            subprocess.run(cmd, check=True)
            os.replace(out + ".tmp", out)
            if os.path.isfile(out + ".tmp.vis"):
                os.remove(out + ".tmp.vis")
    finally:
        with open(os.path.join(stereo, "fusion.cfg"), "w") as f:
            f.write(open(full).read())

    header, total, bodies = None, 0, []
    for part in parts:
        h, n, b = read_ply(part)
        if header is None:
            header = h
        elif [l for l in h if not l.startswith(b"element vertex")] != [l for l in header if not l.startswith(b"element vertex")]:
            sys.exit("ply headers differ between parts")
        total += n
        bodies.append(b)
    with open(args.output, "wb") as f:
        for l in header:
            f.write(f"element vertex {total}\n".encode() if l.startswith(b"element vertex") else l)
        for b in bodies:
            f.write(b)
    print(f"{len(parts)} blocks, {total} points -> {args.output}")


if __name__ == "__main__":
    main()
