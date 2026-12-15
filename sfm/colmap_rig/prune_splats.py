#!/usr/bin/env python3
# prune_splats.py <run_dir> [--min-opacity 0.1] [--ref fused.ply --max-dist 0.05] [--dry-run]
# removes gaussians from a nerfstudio splat checkpoint and saves the result as the next step,
# so ns-render / ns-viewer load it as the latest. delete that file to go back.
# rerunning always starts again from the original checkpoint.
# --ref keeps only gaussians within --max-dist metres of a reference cloud in colmap coordinates
# (the colmap dense cloud), converted with the run's dataparser_transforms.json.
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch


def read_ply_xyz(path):
    types = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1",
             "int": "<i4", "int32": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}
    with open(path, "rb") as f:
        props, count, fmt, in_vertex = [], 0, "", False
        while True:
            line = f.readline().decode().strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                in_vertex = line.split()[1] == "vertex"
                if in_vertex:
                    count = int(line.split()[2])
            elif line.startswith("property") and in_vertex:
                t, name = line.split()[1:3]
                props.append((name, types[t]))
            elif line == "end_header":
                break
        if fmt != "binary_little_endian":
            sys.exit("only binary little endian ply is supported: " + path)
        data = np.frombuffer(f.read(count * np.dtype(props).itemsize), dtype=np.dtype(props), count=count)
    return np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", help="folder with config.yml and nerfstudio_models/")
    p.add_argument("--min-opacity", type=float, default=0.1)
    p.add_argument("--ref", help="reference cloud (ply) in colmap coordinates, e.g. dense fused.ply")
    p.add_argument("--max-dist", type=float, default=0.05, help="metres, used with --ref")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    models = os.path.join(args.run_dir, "nerfstudio_models")
    marker = os.path.join(models, "pruned.txt")
    mine = open(marker).read().strip() if os.path.isfile(marker) else ""
    ckpts = sorted((c for c in glob.glob(os.path.join(models, "step-*.ckpt")) if os.path.basename(c) != mine),
                   key=lambda s: int(re.search(r"step-(\d+)", s).group(1)))
    if not ckpts:
        sys.exit("no checkpoints in " + models)
    src = ckpts[-1]
    state = torch.load(src, map_location="cpu")
    pipe = state["pipeline"]

    op_keys = [k for k in pipe if k.endswith("opacities")]
    mean_keys = [k for k in pipe if k.endswith("means")]
    if len(op_keys) != 1 or len(mean_keys) != 1:
        sys.exit(f"expected one opacities and one means tensor, found {op_keys} {mean_keys}")
    opac = torch.sigmoid(pipe[op_keys[0]].reshape(-1)).numpy()
    means = pipe[mean_keys[0]].numpy()
    n = len(opac)
    print(f"{src}: {n} gaussians")
    print("opacity percentiles 5/25/50/75/95:", np.round(np.percentile(opac, [5, 25, 50, 75, 95]), 3))
    for t in (0.05, 0.1, 0.2, 0.3, 0.5):
        print(f"  below {t:.2f}: {100 * (opac < t).mean():5.1f}%")

    keep = opac >= args.min_opacity
    print(f"opacity < {args.min_opacity}: removes {n - keep.sum()} ({100 * (1 - keep.mean()):.1f}%)")

    if args.ref:
        from scipy.spatial import cKDTree
        tf = json.load(open(os.path.join(args.run_dir, "dataparser_transforms.json")))
        T, s = np.array(tf["transform"]), float(tf["scale"])
        ref = read_ply_xyz(args.ref)
        ref = s * (ref @ T[:3, :3].T + T[:3, 3])
        d, _ = cKDTree(ref).query(means, k=1, workers=-1)
        near = d <= args.max_dist * s
        print(f"farther than {args.max_dist} m from {os.path.basename(args.ref)}: removes {(keep & ~near).sum()} more")
        keep &= near

    print(f"keeping {keep.sum()} of {n} ({100 * keep.mean():.1f}%)")
    if args.dry_run:
        return

    idx = torch.from_numpy(np.where(keep)[0])
    changed = []
    for k, v in pipe.items():
        if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n and ("gauss" in k or k in op_keys + mean_keys):
            pipe[k] = v[idx].clone()
            changed.append(k)
    state.pop("optimizers", None)
    state.pop("schedulers", None)
    step = int(re.search(r"step-(\d+)", src).group(1)) + 1
    state["step"] = step
    out = os.path.join(models, f"step-{step:09d}.ckpt")
    torch.save(state, out)
    open(marker, "w").write(os.path.basename(out) + "\n")
    print("pruned:", ", ".join(k.split(".")[-1] for k in changed))
    print(f"saved {out}, delete it to go back to the original")


if __name__ == "__main__":
    main()
