#!/usr/bin/env python3
# export_splat.py <work_dir> --out <dir> [--slice first:last[:step]] [--model sparse/0] [--camera rgb] [--copy] [--downscale 2]
# one camera of the rig model as a plain colmap dataset (images/ + sparse/0 with PINHOLE) for 3dgs-style trainers.
# images come from <work_dir>/images, not the enhanced copies. the scale stays metric.
import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile


def read_model_txt(folder):
    cameras, images, points = {}, {}, {}
    for line in open(os.path.join(folder, "cameras.txt")):
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        cameras[int(v[0])] = (v[1], int(v[2]), int(v[3]), [float(x) for x in v[4:]])
    lines = iter(open(os.path.join(folder, "images.txt")))
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        p = next(lines, "").split()
        xys = [(float(p[i]), float(p[i + 1])) for i in range(0, len(p), 3)]
        ids = [int(p[i + 2]) for i in range(0, len(p), 3)]
        images[int(v[0])] = dict(q=[float(x) for x in v[1:5]], t=[float(x) for x in v[5:8]],
                                 cam=int(v[8]), name=v[9], xys=xys, ids=ids)
    for line in open(os.path.join(folder, "points3D.txt")):
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        track = [(int(v[i]), int(v[i + 1])) for i in range(8, len(v), 2)]
        points[int(v[0])] = dict(xyz=[float(x) for x in v[1:4]], rgb=[int(x) for x in v[4:7]],
                                 err=float(v[7]), track=track)
    return cameras, images, points


def write_model_bin(folder, cameras, images, points):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "cameras.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for cid, (w, h, params) in cameras.items():
            f.write(struct.pack("<iiQQ", cid, 1, w, h))
            f.write(struct.pack("<4d", *params))
    with open(os.path.join(folder, "images.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for iid, im in images.items():
            f.write(struct.pack("<I4d3dI", iid, *im["q"], *im["t"], im["cam"]))
            f.write(im["name"].encode() + b"\x00")
            f.write(struct.pack("<Q", len(im["xys"])))
            for (x, y), pid in zip(im["xys"], im["ids"]):
                f.write(struct.pack("<ddQ", x, y, pid if pid >= 0 else 2**64 - 1))
    with open(os.path.join(folder, "points3D.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for pid, pt in points.items():
            f.write(struct.pack("<Q3d3BdQ", pid, *pt["xyz"], *pt["rgb"], pt["err"], len(pt["track"])))
            for iid, idx in pt["track"]:
                f.write(struct.pack("<II", iid, idx))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--camera", default="rgb")
    p.add_argument("--slice")
    p.add_argument("--min-views", type=int, default=2)
    p.add_argument("--copy", action="store_true")
    p.add_argument("--downscale", type=int, default=1, help="write images and intrinsics at 1/n resolution")
    args = p.parse_args()

    model = args.model
    if model is None:
        best = os.path.join(args.work_dir, "sparse", "best_model.txt")
        model = open(best).read().strip() if os.path.isfile(best) else os.path.join(args.work_dir, "sparse", "0")
    txt = model
    if not os.path.isfile(os.path.join(model, "images.txt")):
        txt = tempfile.mkdtemp(prefix="export_splat_")
        subprocess.run(["colmap", "model_converter", "--input_path", model, "--output_path", txt,
                        "--output_type", "TXT"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cameras, images, points = read_model_txt(txt)

    frames = sorted(os.listdir(os.path.join(args.work_dir, "images", "infra1")))
    wanted = set(frames)
    if args.slice:
        parts = [int(v) if v else None for v in args.slice.split(":")] + [None]
        wanted = set(frames[parts[0]:parts[1]:parts[2]])

    prefix = args.camera + "/"
    keep = {iid: im for iid, im in images.items()
            if im["name"].startswith(prefix) and im["name"][len(prefix):] in wanted}
    if not keep:
        sys.exit("no registered images of camera " + args.camera + " in that range")
    cam_ids = {im["cam"] for im in keep.values()}
    out_cams = {}
    for cid in cam_ids:
        name, w, h, prm = cameras[cid]
        if name not in ("OPENCV", "PINHOLE") or any(abs(x) > 1e-9 for x in prm[4:]):
            sys.exit(f"camera {cid} is {name} with distortion, undistort first")
        if args.downscale > 1:
            s_ = 1.0 / args.downscale
            fx, fy, cx, cy = prm[:4]
            w, h = int(round(w * s_)), int(round(h * s_))
            prm = [fx * s_, fy * s_, (cx + 0.5) * s_ - 0.5, (cy + 0.5) * s_ - 0.5]
        out_cams[cid] = (w, h, prm[:4])

    out_points = {}
    for pid, pt in points.items():
        track = [(iid, idx) for iid, idx in pt["track"] if iid in keep]
        if len(track) >= args.min_views:
            out_points[pid] = dict(pt, track=track)
    out_images = {}
    for iid, im in sorted(keep.items(), key=lambda kv: kv[1]["name"]):
        ids = [pid if pid in out_points else -1 for pid in im["ids"]]
        out_images[iid] = dict(im, name=im["name"][len(prefix):], ids=ids)

    img_out = os.path.join(args.out, "images")
    mask_out = os.path.join(args.out, "masks")
    os.makedirs(img_out, exist_ok=True)
    mask_src = os.path.join(args.work_dir, "masks", args.camera + "_mask.png")
    if os.path.isfile(mask_src):
        os.makedirs(mask_out, exist_ok=True)
    if args.downscale > 1:
        import cv2
        size = next(iter(out_cams.values()))[:2]
        mask_small = None
        if os.path.isfile(mask_src):
            mask_small = cv2.resize(cv2.imread(mask_src, cv2.IMREAD_GRAYSCALE), size, interpolation=cv2.INTER_NEAREST)
        for im in out_images.values():
            src = os.path.realpath(os.path.join(args.work_dir, "images", args.camera, im["name"]))
            img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            cv2.imwrite(os.path.join(img_out, im["name"]), cv2.resize(img, size, interpolation=cv2.INTER_AREA))
            if mask_small is not None:
                cv2.imwrite(os.path.join(mask_out, im["name"]), mask_small)
        for im in out_images.values():
            im["xys"] = [((x + 0.5) / args.downscale - 0.5, (y + 0.5) / args.downscale - 0.5) for x, y in im["xys"]]
    else:
        for im in out_images.values():
            src = os.path.realpath(os.path.join(args.work_dir, "images", args.camera, im["name"]))
            dst = os.path.join(img_out, im["name"])
            if os.path.lexists(dst):
                os.remove(dst)
            shutil.copy2(src, dst) if args.copy else os.symlink(src, dst)
            if os.path.isfile(mask_src):
                m = os.path.join(mask_out, im["name"])
                if os.path.lexists(m):
                    os.remove(m)
                shutil.copy2(mask_src, m) if args.copy else os.symlink(os.path.realpath(mask_src), m)

    sparse = os.path.join(args.out, "sparse", "0")
    write_model_bin(sparse, out_cams, out_images, out_points)
    link = os.path.join(args.out, "colmap")
    if not os.path.lexists(link):
        os.symlink(".", link)

    names = [im["name"] for im in out_images.values()]
    print(f"{len(out_images)} images ({names[0]} .. {names[-1]}), {len(out_points)} points -> {args.out}")
    for cid, (w, h, prm) in out_cams.items():
        print(f"camera {cid}: PINHOLE {w}x{h} fx {prm[0]:.3f} fy {prm[1]:.3f} cx {prm[2]:.3f} cy {prm[3]:.3f}")


if __name__ == "__main__":
    main()
