#!/usr/bin/env python3
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

RIG_NAMES = {"infra1": "infra1", "infra2": "infra2", "color": "rgb", "rgb": "rgb"}
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def key_value(text):
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"expected camera=value, got '{text}'")
    key, value = text.split("=", 1)
    if key not in RIG_NAMES:
        raise argparse.ArgumentTypeError(f"unknown camera '{key}', use infra1, infra2 or color")
    return key, value


def pick(arrays, wanted, hints):
    if wanted:
        if wanted not in arrays:
            raise SystemExit(f"key '{wanted}' not found, available: {sorted(arrays)}")
        return wanted
    for name in arrays:
        if any(h in name.lower() for h in hints):
            return name
    return None


def read_filestorage(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise SystemExit(f"cannot open {path}")
    arrays = {}
    for name in fs.root().keys():
        node = fs.getNode(name)
        if not node.isMap():
            continue
        mat = node.mat()
        if mat is not None and mat.ndim >= 2 and min(mat.shape[:2]) > 8:
            arrays[name] = mat
    fs.release()
    return arrays


def load_lut(path, key_x, key_y):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arrays = {"map": np.load(path)}
    elif ext == ".npz":
        arrays = dict(np.load(path))
    else:
        arrays = read_filestorage(path)
    if not arrays:
        raise SystemExit(f"no map found in {path}")

    if len(arrays) == 1 and not key_x:
        only = next(iter(arrays.values()))
        if only.ndim == 3 and only.shape[2] == 2:
            return only[..., 0].astype(np.float32), only[..., 1].astype(np.float32), None
        if only.ndim == 3 and only.shape[0] == 2:
            return only[0].astype(np.float32), only[1].astype(np.float32), None
        raise SystemExit(f"{path}: single array of shape {only.shape} is not an x/y map pair")

    lut_mask = arrays.pop("mask", None)
    name_x = pick(arrays, key_x, ("mapx", "map_x", "map1", "x"))
    name_y = pick(arrays, key_y, ("mapy", "map_y", "map2", "y"))
    if not name_x or not name_y or name_x == name_y:
        raise SystemExit(f"{path}: cannot tell which maps are x and y, pass --map-x-key/--map-y-key. "
                         f"Available: {sorted(arrays)}")
    map_x, map_y = arrays[name_x], arrays[name_y]
    # convertMaps output
    if map_x.dtype == np.int16 and map_x.ndim == 3:
        return map_x, map_y, lut_mask
    return map_x.astype(np.float32), map_y.astype(np.float32), lut_mask


def valid_mask(map_x, map_y, source_size, erode):
    width, height = source_size
    white = np.full((height, width), 255, np.uint8)
    mask = cv2.remap(white, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if erode > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode + 1, 2 * erode + 1))
        mask = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask


def list_frames(folder):
    return {f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS)}


def check_lut(camera, map_x, map_y, source_size):
    width, height = source_size
    if map_x.dtype == np.int16:
        map_x, map_y = map_x[..., 0].astype(np.float32), map_x[..., 1].astype(np.float32)
    inside = (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)
    coverage = float(inside.mean())
    print(f"{camera}: output {map_x.shape[1]}x{map_x.shape[0]}, source {width}x{height}, "
          f"valid {coverage * 100:.1f}%")
    if map_x.max() > 1.5 * width or map_y.max() > 1.5 * height or coverage < 0.5:
        raise SystemExit(f"{camera}: this LUT does not fit a {width}x{height} image, "
                         f"it was probably built for another resolution or topic")


def write_rig_config(path, cameras, intrinsics, baseline, infra2_extrinsic, color_extrinsic):
    def pose(T):
        R, t = T[:3, :3], T[:3, 3]
        w = np.sqrt(max(0.0, 1.0 + np.trace(R))) / 2.0
        q = np.array([w,
                      np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2]),
                      np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0]),
                      np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])])
        return (q / np.linalg.norm(q)).tolist(), t.tolist()

    entries = []
    for camera in cameras:
        entry = {"image_prefix": RIG_NAMES[camera] + "/", "camera_model_name": "OPENCV",
                 "camera_params": intrinsics[camera] + [0.0, 0.0, 0.0, 0.0]}
        if camera == "infra1":
            entry["ref_sensor"] = True
        else:
            if camera == "infra2":
                T = np.eye(4)
                if infra2_extrinsic:
                    T = np.loadtxt(infra2_extrinsic).reshape(4, 4)
                else:
                    T[0, 3] = -abs(baseline)
            else:
                T = np.loadtxt(color_extrinsic).reshape(4, 4)
            entry["cam_from_rig_rotation"], entry["cam_from_rig_translation"] = pose(T)
        entries.append(entry)
    with open(path, "w") as f:
        json.dump([{"cameras": entries}], f, indent=2)
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--lut", type=key_value, action="append", required=True, metavar="CAMERA=FILE")
    p.add_argument("--folder", type=key_value, action="append", default=[], metavar="CAMERA=DIR")
    p.add_argument("--map-x-key")
    p.add_argument("--map-y-key")
    p.add_argument("--interpolation", choices=["linear", "cubic", "lanczos"], default="linear")
    p.add_argument("--mask-erode", type=int, default=3)
    p.add_argument("--no-masks", action="store_true")
    p.add_argument("--clahe-infra", type=float, default=0.0)
    p.add_argument("--slice", default="")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--intrinsics", type=key_value, action="append", default=[], metavar="CAMERA=fx,fy,cx,cy")
    p.add_argument("--baseline", type=float)
    p.add_argument("--infra2-extrinsic")
    p.add_argument("--color-extrinsic")
    args = p.parse_args()

    luts = dict(args.lut)
    folders = {c: c for c in luts}
    folders.update(dict(args.folder))
    cameras = [c for c in ("infra1", "infra2", "color", "rgb") if c in luts]
    if "infra1" not in cameras or "infra2" not in cameras:
        raise SystemExit("need a LUT for both infra1 and infra2")

    interpolation = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC,
                     "lanczos": cv2.INTER_LANCZOS4}[args.interpolation]

    frames = None
    for camera in cameras:
        folder = os.path.join(args.dataset, folders[camera])
        if not os.path.isdir(folder):
            raise SystemExit(f"missing folder {folder}")
        names = list_frames(folder)
        print(f"{camera}: {len(names)} images")
        frames = names if frames is None else frames & names
    frames = sorted(frames)
    if args.slice:
        a, b = (int(v) if v else None for v in args.slice.split(":"))
        frames = frames[a:b]
        print(f"slice {args.slice}: {len(frames)} frames")
    if not frames:
        raise SystemExit("no frame name is shared by all cameras")
    print(f"{len(frames)} frames present in every camera")

    for camera in cameras:
        src_dir = os.path.join(args.dataset, folders[camera])
        rig_name = RIG_NAMES[camera]
        dst_dir = os.path.join(args.output, "images", rig_name)
        os.makedirs(dst_dir, exist_ok=True)

        map_x, map_y, lut_mask = load_lut(luts[camera], args.map_x_key, args.map_y_key)
        first = cv2.imread(os.path.join(src_dir, frames[0]), cv2.IMREAD_UNCHANGED)
        if first is None:
            raise SystemExit(f"cannot read {os.path.join(src_dir, frames[0])}")
        source_size = (first.shape[1], first.shape[0])
        check_lut(camera, map_x, map_y, source_size)

        empty = valid_mask(map_x, map_y, source_size, 0) == 0
        if not args.no_masks:
            mask = valid_mask(map_x, map_y, source_size, args.mask_erode)
            if lut_mask is not None and lut_mask.shape[:2] == mask.shape:
                mask[lut_mask == 0] = 0
            mask_dir = os.path.join(args.output, "masks", rig_name)
            os.makedirs(mask_dir, exist_ok=True)
            camera_mask = os.path.join(args.output, "masks", f"{rig_name}_mask.png")
            cv2.imwrite(camera_mask, mask)
            for name in frames:
                link = os.path.join(mask_dir, name + ".png")
                if os.path.lexists(link):
                    os.remove(link)
                os.symlink(os.path.relpath(camera_mask, mask_dir), link)

        def remap_one(name):
            image = cv2.imread(os.path.join(src_dir, name), cv2.IMREAD_UNCHANGED)
            if image is None or (image.shape[1], image.shape[0]) != source_size:
                return name
            out = cv2.remap(image, map_x, map_y, interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if args.clahe_infra > 0 and camera.startswith("infra") and out.ndim == 2:
                out = cv2.createCLAHE(clipLimit=args.clahe_infra, tileGridSize=(8, 8)).apply(out)
                out[empty] = 0
            cv2.imwrite(os.path.join(dst_dir, name), out)
            return None

        with ThreadPoolExecutor(args.workers) as pool:
            failed = [n for n in pool.map(remap_one, frames) if n]
        if failed:
            raise SystemExit(f"{camera}: {len(failed)} images unreadable or of a different size, "
                             f"first: {failed[0]}")
        print(f"{camera}: wrote {len(frames)} images to {dst_dir}")

    if args.intrinsics:
        intrinsics = {c: [float(v) for v in s.split(",")] for c, s in args.intrinsics}
        missing = [c for c in cameras if c not in intrinsics]
        if missing or any(len(v) != 4 for v in intrinsics.values()):
            raise SystemExit(f"--intrinsics needs fx,fy,cx,cy for every camera, missing: {missing}")
        if args.baseline is None and not args.infra2_extrinsic:
            raise SystemExit("rig_config needs --baseline or --infra2-extrinsic")
        if any(c in cameras for c in ("color", "rgb")) and not args.color_extrinsic:
            raise SystemExit("rig_config needs --color-extrinsic for the colour camera")
        write_rig_config(os.path.join(args.output, "rig_config.json"), cameras, intrinsics,
                         args.baseline, args.infra2_extrinsic, args.color_extrinsic)
    else:
        print("no --intrinsics given, rig_config.json not written")


if __name__ == "__main__":
    sys.exit(main())
