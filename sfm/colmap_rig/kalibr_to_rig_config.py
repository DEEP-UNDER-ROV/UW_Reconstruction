#!/usr/bin/env python3
import argparse
import json

import numpy as np
import yaml


def rotation_to_wxyz(R):
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0
    y = np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0
    z = np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return (q / np.linalg.norm(q)).tolist()


def opencv_params(cam, focal_scale):
    if cam["camera_model"] != "pinhole" or cam["distortion_model"] != "radtan":
        raise SystemExit(f"only pinhole-radtan is handled, got {cam['camera_model']}-{cam['distortion_model']}")
    fx, fy, cx, cy = (float(v) for v in cam["intrinsics"])
    if focal_scale != 1.0:
        # air distortion is useless behind the port
        return [fx * focal_scale, fy * focal_scale, cx, cy, 0.0, 0.0, 0.0, 0.0]
    return [fx, fy, cx, cy] + [float(v) for v in cam["distortion_coeffs"]]


def entry(prefix, cam, focal_scale, T_cam_rig=None):
    e = {"image_prefix": prefix, "camera_model_name": "OPENCV", "camera_params": opencv_params(cam, focal_scale)}
    if T_cam_rig is None:
        e["ref_sensor"] = True
    else:
        e["cam_from_rig_rotation"] = rotation_to_wxyz(T_cam_rig[:3, :3])
        e["cam_from_rig_translation"] = T_cam_rig[:3, 3].tolist()
    return e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infra", required=True, help="Kalibr camchain with cam0=infra1, cam1=infra2")
    p.add_argument("--color", help="Kalibr camchain of the colour camera (intrinsics)")
    p.add_argument("--color-extrinsic", help="text file, 4x4 T_color_infra1 in metres")
    p.add_argument("--focal-scale", type=float, default=1.0,
                   help="1.333 turns an in-air calibration into an initial guess for a flat port in water")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    infra = yaml.safe_load(open(args.infra))
    T_infra2_infra1 = np.array(infra["cam1"]["T_cn_cnm1"], dtype=float)
    cameras = [entry("infra1/", infra["cam0"], args.focal_scale), entry("infra2/", infra["cam1"], args.focal_scale, T_infra2_infra1)]
    print(f"baseline: {np.linalg.norm(T_infra2_infra1[:3, 3]) * 1000:.2f} mm")

    if args.color:
        if not args.color_extrinsic:
            raise SystemExit("tristereo needs --color-extrinsic (T_color_infra1), the colour camchain alone has no pose")
        color = yaml.safe_load(open(args.color))
        T_color_infra1 = np.loadtxt(args.color_extrinsic).reshape(4, 4)
        cameras.append(entry("rgb/", color["cam0"], args.focal_scale, T_color_infra1))

    json.dump([{"cameras": cameras}], open(args.output, "w"), indent=2)
    print(f"wrote {args.output} with {len(cameras)} cameras")


if __name__ == "__main__":
    main()
