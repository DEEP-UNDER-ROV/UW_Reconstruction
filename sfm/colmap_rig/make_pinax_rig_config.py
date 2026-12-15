#!/usr/bin/env python3
import argparse
import json
import os

import numpy as np
import yaml


def load(path):
    with open(path) as f:
        text = f.read()
    return yaml.safe_load(text.split("---", 1)[1])


def wxyz(R):
    w = np.sqrt(max(0.0, 1.0 + np.trace(R))) / 2.0
    q = np.array([w,
                  np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2]),
                  np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0]),
                  np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])])
    return (q / np.linalg.norm(q)).tolist()


class Virtual:
    # virtual centre sits d0_offset along the port normal, then gets rotated by the rectification
    def __init__(self, cfg):
        h, v = cfg["housing_parameters"], cfg["virtual_parameters"]
        normal = np.array([h["nx"], h["ny"], h["nz"]], float)
        if normal[2] < 0:
            normal = -normal
        self.centre = h["d0_offset"] * normal / np.linalg.norm(normal)
        self.R = np.array(cfg["rectification_matrix"]["data"], float).reshape(3, 3)
        self.params = [v["fx"], v["fy"], v["cx"], v["cy"], 0.0, 0.0, 0.0, 0.0]


def virtual_from_virtual(a, b, R_ba, t_ba):
    # p_b = R_ba p_a + t_ba for the real cameras -> same for their virtual cameras
    R = b.R @ R_ba @ a.R.T
    t = b.R @ (R_ba @ a.centre + t_ba - b.centre)
    return R, t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pinax-dir", required=True)
    p.add_argument("--mode", choices=["stereo", "tri"], default="tri")
    p.add_argument("--baseline", type=float, default=0.0949935540556908)
    p.add_argument("--color-extrinsic", required=False)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    infra1 = Virtual(load(os.path.join(args.pinax_dir, "infra1_config.yaml")))
    infra2 = Virtual(load(os.path.join(args.pinax_dir, "infra2_config.yaml")))
    cameras = [{"image_prefix": "infra1/", "ref_sensor": True, "camera_model_name": "OPENCV",
                "camera_params": infra1.params}]

    R, t = virtual_from_virtual(infra1, infra2, np.eye(3), np.array([-args.baseline, 0.0, 0.0]))
    cameras.append({"image_prefix": "infra2/", "camera_model_name": "OPENCV", "camera_params": infra2.params,
                    "cam_from_rig_rotation": wxyz(R), "cam_from_rig_translation": t.tolist()})
    print(f"virtual infra2: t = {np.round(t * 1000, 3)} mm, baseline {np.linalg.norm(t) * 1000:.2f} mm")

    if args.mode == "tri":
        if not args.color_extrinsic:
            raise SystemExit("tri needs --color-extrinsic (factory T_color_infra1)")
        color = Virtual(load(os.path.join(args.pinax_dir, "color_config.yaml")))
        T = np.loadtxt(args.color_extrinsic).reshape(4, 4)
        R, t = virtual_from_virtual(infra1, color, T[:3, :3], T[:3, 3])
        cameras.append({"image_prefix": "rgb/", "camera_model_name": "OPENCV", "camera_params": color.params,
                        "cam_from_rig_rotation": wxyz(R), "cam_from_rig_translation": t.tolist()})
        print(f"virtual colour: t = {np.round(t * 1000, 3)} mm (factory {np.round(T[:3, 3] * 1000, 3)})")

    with open(args.output, "w") as f:
        json.dump([{"cameras": cameras}], f, indent=2)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
