#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import numpy as np
import viser
from matplotlib import colormaps
from scipy.spatial.transform import Rotation

from plot_trajectory_speed import (load_run, imu_up, make_frame, extra_rotation, load_cloud,
                                   crop_to_trajectory, segments_by_gap)


def orbit_eye(target, distance, azim_deg, elev_deg):
    az, el = np.radians(azim_deg), np.radians(elev_deg)
    return target + distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def look_rotation(eye, target):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return Rotation.from_matrix(np.stack([right, down, forward], axis=1)).as_quat()[[3, 0, 1, 2]]


def main():
    parser = argparse.ArgumentParser(description="Set levelling, orbit centre and orbit path by eye; saves a view .json")
    parser.add_argument("name")
    parser.add_argument("--dir", default="plots/trajectory")
    parser.add_argument("--cloud", required=True, help="sparse folder or .ply")
    parser.add_argument("--imu", default=None)
    parser.add_argument("--level", choices=("gravity", "wreck", "plane"), default="gravity")
    parser.add_argument("--view", default=None, help="existing view .json to start from")
    parser.add_argument("--save", default=None, help="output .json (default: <dir>/<name>_view.json)")
    parser.add_argument("--max-points", type=int, default=1500000)
    parser.add_argument("--max-error", type=float, default=2.0)
    parser.add_argument("--min-track", type=int, default=3)
    parser.add_argument("--margin", type=float, default=0.0, help="crop cloud to path box + this many m; 0 = keep all")
    parser.add_argument("--gap", type=float, default=3.0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--fov", type=float, default=35.0)
    args = parser.parse_args()

    start = {}
    if args.view:
        with open(args.view) as f:
            start = json.load(f)
        args.level = start.get("level", args.level)

    t, positions, rotations, speed, _ = load_run(args.dir, args.name)
    up = imu_up(args.imu, t, rotations) if args.imu else None
    xyz, rgb = load_cloud(args.cloud, args.max_error, args.min_track, args.max_points)
    origin, R_base = make_frame(positions, rotations, up, xyz, args.level)
    p_base = (positions - origin) @ R_base.T
    cloud_base, cloud_rgb = crop_to_trajectory((xyz - origin) @ R_base.T, rgb, p_base, args.margin)
    print(f"{len(cloud_base)} cloud points")

    everything = np.vstack([p_base, cloud_base])
    lo, hi = everything.min(axis=0), everything.max(axis=0)
    radius = 0.5 * np.linalg.norm(hi - lo)
    default_distance = radius / np.tan(np.radians(args.fov) / 2) * 1.25

    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")

    world = server.scene.add_frame("/world", show_axes=False)
    server.scene.add_point_cloud("/world/cloud", cloud_base.astype(np.float32),
                                 (cloud_rgb * 255).astype(np.uint8), point_size=0.01, point_shape="circle")
    vmax = float(np.percentile(speed, 98))
    colors = (colormaps["viridis"](np.clip(speed / vmax, 0, 1))[:, :3] * 255).astype(np.uint8)
    segs, cols = [], []
    for s, e in segments_by_gap(t, args.gap):
        for k in range(s, e - 1):
            segs.append([p_base[k], p_base[k + 1]])
            cols.append([colors[k], colors[k + 1]])
    server.scene.add_line_segments("/world/path", np.array(segs, np.float32), np.array(cols, np.uint8),
                                   thickness=3.0, thickness_units="screen")

    grid_size = float(np.ceil(np.ptp(everything[:, :2], axis=0).max() * 1.4))
    grid = server.scene.add_grid("/grid", width=grid_size, height=grid_size, plane="xy",
                                 cell_size=1.0, section_size=5.0)
    server.scene.add_frame("/axes", axes_length=1.0, axes_radius=0.02)
    target_marker = server.scene.add_icosphere("/target", radius=0.08 * max(radius / 5, 0.2), color=(255, 140, 0))

    gui = {}
    with server.gui.add_folder("1. Level the scene"):
        server.gui.add_markdown("Turn the wreck until it sits flat on the grid. "
                                "Yaw sets which way it faces.")
        gui["pitch"] = server.gui.add_slider("pitch (front/back)", -90.0, 90.0, 0.1, start.get("pitch", 0.0))
        gui["roll"] = server.gui.add_slider("roll (side to side)", -90.0, 90.0, 0.1, start.get("roll", 0.0))
        gui["yaw"] = server.gui.add_slider("yaw (heading)", -180.0, 180.0, 0.5, start.get("yaw", 0.0))
        gui["grid_z"] = server.gui.add_slider("grid height", float(lo[2] - 1), float(hi[2] + 1), 0.05,
                                              float(lo[2]))
    with server.gui.add_folder("2. Orbit centre (offset)"):
        target0 = start.get("target", [0.0, 0.0, 0.0])
        gui["tx"] = server.gui.add_slider("x", float(lo[0] - 2), float(hi[0] + 2), 0.05, float(target0[0]))
        gui["ty"] = server.gui.add_slider("y", float(lo[1] - 2), float(hi[1] + 2), 0.05, float(target0[1]))
        gui["tz"] = server.gui.add_slider("z", float(lo[2] - 2), float(hi[2] + 2), 0.05, float(target0[2]))
    with server.gui.add_folder("3. Orbit"):
        gui["azim"] = server.gui.add_slider("start angle (azim)", -180.0, 180.0, 1.0, start.get("azim", -60.0))
        gui["elev"] = server.gui.add_slider("height angle (elev)", -10.0, 89.0, 1.0, start.get("elev", 25.0))
        gui["rotate"] = server.gui.add_slider("turn over video (- = clockwise)", -360.0, 360.0, 5.0,
                                              start.get("rotate", -120.0))
        gui["distance"] = server.gui.add_slider("distance", float(radius * 0.3), float(default_distance * 3), 0.05,
                                                float(start.get("distance", default_distance)))
        gui["show_orbit"] = server.gui.add_checkbox("show orbit path", True)
    with server.gui.add_folder("4. Preview and save"):
        gui["preview"] = server.gui.add_slider("preview position along orbit", 0.0, 1.0, 0.01, 0.0)
        look_btn = server.gui.add_button("Look through video camera")
        grab_btn = server.gui.add_button("Use my current view as orbit start")
        save_btn = server.gui.add_button("Save view")
        status = server.gui.add_markdown("")

    save_path = Path(args.save) if args.save else Path(args.dir) / f"{args.name}_view.json"
    handles = {}

    def target():
        return np.array([gui["tx"].value, gui["ty"].value, gui["tz"].value])

    def preview_pose(s):
        tgt = target()
        az = gui["azim"].value + gui["rotate"].value * s
        eye = orbit_eye(tgt, gui["distance"].value, az, gui["elev"].value)
        return eye, tgt

    def redraw(_=None):
        extra = extra_rotation(gui["yaw"].value, gui["pitch"].value, gui["roll"].value)
        world.wxyz = Rotation.from_matrix(extra.T).as_quat()[[3, 0, 1, 2]]
        grid.position = (0.0, 0.0, gui["grid_z"].value)
        tgt = target()
        target_marker.position = tgt

        for key in ("orbit", "start", "end", "now"):
            if key in handles:
                handles[key].remove()
                del handles[key]
        if gui["show_orbit"].value:
            steps = np.linspace(0, 1, 121)
            eyes = np.array([preview_pose(s)[0] for s in steps])
            seg = np.stack([eyes[:-1], eyes[1:]], axis=1).astype(np.float32)
            handles["orbit"] = server.scene.add_line_segments(
                "/orbit", seg, np.full((len(seg), 2, 3), (255, 140, 0), np.uint8),
                thickness=2.0, thickness_units="screen")
            frustum_scale = max(0.15, gui["distance"].value * 0.05)
            for key, s, color in (("start", 0.0, (40, 170, 40)), ("end", 1.0, (200, 40, 40)),
                                  ("now", gui["preview"].value, (255, 140, 0))):
                eye, tg = preview_pose(s)
                handles[key] = server.scene.add_camera_frustum(
                    f"/cam_{key}", fov=np.radians(args.fov), aspect=16 / 9, scale=frustum_scale,
                    color=color, wxyz=look_rotation(eye, tg), position=eye,
                    thickness=2.0, thickness_units="screen")

    def look_through(_=None):
        eye, tgt = preview_pose(gui["preview"].value)
        for client in server.get_clients().values():
            client.camera.fov = np.radians(args.fov)
            client.camera.up_direction = (0.0, 0.0, 1.0)
            client.camera.position = eye
            client.camera.look_at = tgt
        status.content = "Showing the video camera view. Drag the preview slider, then press again."

    def grab_view(_=None):
        clients = list(server.get_clients().values())
        if not clients:
            return
        cam = clients[0].camera
        eye = np.array(cam.position)
        tgt = np.array(cam.look_at)
        offset = eye - tgt
        dist = float(np.linalg.norm(offset))
        gui["tx"].value, gui["ty"].value, gui["tz"].value = (float(v) for v in tgt)
        gui["distance"].value = float(np.clip(dist, gui["distance"].min, gui["distance"].max))
        gui["elev"].value = float(np.clip(np.degrees(np.arcsin(offset[2] / dist)), -10, 89))
        gui["azim"].value = float(np.degrees(np.arctan2(offset[1], offset[0])))
        gui["preview"].value = 0.0
        status.content = "Orbit start set from your view."
        redraw()

    def save(_=None):
        view = {
            "level": args.level,
            "pitch": round(gui["pitch"].value, 2), "roll": round(gui["roll"].value, 2),
            "yaw": round(gui["yaw"].value, 2),
            "target": [round(float(v), 4) for v in target()],
            "distance": round(gui["distance"].value, 4),
            "azim": round(gui["azim"].value, 2), "elev": round(gui["elev"].value, 2),
            "rotate": round(gui["rotate"].value, 2), "fov": args.fov,
        }
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(view, indent=2) + "\n")
        status.content = f"Saved `{save_path}`"
        print(f"saved {save_path}: {view}")

    for key in ("pitch", "roll", "yaw", "grid_z", "tx", "ty", "tz", "azim", "elev", "rotate", "distance",
                "show_orbit", "preview"):
        gui[key].on_update(redraw)
    gui["preview"].on_update(lambda _: look_through() if status.content.startswith("Showing") else None)
    look_btn.on_click(look_through)
    grab_btn.on_click(grab_view)
    save_btn.on_click(save)

    redraw()
    print(f"open http://localhost:{server.get_port()}  (Ctrl+C to stop); saves to {save_path}")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
