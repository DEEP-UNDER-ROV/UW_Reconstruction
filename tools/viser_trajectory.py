#!/usr/bin/env python3
import argparse
import threading
import time
from pathlib import Path

import numpy as np
import viser
from matplotlib import colormaps
from scipy.spatial.transform import Rotation

from plot_trajectory_speed import load_run, gravity_frame, imu_up, make_frame, apply_view_args, load_cloud, crop_to_trajectory, segments_by_gap


def speed_colors(speed, vmax, cmap_name):
    cmap = colormaps[cmap_name]
    return (cmap(np.clip(speed / vmax, 0.0, 1.0))[:, :3] * 255).astype(np.uint8)


def add_lines(server, name, segments, colors, width):
    try:
        return server.scene.add_line_segments(name, segments, colors, thickness=width, thickness_units="screen")
    except TypeError:
        return server.scene.add_line_segments(name, segments, colors, line_width=width)


def add_frustum(server, name, fov, aspect, scale, color, wxyz, position, image=None):
    try:
        return server.scene.add_camera_frustum(name, fov=fov, aspect=aspect, scale=scale, color=color,
                                               wxyz=wxyz, position=position, image=image,
                                               thickness=2.0, thickness_units="screen")
    except TypeError:
        return server.scene.add_camera_frustum(name, fov=fov, aspect=aspect, scale=scale, color=color,
                                               wxyz=wxyz, position=position, image=image)


def load_thumbnail(images_dir, image_name, width):
    if images_dir is None:
        return None
    path = Path(images_dir) / image_name
    if not path.exists():
        return None
    try:
        from PIL import Image
        img = Image.open(path).convert("RGB")
        h = max(1, int(img.height * width / img.width))
        return np.asarray(img.resize((width, h)))
    except Exception:
        return None


class Run:
    def __init__(self, name, folder, cloud_path, args, imu_path=None):
        t, positions, rotations, speed, names = load_run(folder, name)
        xyz = rgb = None
        if cloud_path:
            xyz, rgb = load_cloud(cloud_path, args.max_error, args.min_track, args.max_points)
        if args.raw_axes:
            origin, R = positions.mean(axis=0), np.eye(3)
        else:
            up = imu_up(imu_path, t, rotations) if imu_path else None
            origin, R = make_frame(positions, rotations, up, xyz, args.level, args.pitch, args.roll, args.yaw)

        self.name = name
        self.t = t - t[0]
        self.p = (positions - origin) @ R.T
        self.R_wc = Rotation.from_matrix(R) * rotations
        self.speed = speed
        self.names = names
        self.pieces = segments_by_gap(t, args.gap)

        self.cloud_p, self.cloud_rgb = None, None
        if xyz is not None:
            self.cloud_p, self.cloud_rgb = crop_to_trajectory((xyz - origin) @ R.T, rgb, self.p, args.margin)

        extent = np.ptp(self.p, axis=0).max()
        self.frustum_scale = max(0.05, 0.03 * extent)


def build_scene(server, run, vmax, args, state):
    server.scene.reset()
    server.scene.set_up_direction("+z")

    if run.cloud_p is not None and len(run.cloud_p):
        state["cloud"] = server.scene.add_point_cloud(
            "/cloud", run.cloud_p.astype(np.float32), (run.cloud_rgb * 255).astype(np.uint8),
            point_size=state["point_size"].value, point_shape="circle")
        state["cloud_grey"] = server.scene.add_point_cloud(
            "/cloud_grey", run.cloud_p.astype(np.float32), np.full_like(run.cloud_p, 150, dtype=np.uint8),
            point_size=state["point_size"].value, point_shape="circle")
        state["cloud"].visible = state["cloud_style"].value == "rgb"
        state["cloud_grey"].visible = state["cloud_style"].value == "grey"
    else:
        state["cloud"] = state["cloud_grey"] = None

    colors = speed_colors(run.speed, vmax, args.cmap)
    segments, segment_colors = [], []
    for s, e in run.pieces:
        for k in range(s, e - 1):
            segments.append([run.p[k], run.p[k + 1]])
            segment_colors.append([colors[k], colors[k + 1]])
    state["path"] = add_lines(server, "/path", np.array(segments, dtype=np.float32),
                              np.array(segment_colors, dtype=np.uint8), state["line_width"].value)

    server.scene.add_icosphere("/start", radius=run.frustum_scale * 0.4, color=(255, 255, 255), position=run.p[0])
    server.scene.add_label("/start/label", "start", position=(0, 0, run.frustum_scale * 0.6))
    server.scene.add_icosphere("/end", radius=run.frustum_scale * 0.4, color=(30, 30, 30), position=run.p[-1])
    server.scene.add_label("/end/label", "end", position=(0, 0, run.frustum_scale * 0.6))

    draw_frustums(server, run, colors, args, state)
    state["current"] = None
    update_current(server, run, colors, args, state)


def draw_frustums(server, run, colors, args, state):
    for handle in state.get("frustums", []):
        handle.remove()
    state["frustums"] = []
    if not state["show_frustums"].value:
        return
    step = max(1, int(state["frustum_every"].value))
    for k in range(0, len(run.t), step):
        wxyz = run.R_wc[k].as_quat()[[3, 0, 1, 2]]
        image = load_thumbnail(args.images, run.names[k], 96) if state["show_images"].value else None
        handle = add_frustum(server, f"/frustums/{k}", np.radians(args.fov), args.aspect, run.frustum_scale,
                             tuple(int(c) for c in colors[k]), wxyz, run.p[k], image)
        state["frustums"].append(handle)


def update_current(server, run, colors, args, state):
    k = int(state["time"].value)
    k = min(max(k, 0), len(run.t) - 1)
    wxyz = run.R_wc[k].as_quat()[[3, 0, 1, 2]]
    image = load_thumbnail(args.images, run.names[k], 320)
    state["current"] = add_frustum(server, "/current", np.radians(args.fov), args.aspect, run.frustum_scale * 2.5,
                                   (255, 60, 60), wxyz, run.p[k], image)
    state["info"].content = (
        f"**Frame** `{run.names[k]}`  \n"
        f"**Time** {run.t[k]:.1f} of {run.t[-1]:.0f} s"
        + (f" (next pose in {run.t[k + 1] - run.t[k]:.0f} s, tracking lost)" if k + 1 < len(run.t)
           and run.t[k + 1] - run.t[k] > 3 * np.median(np.diff(run.t)) else "") + "  \n"
        f"**Speed** {run.speed[k]:.2f} {args.unit}/s  \n"
        f"**Height** {run.p[k, 2]:.2f} {args.unit}"
    )


def main():
    parser = argparse.ArgumentParser(description="Interactive web viewer: camera path coloured by speed + reconstruction")
    parser.add_argument("names", nargs="+", help="run names, e.g. shipwreck harbour")
    parser.add_argument("--dir", default="plots/trajectory", help="folder with *_traj_tum.txt and *_velocity.csv")
    parser.add_argument("--cloud", action="append", default=[], help="NAME=PATH (sparse folder or .ply)")
    parser.add_argument("--imu", action="append", default=[], help="NAME=PATH to IMU csv (or folder) for gravity")
    parser.add_argument("--pitch", type=float, default=0.0, help="extra tilt about the side (y) axis, degrees")
    parser.add_argument("--roll", type=float, default=0.0, help="extra tilt about the long (x) axis, degrees")
    parser.add_argument("--yaw", type=float, default=0.0, help="extra turn about the vertical axis, degrees")
    parser.add_argument("--view", default=None, help="view .json from view_editor.py")
    parser.add_argument("--level", choices=("gravity", "wreck", "plane"), default="gravity")
    parser.add_argument("--images", default=None, help="image root so frustums show the actual frame")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--share", action="store_true", help="also print a public share URL")
    parser.add_argument("--vmax", type=float, default=0.0)
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--unit", default="m")
    parser.add_argument("--gap", type=float, default=3.0)
    parser.add_argument("--raw-axes", action="store_true")
    parser.add_argument("--max-points", type=int, default=2000000)
    parser.add_argument("--max-error", type=float, default=2.0)
    parser.add_argument("--min-track", type=int, default=3)
    parser.add_argument("--margin", type=float, default=0.0, help="crop cloud to path box + this many m; 0 = keep all")
    parser.add_argument("--cloud-style", choices=("grey", "rgb"), default="rgb", help="initial cloud colour")
    parser.add_argument("--fov", type=float, default=87.0, help="horizontal FoV of the frustum glyphs [deg]")
    parser.add_argument("--aspect", type=float, default=16 / 9)
    parser.add_argument("--point-size", type=float, default=0.01)
    args = parser.parse_args()
    view = apply_view_args(args)

    clouds = dict(item.split("=", 1) for item in args.cloud)
    imus = dict(item.split("=", 1) for item in args.imu)
    runs = {n: Run(n, args.dir, clouds.get(n), args, imus.get(n)) for n in args.names}
    vmax = args.vmax or float(np.percentile(np.concatenate([r.speed for r in runs.values()]), 98))

    server = viser.ViserServer(port=args.port)
    state = {}

    with server.gui.add_folder("Dataset"):
        state["run"] = server.gui.add_dropdown("run", tuple(runs.keys()), initial_value=args.names[0])
        server.gui.add_markdown(f"Path colour shows speed, from 0 (purple) to {vmax:.2f} {args.unit}/s (yellow).")
    with server.gui.add_folder("Playback"):
        first = runs[args.names[0]]
        state["time"] = server.gui.add_slider("frame", min=0, max=len(first.t) - 1, step=1, initial_value=0)
        state["playing"] = server.gui.add_checkbox("play", initial_value=False)
        state["speed"] = server.gui.add_dropdown("play speed", ("1x real time", "2x", "5x", "10x", "30x"),
                                                 initial_value="1x real time")
        state["info"] = server.gui.add_markdown("")
    with server.gui.add_folder("Display"):
        state["cloud_style"] = server.gui.add_dropdown("cloud colour", ("grey", "rgb"), initial_value=args.cloud_style)
        state["point_size"] = server.gui.add_slider("point size", min=0.002, max=0.1, step=0.002, initial_value=args.point_size)
        state["line_width"] = server.gui.add_slider("path width [px]", min=1, max=12, step=1, initial_value=4)
        state["show_frustums"] = server.gui.add_checkbox("camera frustums", initial_value=False)
        state["frustum_every"] = server.gui.add_slider("frustum every N", min=1, max=100, step=1, initial_value=20)
        state["show_images"] = server.gui.add_checkbox("images in frustums", initial_value=False,
                                                       disabled=args.images is None)

    def current_run():
        return runs[state["run"].value]

    def rebuild(_=None):
        run = current_run()
        state["time"].max = len(run.t) - 1
        state["time"].value = min(state["time"].value, len(run.t) - 1)
        build_scene(server, run, vmax, args, state)

    def on_time(_):
        run = current_run()
        update_current(server, run, speed_colors(run.speed, vmax, args.cmap), args, state)

    def on_frustums(_):
        run = current_run()
        draw_frustums(server, run, speed_colors(run.speed, vmax, args.cmap), args, state)

    def on_cloud_style(_):
        if state.get("cloud") is not None:
            state["cloud"].visible = state["cloud_style"].value == "rgb"
            state["cloud_grey"].visible = state["cloud_style"].value == "grey"

    def on_point_size(_):
        for key in ("cloud", "cloud_grey"):
            if state.get(key) is not None:
                state[key].point_size = state["point_size"].value

    state["run"].on_update(rebuild)
    state["time"].on_update(on_time)
    state["line_width"].on_update(rebuild)
    state["show_frustums"].on_update(on_frustums)
    state["frustum_every"].on_update(on_frustums)
    state["show_images"].on_update(on_frustums)
    state["cloud_style"].on_update(on_cloud_style)
    state["point_size"].on_update(on_point_size)

    rebuild()

    if args.share:
        url = server.request_share_url()
        print(f"public share URL: {url}")
    print(f"open http://localhost:{server.get_port()} (Ctrl+C to stop)")

    def player():
        anchor = None
        while True:
            if not state["playing"].value:
                anchor = None
                time.sleep(0.05)
                continue
            run = current_run()
            speed = float(state["speed"].value.split("x")[0])
            k = int(state["time"].value)
            if anchor is None or anchor[2] != speed or anchor[3] is not run:
                anchor = (time.monotonic(), run.t[k], speed, run)
            now = anchor[1] + (time.monotonic() - anchor[0]) * speed
            if now > run.t[-1]:
                now = 0.0
                anchor = (time.monotonic(), 0.0, speed, run)
            target = int(np.searchsorted(run.t, now, side="right") - 1)
            if target != k:
                state["time"].value = max(target, 0)
            time.sleep(0.03)

    threading.Thread(target=player, daemon=True).start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
