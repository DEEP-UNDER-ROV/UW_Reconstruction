#!/usr/bin/env python3
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial.transform import Rotation

from plot_trajectory_speed import load_run, gravity_frame, imu_up, make_frame, apply_view_args, pretty_name, load_cloud, crop_to_trajectory, segments_by_gap


def load_image(images_dir, name):
    if images_dir is None:
        return None
    from PIL import Image
    for root in ([images_dir] if isinstance(images_dir, str) else images_dir):
        path = Path(root) / name
        if path.exists():
            img = Image.open(path).convert("RGB")
            img.thumbnail((480, 480))
            return np.asarray(img)
    return None


def load_all_frames(frames_csv, camera):
    import csv as _csv
    stamps, files = [], []
    with open(frames_csv) as f:
        for row in _csv.DictReader(f):
            name = row.get("file") or row.get("image") or ""
            if camera and camera not in name:
                continue
            stamp = float(row.get("stamp_sec") or row.get("stamp") or row.get("time"))
            stamps.append(stamp * 1e-9 if stamp > 1e14 else stamp)
            files.append(name)
    order = np.argsort(stamps)
    return np.array(stamps)[order], [files[i] for i in order]


def main():
    parser = argparse.ArgumentParser(description="Animated video: camera moving around the reconstruction, coloured by speed")
    parser.add_argument("name", help="run name, e.g. shipwreck")
    parser.add_argument("--dir", default="plots/trajectory")
    parser.add_argument("--cloud", default=None, help="sparse folder (points3D.bin) or .ply")
    parser.add_argument("--title", default=None)
    parser.add_argument("--pitch", type=float, default=0.0, help="extra tilt about the side (y) axis, degrees")
    parser.add_argument("--roll", type=float, default=0.0, help="extra tilt about the long (x) axis, degrees")
    parser.add_argument("--yaw", type=float, default=0.0, help="extra turn about the vertical axis, degrees")
    parser.add_argument("--view", default=None, help="view .json from view_editor.py")
    parser.add_argument("--level", choices=("gravity", "wreck", "plane"), default="gravity",
                        help="wreck: make the cloud's long axis horizontal; plane: make its best-fit plane horizontal")
    parser.add_argument("--imu", default=None, help="IMU csv (or folder) for gravity-aligned 'up'")
    parser.add_argument("--frames", default=None,
                        help="frames.csv of the raw recording: show the real camera image at each moment, "
                             "including frames COLMAP did not register")
    parser.add_argument("--raw-images", action="append", default=[],
                        help="image root(s) for --frames, tried in order, e.g. the pinax_clahe images folder; "
                             "the folder of frames.csv is always the last fallback")
    parser.add_argument("--camera", default="infra1", help="which camera to show from --frames")
    parser.add_argument("--images", default=None, help="image root, shows the current frame in a side panel")
    parser.add_argument("--out", default=None, help="output .mp4 or .gif (default: <dir>/<name>_animation.mp4)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed: 1 = real time, 10 = ten times faster than the dive")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="optional: force the video length instead of using --speed")
    parser.add_argument("--tz", default="Asia/Jakarta", help="time zone for the clock caption")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--timing", choices=("real", "frames"), default="real",
                        help="real: video time follows image timestamps, gaps shown as lost; frames: one step per pose")
    parser.add_argument("--rotate", type=float, default=90.0, help="degrees the view orbits during the video")
    parser.add_argument("--elev", type=float, default=25.0)
    parser.add_argument("--max-points", type=int, default=40000)
    parser.add_argument("--max-error", type=float, default=2.0)
    parser.add_argument("--min-track", type=int, default=3)
    parser.add_argument("--margin", type=float, default=0.0, help="crop cloud to path box + this many m; 0 = keep all")
    parser.add_argument("--vmax", type=float, default=0.0)
    parser.add_argument("--gap", type=float, default=3.0)
    parser.add_argument("--cloud-style", choices=("grey", "rgb"), default="grey")
    parser.add_argument("--unit", default="m")
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args()
    view = apply_view_args(args)

    t, positions, rotations, speed, names = load_run(args.dir, args.name)
    up = imu_up(args.imu, t, rotations) if args.imu else None
    xyz_raw = rgb_raw = None
    if args.cloud:
        xyz_raw, rgb_raw = load_cloud(args.cloud, args.max_error, args.min_track, args.max_points or 10**12)
    origin, R = make_frame(positions, rotations, up, xyz_raw, args.level, args.pitch, args.roll, args.yaw)
    p = (positions - origin) @ R.T
    R_wc = Rotation.from_matrix(R) * rotations
    t_abs = t.copy()
    t = t - t[0]
    vmax = args.vmax or float(np.percentile(speed, 98))
    norm = plt.Normalize(0, vmax)
    cmap = plt.get_cmap("viridis")

    cloud_p = cloud_c = None
    if args.cloud:
        xyz, rgb = xyz_raw, rgb_raw
        cloud_p, cloud_c = crop_to_trajectory((xyz - origin) @ R.T, rgb, p, args.margin)

    pieces = segments_by_gap(t + 0.0, args.gap)
    gap_break = np.zeros(len(t), dtype=bool)
    for s, _ in pieces:
        gap_break[s] = True
    gap_break[0] = False
    gap_seconds = args.gap * np.median(np.diff(t))
    gaps = [(t[s - 1], t[s]) for s, _ in pieces if s > 0]
    lost_total = sum(b - a for a, b in gaps)
    print(f"{len(gaps)} stretches outside this model, {lost_total:.0f} s "
          f"({100 * lost_total / max(t[-1], 1e-9):.0f}% of the dive) with no pose in it")

    speed_factor = t[-1] / args.seconds if args.seconds > 0 else args.speed
    video_length = t[-1] / speed_factor
    n_frames = max(2, int(round(video_length * args.fps)))
    print(f"dive {t[-1]:.0f} s at {speed_factor:g}x -> video {video_length:.0f} s, {n_frames} frames")
    if args.timing == "real":
        video_time = np.minimum(np.arange(n_frames) / args.fps * speed_factor, t[-1])
        frame_index = np.clip(np.searchsorted(t, video_time, side="right") - 1, 0, len(t) - 1)
        lost = (video_time - t[frame_index] > gap_seconds) & (frame_index < len(t) - 1)
    else:
        frame_index = np.linspace(0, len(t) - 1, n_frames).round().astype(int)
        video_time = t[frame_index]
        lost = np.zeros(n_frames, dtype=bool)

    raw_stamps = raw_files = None
    if args.frames:
        raw_stamps, raw_files = load_all_frames(args.frames, args.camera)
        raw_root = list(args.raw_images) + [str(Path(args.frames).parent)]
        print(f"raw recording: {len(raw_files)} {args.camera} frames")
    show_image = args.images is not None or raw_stamps is not None
    fig = plt.figure(figsize=(16, 9) if show_image else (12, 9))
    if show_image:
        grid = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], height_ratios=[1.4, 1], wspace=0.15, hspace=0.25)
        ax3d = fig.add_subplot(grid[:, 0], projection="3d")
        ax_img = fig.add_subplot(grid[0, 1])
        ax_speed = fig.add_subplot(grid[1, 1])
    else:
        grid = fig.add_gridspec(2, 1, height_ratios=[3.2, 1], hspace=0.2)
        ax3d = fig.add_subplot(grid[0], projection="3d")
        ax_speed = fig.add_subplot(grid[1])
        ax_img = None

    if cloud_p is not None and len(cloud_p):
        colors = cloud_c if args.cloud_style == "rgb" else "0.55"
        ax3d.scatter(cloud_p[:, 0], cloud_p[:, 1], cloud_p[:, 2], c=colors, s=0.5, alpha=0.35,
                     linewidths=0, depthshade=False)
    everything = p if cloud_p is None or len(cloud_p) == 0 else np.vstack([p, cloud_p])
    lo, hi = everything.min(axis=0), everything.max(axis=0)
    ax3d.set_xlim(lo[0], hi[0]); ax3d.set_ylim(lo[1], hi[1]); ax3d.set_zlim(lo[2], hi[2])
    extent = hi - lo
    ax3d.set_box_aspect(np.maximum(extent, 0.3 * extent.max()))
    ax3d.set_xlabel(f"x ({args.unit})"); ax3d.set_ylabel(f"y ({args.unit})")
    ax3d.locator_params(nbins=4)
    p_broken = p.copy()
    p_broken[gap_break] = np.nan
    ax3d.plot(p_broken[:, 0], p_broken[:, 1], p_broken[:, 2], color="0.85", lw=0.8, zorder=0)

    trail = Line3DCollection([np.stack([p[0], p[0]])], cmap=cmap, norm=norm, linewidths=2.5)
    trail.set_array(np.array([speed[0]]))
    ax3d.add_collection3d(trail, autolim=False)
    head, = ax3d.plot([], [], [], "o", ms=9, mfc="red", mec="k", zorder=5)
    heading, = ax3d.plot([], [], [], "-", color="red", lw=2.5, zorder=5)
    arrow_len = 0.06 * extent.max()
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax3d, shrink=0.6, pad=0.08,
                 label=f"Speed ({args.unit}/s)")

    speed_broken = speed.astype(float).copy()
    speed_broken[gap_break] = np.nan
    for g0, g1 in gaps:
        ax_speed.axvspan(g0, g1, color="0.92", lw=0, zorder=0)
    ax_speed.plot(t, speed_broken, color="0.75", lw=1)
    speed_done, = ax_speed.plot([], [], color="C0", lw=1.5)
    if gaps:
        ax_speed.text(0.995, 0.96, "grey: frames not in this model", transform=ax_speed.transAxes,
                      ha="right", va="top", fontsize=8, color="0.45")
    cursor = ax_speed.axvline(0, color="red", lw=1.5)
    ax_speed.set_xlim(0, t[-1]); ax_speed.set_ylim(0, max(vmax * 1.15, speed.max() * 1.02))
    ax_speed.set_xlabel("Time (s)"); ax_speed.set_ylabel(f"Speed ({args.unit}/s)")
    ax_speed.grid(True, color="0.9", lw=0.6); ax_speed.set_axisbelow(True)

    image_artist = None
    if ax_img is not None:
        ax_img.axis("off")
        first = (load_image(raw_root, raw_files[0]) if raw_stamps is not None
                 else load_image(args.images, names[0]))
        if first is not None:
            image_artist = ax_img.imshow(first)
        image_title = ax_img.set_title("")

    title = fig.suptitle("", fontsize=13)
    tz = ZoneInfo(args.tz)
    label = args.title or f"{pretty_name(args.name)}: ROV path"
    segments_all = np.stack([p[:-1], p[1:]], axis=1)
    values_all = 0.5 * (speed[:-1] + speed[1:])
    keep_all = ~gap_break[1:]

    def update(i):
        k = frame_index[i]
        now = video_time[i]
        is_lost = lost[i]
        if k > 0 and keep_all[:k].any():
            trail.set_segments(segments_all[:k][keep_all[:k]])
            trail.set_array(values_all[:k][keep_all[:k]])
        head.set_data_3d([p[k, 0]], [p[k, 1]], [p[k, 2]])
        head.set_markerfacecolor("white" if is_lost else "red")
        heading.set_visible(not is_lost)
        forward = R_wc[k].apply([0.0, 0.0, 1.0]) * arrow_len
        heading.set_data_3d([p[k, 0], p[k, 0] + forward[0]], [p[k, 1], p[k, 1] + forward[1]],
                            [p[k, 2], p[k, 2] + forward[2]])
        ax3d.view_init(elev=args.elev, azim=-60 + args.rotate * i / max(1, n_frames - 1))
        speed_done.set_data(t[:k + 1], speed_broken[:k + 1])
        cursor.set_xdata([now, now])
        cursor.set_color("0.5" if is_lost else "red")
        if image_artist is not None:
            if raw_stamps is not None:
                j = max(0, np.searchsorted(raw_stamps, t_abs[0] + now, side="right") - 1)
                img = load_image(raw_root, raw_files[j])
                caption = f"{raw_files[j]}  (stamp {raw_stamps[j]:.3f})" + ("  (not in this model)" if is_lost else "")
            else:
                img = load_image(args.images, names[k])
                caption = f"{names[k]}  (stamp {t_abs[k]:.3f})" 
            if img is not None:
                image_artist.set_data(img)
            image_title.set_text(caption)
        clock = datetime.fromtimestamp(t_abs[0] + now, tz)
        minutes, seconds = divmod(now, 60)
        status = "" if is_lost else f"{speed[k]:.2f} {args.unit}/s"
        playback = "real time" if abs(speed_factor - 1) < 1e-6 else f"{speed_factor:g}x"
        title.set_text(f"{label}    {clock:%d %b %Y  %H:%M:%S}.{clock.microsecond // 100000} {clock:%Z}"
                       f"    (+{int(minutes):02d}:{seconds:04.1f})    " + (f"{status}    " if status else "") + f"[{playback}]")
        return trail, head, heading, speed_done, cursor

    out = Path(args.out) if args.out else Path(args.dir) / f"{args.name}_animation.mp4"
    if out.suffix == ".mp4" and shutil.which("ffmpeg") is None:
        out = out.with_suffix(".gif")
        print("ffmpeg not found, writing a GIF instead")
    writer = (animation.FFMpegWriter(fps=args.fps, bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])
              if out.suffix == ".mp4" else animation.PillowWriter(fps=min(args.fps, 20)))

    anim = animation.FuncAnimation(fig, update, frames=n_frames, blit=False)
    print(f"rendering {n_frames} frames -> {out}")
    anim.save(out, writer=writer, dpi=args.dpi,
              progress_callback=lambda i, n: print(f"\r  {i + 1}/{n}", end="", flush=True))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
