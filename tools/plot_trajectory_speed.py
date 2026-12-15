#!/usr/bin/env python3
import argparse
import csv
import re
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial.transform import Rotation


def load_run(folder, name):
    tum = np.loadtxt(Path(folder) / f"{name}_traj_tum.txt", comments="#")
    with open(Path(folder) / f"{name}_velocity.csv") as f:
        rows = list(csv.DictReader(f))
    speed = np.array([float(r["speed"]) for r in rows])
    names = [r["image"] for r in rows]
    t = tum[:, 0]
    return t, tum[:, 1:4], Rotation.from_quat(tum[:, 4:8]), speed, names


def find_imu_file(path):
    path = Path(path)
    if path.is_file():
        return path
    candidates = sorted(path.glob("*.csv")) + sorted(path.glob("*.txt"))
    for c in candidates:
        if re.search(r"acc|imu", c.name, re.I):
            return c
    if candidates:
        return candidates[0]
    raise SystemExit(f"no IMU csv/txt found in {path}")


def load_accel(path):
    path = find_imu_file(path)
    with open(path) as f:
        header = f.readline().lstrip("#").strip()
    delimiter = "," if "," in header else None
    names = [h.strip() for h in (header.split(",") if delimiter else header.split())]
    data = np.genfromtxt(path, delimiter=delimiter, skip_header=1, invalid_raise=False)
    data = np.atleast_2d(data)

    def column(patterns):
        for p in patterns:
            for i, n in enumerate(names):
                if re.search(p, n, re.I):
                    return i
        return None

    i_t = column([r"stamp", r"^t$", r"time"])
    i_x = column([r"linear_acceleration.*x", r"acc.*_?x$", r"^a_?x$", r"accel.*x"])
    i_y = column([r"linear_acceleration.*y", r"acc.*_?y$", r"^a_?y$", r"accel.*y"])
    i_z = column([r"linear_acceleration.*z", r"acc.*_?z$", r"^a_?z$", r"accel.*z"])
    if None in (i_t, i_x, i_y, i_z):
        raise SystemExit(f"could not find time/accel columns in {path}: {names}")
    t = data[:, i_t].astype(float)
    t = np.where(t > 1e14, t * 1e-9, t)
    acc = data[:, [i_x, i_y, i_z]].astype(float)
    good = np.all(np.isfinite(acc), axis=1) & np.isfinite(t) & (np.linalg.norm(acc, axis=1) > 0)
    order = np.argsort(t[good])
    print(f"IMU: {path} ({good.sum()} accel samples, |a| median {np.median(np.linalg.norm(acc[good], axis=1)):.2f})")
    return t[good][order], acc[good][order]


def imu_up(imu_path, t_frames, rotations, window=1.0, imu_to_camera=None):
    t_imu, acc = load_accel(imu_path)
    inside = (t_frames >= t_imu[0]) & (t_frames <= t_imu[-1])
    if inside.sum() < 10:
        raise SystemExit("IMU time range does not overlap the image timestamps")
    dt = np.median(np.diff(t_imu))
    half = max(1, int(round(0.5 * window / dt)))
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    smooth = np.stack([np.convolve(acc[:, i], kernel, mode="same") for i in range(3)], axis=1)
    a = np.stack([np.interp(t_frames[inside], t_imu, smooth[:, i]) for i in range(3)], axis=1)
    if imu_to_camera is not None:
        a = a @ imu_to_camera.T
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    up_each = np.einsum("nij,nj->ni", rotations[inside].as_matrix(), a)
    up = up_each.mean(axis=0)
    up /= np.linalg.norm(up)
    spread = np.degrees(np.arccos(np.clip(up_each @ up, -1, 1)))
    print(f"IMU up: {inside.sum()} frames, per-frame spread median {np.median(spread):.1f} deg, "
          f"p95 {np.percentile(spread, 95):.1f} deg")
    return up


def level_axes(cloud_xyz, up, mode, max_points=300000, seed=0):
    xyz = np.asarray(cloud_xyz, dtype=float)
    if len(xyz) > max_points:
        xyz = xyz[np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)]
    lo, hi = np.percentile(xyz, [2, 98], axis=0)
    xyz = xyz[np.all((xyz >= lo) & (xyz <= hi), axis=1)]
    centered = xyz - xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    keel = vt[0] if vt[0] @ up >= 0 else -vt[0]
    if mode == "plane":
        new_up = vt[2] if vt[2] @ up >= 0 else -vt[2]
    else:
        new_up = up - (up @ keel) * keel
        new_up /= np.linalg.norm(new_up)
    keel = keel - (keel @ new_up) * new_up
    keel /= np.linalg.norm(keel)
    slope = np.degrees(np.arcsin(np.clip(abs(vt[0] @ up), 0, 1)))
    tilt = np.degrees(np.arccos(np.clip(new_up @ up, -1, 1)))
    print(f"level={mode}: long axis is {slope:.1f} deg off horizontal, "
          f"view tilted {tilt:.1f} deg from gravity")
    return new_up, keel


def extra_rotation(yaw=0.0, pitch=0.0, roll=0.0):
    level = Rotation.from_euler("yx", [pitch, roll], degrees=True).as_matrix()
    heading = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    return level @ heading


def load_view(path):
    import json
    with open(path) as f:
        view = json.load(f)
    print(f"view: {path} -> " + ", ".join(f"{k}={v}" for k, v in view.items() if not isinstance(v, list)))
    return view


def apply_view_args(args):
    if not getattr(args, "view", None):
        return None
    view = load_view(args.view)
    for key in ("level", "pitch", "roll", "yaw"):
        if key in view and hasattr(args, key):
            setattr(args, key, view[key])
    return view


def make_frame(positions, rotations, up=None, cloud_xyz=None, level="gravity", pitch=0.0, roll=0.0, yaw=0.0):
    origin, R = _make_frame(positions, rotations, up, cloud_xyz, level)
    if pitch or roll or yaw:
        R = extra_rotation(yaw, pitch, roll).T @ R
        print(f"extra rotation: yaw {yaw:+.1f}, pitch {pitch:+.1f}, roll {roll:+.1f} deg")
    return origin, R


def _make_frame(positions, rotations, up=None, cloud_xyz=None, level="gravity"):
    if level != "gravity" and cloud_xyz is not None and len(cloud_xyz):
        camera_down = rotations.as_matrix()[:, :, 1].mean(axis=0)
        base_up = up if up is not None else -camera_down / np.linalg.norm(camera_down)
        new_up, keel = level_axes(cloud_xyz, base_up / np.linalg.norm(base_up), level)
        origin = positions.mean(axis=0)
        return origin, np.stack([keel, np.cross(new_up, keel), new_up])
    if level == "gravity" and cloud_xyz is not None and len(cloud_xyz):
        origin, R = gravity_frame(positions, rotations, up)
        g_up = R[2]
        xyz = np.asarray(cloud_xyz, dtype=float)
        if len(xyz) > 300000:
            xyz = xyz[np.random.default_rng(0).choice(len(xyz), 300000, replace=False)]
        lo, hi = np.percentile(xyz, [2, 98], axis=0)
        xyz = xyz[np.all((xyz >= lo) & (xyz <= hi), axis=1)]
        _, _, vt = np.linalg.svd(xyz - xyz.mean(axis=0), full_matrices=False)
        long_axis = vt[0] if vt[0] @ g_up >= 0 else -vt[0]
        keel = long_axis - (long_axis @ g_up) * g_up
        keel /= np.linalg.norm(keel)
        slope = np.degrees(np.arcsin(np.clip(abs(vt[0] @ g_up), 0, 1)))
        print(f"level=gravity: x axis along the cloud's long axis, which slopes {slope:.1f} deg")
        return origin, np.stack([keel, np.cross(g_up, keel), g_up])
    if level != "gravity":
        print("level: no cloud given, falling back to gravity")
    return gravity_frame(positions, rotations, up)


def gravity_frame(positions, rotations, up=None):
    camera_down = rotations.as_matrix()[:, :, 1].mean(axis=0)
    camera_up = -camera_down / np.linalg.norm(camera_down)
    if up is None:
        up = camera_up
    else:
        up = up / np.linalg.norm(up)
        print(f"angle between camera-level guess and IMU gravity: "
              f"{np.degrees(np.arccos(np.clip(up @ camera_up, -1, 1))):.1f} deg")

    origin = positions.mean(axis=0)
    centered = positions - origin
    horizontal = centered - np.outer(centered @ up, up)
    _, _, vt = np.linalg.svd(horizontal, full_matrices=False)
    x_axis = vt[0] - (vt[0] @ up) * up
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(up, x_axis)
    return origin, np.stack([x_axis, y_axis, up])


def read_points3d_bin(path, max_error, min_track):
    xyz, rgb = [], []
    with open(path, "rb") as f:
        count = struct.unpack("<Q", f.read(8))[0]
        for _ in range(count):
            data = f.read(43)
            x, y, z = struct.unpack_from("<3d", data, 8)
            r, g, b = struct.unpack_from("<3B", data, 32)
            error = struct.unpack_from("<d", data, 35)[0]
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.seek(8 * track_len, 1)
            if error <= max_error and track_len >= min_track:
                xyz.append((x, y, z))
                rgb.append((r, g, b))
    return np.array(xyz), np.array(rgb, dtype=float) / 255.0


def read_ply(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            header.append(line)
            if line == "end_header":
                break
        fmt = next(l.split()[1] for l in header if l.startswith("format"))
        count = int(next(l.split()[2] for l in header if l.startswith("element vertex")))
        types = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
                 "char": "i1", "int": "i4", "int32": "i4", "uint": "u4", "short": "i2", "ushort": "u2"}
        props, in_vertex = [], False
        for l in header:
            if l.startswith("element"):
                in_vertex = l.startswith("element vertex")
            elif l.startswith("property") and in_vertex:
                _, kind, name = l.split()[:3]
                props.append((name, types[kind]))
        if fmt == "ascii":
            data = np.loadtxt(f, max_rows=count)
            columns = {name: data[:, i] for i, (name, _) in enumerate(props)}
        else:
            order = "<" if "little" in fmt else ">"
            dtype = np.dtype([(n, order + t) for n, t in props])
            data = np.frombuffer(f.read(dtype.itemsize * count), dtype=dtype, count=count)
            columns = {n: data[n] for n, _ in props}
    xyz = np.stack([columns["x"], columns["y"], columns["z"]], axis=1).astype(float)
    if all(c in columns for c in ("red", "green", "blue")):
        rgb = np.stack([columns["red"], columns["green"], columns["blue"]], axis=1).astype(float) / 255.0
    else:
        rgb = np.full_like(xyz, 0.5)
    return xyz, rgb


def load_cloud(path, max_error, min_track, max_points, seed=0):
    path = Path(path)
    if path.is_dir():
        xyz, rgb = read_points3d_bin(path / "points3D.bin", max_error, min_track)
    else:
        xyz, rgb = read_ply(path)
    if len(xyz) > max_points:
        keep = np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[keep], rgb[keep]
    return xyz, rgb


def crop_to_trajectory(cloud_p, cloud_rgb, traj_p, margin):
    if margin is None or margin <= 0:
        return cloud_p, cloud_rgb
    lo = traj_p.min(axis=0) - margin
    hi = traj_p.max(axis=0) + margin
    inside = np.all((cloud_p >= lo) & (cloud_p <= hi), axis=1)
    dropped = len(cloud_p) - int(inside.sum())
    if dropped:
        print(f"crop: dropped {dropped} points ({100 * dropped / len(cloud_p):.1f}%) farther than "
              f"{margin:g} m outside the path box (use --margin 0 to keep all)")
    return cloud_p[inside], cloud_rgb[inside]


def segments_by_gap(t, gap_factor):
    dt = np.diff(t)
    breaks = np.where(dt > gap_factor * np.median(dt))[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, len(t)]
    return [(s, e) for s, e in zip(starts, ends) if e - s >= 2]


def colored_lines(points, speed, pieces):
    lines, values = [], []
    for s, e in pieces:
        p = points[s:e]
        lines.extend(np.stack([p[:-1], p[1:]], axis=1))
        values.extend(0.5 * (speed[s:e - 1] + speed[s + 1:e]))
    return np.array(lines), np.array(values)


def draw_cloud(ax, points, colors, dims, style):
    if points is None or len(points) == 0:
        return
    c = colors if style == "rgb" else "0.55"
    if len(dims) == 3:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=c, s=0.4, alpha=0.35, linewidths=0, depthshade=False)
    else:
        order = np.argsort(points[:, 2]) if dims == (0, 1) else np.argsort(points[:, 1])
        p = points[order]
        cc = c if isinstance(c, str) else c[order]
        ax.scatter(p[:, dims[0]], p[:, dims[1]], c=cc, s=0.6, alpha=0.35, linewidths=0, zorder=0)


def pretty_name(name):
    base = re.sub(r"_(dense|sparse)$", "", name)
    return base.replace("_", " ").strip().capitalize()


def summary_line(t, speed, unit):
    minutes = (t[-1] - t[0]) / 60.0
    duration = f"{minutes:.1f} min" if minutes >= 1 else f"{t[-1] - t[0]:.0f} s"
    return f"{duration}, {len(t)} frames, median speed {np.median(speed):.2f} {unit}/s"


def draw(name, t, p, speed, pieces, norm, cmap, out_path, unit, cloud=None, cloud_style="grey", title=None):
    fig = plt.figure(figsize=(16, 5.4))
    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    fig.subplots_adjust(wspace=0.45)
    ax_top = fig.add_subplot(1, 3, 2)
    ax_side = fig.add_subplot(1, 3, 3)

    cloud_p, cloud_c = cloud if cloud is not None else (None, None)
    draw_cloud(ax3d, cloud_p, cloud_c, (0, 1, 2), cloud_style)
    lines3d, values = colored_lines(p, speed, pieces)
    lc3d = Line3DCollection(lines3d, cmap=cmap, norm=norm, linewidths=1.8)
    lc3d.set_array(values)
    ax3d.add_collection3d(lc3d)
    everything = p if cloud_p is None or len(cloud_p) == 0 else np.vstack([p, cloud_p])
    ax3d.set_xlim(everything[:, 0].min(), everything[:, 0].max())
    ax3d.set_ylim(everything[:, 1].min(), everything[:, 1].max())
    ax3d.set_zlim(everything[:, 2].min(), everything[:, 2].max())
    extent = np.ptp(everything, axis=0)
    ax3d.set_box_aspect(np.maximum(extent, 0.3 * extent.max()) + 1e-6)
    ax3d.locator_params(nbins=4)
    ax3d.set_xlabel(f"x ({unit})")
    ax3d.set_ylabel(f"y ({unit})")
    ax3d.set_zlabel("")
    ax3d.set_title("3D view")
    ax3d.view_init(elev=25, azim=-60)

    for ax, (i, j), panel_title, labels in (
        (ax_top, (0, 1), "Top view", ("x", "y")),
        (ax_side, (0, 2), "Side view", ("x", "Height")),
    ):
        draw_cloud(ax, cloud_p, cloud_c, (i, j), cloud_style)
        lines2d, _ = colored_lines(p[:, [i, j]], speed, pieces)
        lc = LineCollection(lines2d, cmap=cmap, norm=norm, linewidths=2.0)
        lc.set_array(values)
        ax.add_collection(lc)
        ax.autoscale()
        ax.set_aspect("equal", adjustable="datalim")
        ax.scatter(*p[0, [i, j]], s=70, facecolors="none", edgecolors="k", zorder=3, label="Start")
        ax.scatter(*p[-1, [i, j]], s=70, marker="s", facecolors="none", edgecolors="k", zorder=3, label="End")
        ax.set_xlabel(f"{labels[0]} ({unit})")
        ax.set_ylabel(f"{labels[1]} ({unit})")
        ax.set_title(panel_title)
        ax.grid(True, color="0.9", lw=0.6)
        ax.set_axisbelow(True)
    ax_top.legend(loc="best", fontsize=8)

    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[ax3d, ax_top, ax_side],
                 shrink=0.85, pad=0.02, label=f"Speed ({unit}/s)")
    fig.suptitle(title or f"{pretty_name(name)}: ROV path", fontsize=15, y=1.02)
    fig.text(0.5, 0.955, summary_line(t, speed, unit), ha="center", fontsize=10, color="0.35")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_html(name, t, p, speed, names, pieces, vmax, out_path, unit, cloud=None, cloud_style="grey", title=None):
    import plotly.graph_objects as go

    xs, ys, zs, cs, texts = [], [], [], [], []
    for s, e in pieces:
        for k in range(s, e):
            xs.append(p[k, 0]); ys.append(p[k, 1]); zs.append(p[k, 2]); cs.append(speed[k])
            texts.append(f"{names[k]}<br>{t[k] - t[0]:.1f} s<br>{speed[k]:.2f} {unit}/s")
        xs.append(None); ys.append(None); zs.append(None); cs.append(speed[e - 1]); texts.append("")

    traces = []
    if cloud is not None and len(cloud[0]):
        cloud_p, cloud_c = cloud
        if cloud_style == "rgb":
            colors = [f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})" for r, g, b in cloud_c]
        else:
            colors = "rgb(150,150,150)"
        traces.append(go.Scatter3d(
            x=cloud_p[:, 0], y=cloud_p[:, 1], z=cloud_p[:, 2], mode="markers", name="Reconstruction",
            marker=dict(size=1.5, color=colors, opacity=0.6), hoverinfo="skip"))

    traces.append(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="lines", name="ROV path",
        line=dict(width=7, color=cs, colorscale="Viridis", cmin=0, cmax=vmax,
                  colorbar=dict(title=f"Speed ({unit}/s)", thickness=16)),
        text=texts, hovertemplate="%{text}<extra></extra>"))
    traces.append(go.Scatter3d(
        x=[p[0, 0]], y=[p[0, 1]], z=[p[0, 2]], mode="markers+text", name="Start", text=["Start"],
        textposition="top center", marker=dict(size=6, color="white", line=dict(color="black", width=2))))
    traces.append(go.Scatter3d(
        x=[p[-1, 0]], y=[p[-1, 1]], z=[p[-1, 2]], mode="markers+text", name="End", text=["End"],
        textposition="top center", marker=dict(size=6, symbol="square", color="white",
                                                line=dict(color="black", width=2))))

    fig = go.Figure(traces)
    fig.update_layout(
        title=dict(text=f"{title or pretty_name(name) + ': ROV path'}"
                        f"<br><sup>{summary_line(t, speed, unit)}</sup>"),
        scene=dict(aspectmode="data", xaxis_title=f"x ({unit})", yaxis_title=f"y ({unit})",
                   zaxis_title=f"Height ({unit})"),
        legend=dict(x=0.01, y=0.99), margin=dict(l=0, r=0, t=50, b=0), template="plotly_white")
    fig.write_html(out_path, include_plotlyjs=True, full_html=True)


def main():
    parser = argparse.ArgumentParser(description="Trajectory coloured by speed, from colmap_trajectory.py outputs")
    parser.add_argument("names", nargs="+", help="run names, e.g. shipwreck harbour")
    parser.add_argument("--dir", default="plots/trajectory", help="folder with *_traj_tum.txt and *_velocity.csv")
    parser.add_argument("--vmax", type=float, default=0.0, help="top of colour scale (0 = shared 98th percentile)")
    parser.add_argument("--gap", type=float, default=3.0, help="do not draw across dt > gap * median dt")
    parser.add_argument("--unit", default="m")
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--raw-axes", action="store_true", help="keep COLMAP axes instead of gravity-aligned")
    parser.add_argument("--cloud", action="append", default=[],
                        help="NAME=PATH, PATH = COLMAP sparse folder (points3D.bin) or a .ply; repeat per run")
    parser.add_argument("--cloud-style", choices=("grey", "rgb"), default="grey")
    parser.add_argument("--max-points", type=int, default=150000)
    parser.add_argument("--imu", action="append", default=[],
                        help="NAME=PATH to IMU csv (or folder): use accelerometer gravity as 'up'")
    parser.add_argument("--title", default=None, help="plot title (default: '<Name>: ROV path')")
    parser.add_argument("--level", choices=("gravity", "wreck", "plane"), default="gravity",
                        help="gravity: up from IMU/camera; wreck: keel (long axis of the cloud) made horizontal; "
                             "plane: best-fit plane of the cloud made horizontal")
    parser.add_argument("--pitch", type=float, default=0.0, help="extra tilt about the side (y) axis, degrees")
    parser.add_argument("--roll", type=float, default=0.0, help="extra tilt about the long (x) axis, degrees")
    parser.add_argument("--yaw", type=float, default=0.0, help="extra turn about the vertical axis, degrees")
    parser.add_argument("--view", default=None, help="view .json from view_editor.py (overrides level/pitch/roll/yaw)")
    parser.add_argument("--html", action="store_true", help="also write an interactive 3D .html (needs plotly)")
    parser.add_argument("--max-error", type=float, default=2.0, help="points3D.bin: max reprojection error [px]")
    parser.add_argument("--min-track", type=int, default=3, help="points3D.bin: min number of observing images")
    parser.add_argument("--margin", type=float, default=0.0, help="crop cloud to path box + this many m; 0 = keep all")
    args = parser.parse_args()
    apply_view_args(args)

    runs = {n: load_run(args.dir, n) for n in args.names}
    vmax = args.vmax or np.percentile(np.concatenate([r[3] for r in runs.values()]), 98)
    norm = plt.Normalize(0.0, vmax)

    clouds = dict(item.split("=", 1) for item in args.cloud)
    imus = dict(item.split("=", 1) for item in args.imu)

    for name, (t, positions, rotations, speed, names) in runs.items():
        xyz = rgb = None
        if name in clouds:
            xyz, rgb = load_cloud(clouds[name], args.max_error, args.min_track, args.max_points)
        if args.raw_axes:
            origin, R = positions.mean(axis=0), np.eye(3)
        else:
            up = imu_up(imus[name], t, rotations) if name in imus else None
            origin, R = make_frame(positions, rotations, up, xyz, args.level, args.pitch, args.roll, args.yaw)
        p = (positions - origin) @ R.T

        cloud = None
        if xyz is not None:
            cloud = crop_to_trajectory((xyz - origin) @ R.T, rgb, p, args.margin)
            print(f"{name}: {len(cloud[0])} cloud points shown")

        pieces = segments_by_gap(t, args.gap)
        out_path = Path(args.dir) / f"{name}_trajectory_speed.png"
        draw(name, t, p, speed, pieces, norm, args.cmap, out_path, args.unit, cloud, args.cloud_style, args.title)
        print(f"wrote {out_path}  (colour scale 0-{vmax:.3f} {args.unit}/s)")
        if args.html:
            html_path = out_path.with_suffix(".html")
            write_html(name, t, p, speed, names, pieces, vmax, html_path, args.unit, cloud, args.cloud_style, args.title)
            print(f"wrote {html_path}")


if __name__ == "__main__":
    main()
