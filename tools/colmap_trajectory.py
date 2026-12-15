#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from colmap_to_tum import read_images_bin, read_images_txt, timestamp_from_name, natural_key


def load_poses(sparse_dir, camera_filter):
    sparse = Path(sparse_dir)
    if (sparse / "images.bin").exists():
        images = read_images_bin(sparse / "images.bin")
    else:
        images = read_images_txt(sparse / "images.txt")
    if camera_filter:
        images = [im for im in images if camera_filter in im["name"]]
    images.sort(key=lambda im: natural_key(im["name"]))
    return images


def load_time_table(path):
    by_path, by_stem, ambiguous = {}, {}, set()
    with open(path) as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        time_col = next((c for c in fields if re.search(r"stamp|time", c, re.I)), None)
        if time_col is None:
            raise SystemExit(f"no time/stamp column in {path}: {fields}")
        file_col = next((c for c in fields if re.search(r"file|name|image|path", c, re.I)), None)
        name_cols = [file_col] if file_col else [c for c in fields if c != time_col]
        for row in reader:
            t = float(row[time_col])
            t = t * 1e-9 if t > 1e14 else t
            for c in name_cols:
                value = str(row[c]).strip()
                if not value:
                    continue
                by_path[value] = t
                stem = Path(value).stem
                if stem in by_stem and by_stem[stem] != t:
                    ambiguous.add(stem)
                by_stem[stem] = t
    for stem in ambiguous:
        del by_stem[stem]
    return {"path": by_path, "stem": by_stem}


def lookup_time(name, table):
    if name in table["path"]:
        return table["path"][name]
    for key, t in table["path"].items():
        if "/" in key and name.endswith(key):
            return t
    stem = Path(name).stem
    if stem in table["stem"]:
        return table["stem"][stem]
    digits = re.findall(r"\d+", stem)
    if digits:
        return table["stem"].get(digits[-1], table["stem"].get(str(int(digits[-1]))))
    return None


def image_times(images, time_table, fps):
    times = []
    for index, im in enumerate(images):
        if time_table is not None:
            times.append(lookup_time(im["name"], time_table))
            continue
        t = timestamp_from_name(im["name"])
        if t is None and fps > 0:
            t = index / fps
        times.append(t)
    return times


def camera_to_world(images):
    centers, rotations = [], []
    for im in images:
        w, x, y, z = im["q_wxyz"]
        R_cw = Rotation.from_quat([x, y, z, w]).as_matrix()
        R_wc = R_cw.T
        centers.append(-R_wc @ im["t"])
        rotations.append(R_wc)
    return np.array(centers), Rotation.from_matrix(np.array(rotations))


def split_segments(t, gap_factor):
    dt = np.diff(t)
    median_dt = np.median(dt)
    breaks = np.where(dt > gap_factor * median_dt)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, len(t)]
    return list(zip(starts, ends)), median_dt


def smooth(values, window, order):
    n = len(values)
    w = min(window, n if n % 2 == 1 else n - 1)
    if w <= order:
        return values
    return savgol_filter(values, w, order, axis=0)


def velocities(t, centers, rotations, window, order):
    smoothed = smooth(centers, window, order)
    linear = np.gradient(smoothed, t, axis=0)

    rotvec = np.zeros((len(t), 3))
    for k in range(len(t) - 1):
        relative = rotations[k].inv() * rotations[k + 1]
        rotvec[k] = relative.as_rotvec() / (t[k + 1] - t[k])
    rotvec[-1] = rotvec[-2] if len(t) > 1 else 0.0
    angular_body = smooth(rotvec, window, order)

    linear_body = np.einsum("nji,nj->ni", rotations.as_matrix(), linear)
    return smoothed, linear, linear_body, angular_body


def plot(out_dir, name, unit, t0, segments, axes_up):
    fig = plt.figure(figsize=(12, 9))
    ax_top = fig.add_subplot(2, 2, 1)
    ax_side = fig.add_subplot(2, 2, 2)
    ax_speed = fig.add_subplot(2, 2, 3)
    ax_omega = fig.add_subplot(2, 2, 4)

    horizontal = [i for i in range(3) if i != axes_up]
    labels = "xyz"
    all_speed = np.concatenate([np.linalg.norm(s["v"], axis=1) for s in segments])
    vmax = np.percentile(all_speed, 99) if len(all_speed) else 1.0

    for s in segments:
        speed = np.linalg.norm(s["v"], axis=1)
        c = s["c"]
        ax_top.plot(c[:, horizontal[0]], c[:, horizontal[1]], color="0.75", lw=1, zorder=1)
        sc = ax_top.scatter(c[:, horizontal[0]], c[:, horizontal[1]], c=speed, s=6, cmap="viridis",
                            vmin=0, vmax=vmax, zorder=2)
        ax_side.plot(s["t"] - t0, c[:, axes_up], color="C0", lw=1.5)
        ax_speed.plot(s["t"] - t0, speed, color="C0", lw=1.5)
        omega_deg = np.degrees(s["w"])
        for i, color in enumerate(("C3", "C2", "C1")):
            ax_omega.plot(s["t"] - t0, omega_deg[:, i], color=color, lw=1.2,
                          label=f"ω{labels[i]} (camera)" if s is segments[0] else None)

    ax_top.scatter(*segments[0]["c"][0, horizontal], marker="o", s=60, facecolors="none",
                   edgecolors="k", zorder=3, label="start")
    ax_top.scatter(*segments[-1]["c"][-1, horizontal], marker="s", s=60, facecolors="none",
                   edgecolors="k", zorder=3, label="end")
    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.set_xlabel(f"{labels[horizontal[0]]} [{unit}]")
    ax_top.set_ylabel(f"{labels[horizontal[1]]} [{unit}]")
    ax_top.set_title("Trajectory (top view), colour = speed")
    ax_top.legend(loc="best", fontsize=8)
    fig.colorbar(sc, ax=ax_top, label=f"speed [{unit}/s]")

    ax_side.set_xlabel("time [s]")
    ax_side.set_ylabel(f"{labels[axes_up]} [{unit}]")
    ax_side.set_title(f"Position along {labels[axes_up]} (COLMAP world)")

    ax_speed.set_xlabel("time [s]")
    ax_speed.set_ylabel(f"speed [{unit}/s]")
    ax_speed.set_title("Linear speed |v|")
    ax_speed.set_ylim(bottom=0)

    ax_omega.set_xlabel("time [s]")
    ax_omega.set_ylabel("angular velocity [deg/s]")
    ax_omega.set_title("Angular velocity (camera frame)")
    ax_omega.legend(loc="best", fontsize=8)

    for ax in (ax_top, ax_side, ax_speed, ax_omega):
        ax.grid(True, color="0.9", lw=0.6)
        ax.set_axisbelow(True)

    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_trajectory.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Camera trajectory and velocity from a COLMAP model")
    parser.add_argument("sparse_dir", help="folder with images.bin / images.txt")
    parser.add_argument("--name", default=None, help="label used for output files and plot title")
    parser.add_argument("--out", default="trajectory_out", help="output folder")
    parser.add_argument("--camera", default="", help="only use images whose name contains this, e.g. infra1")
    parser.add_argument("--times", default=None, help="CSV with a time/stamp column and an image name or index column")
    parser.add_argument("--fps", type=float, default=0.0, help="fallback: time = index / fps")
    parser.add_argument("--unit", default="m", help="unit of the COLMAP model")
    parser.add_argument("--window", type=int, default=9, help="Savitzky-Golay window (odd, in frames)")
    parser.add_argument("--order", type=int, default=2, help="Savitzky-Golay polynomial order")
    parser.add_argument("--gap", type=float, default=3.0, help="split track where dt > gap * median dt")
    parser.add_argument("--up", default="y", choices="xyz", help="axis shown as height in the side plot")
    args = parser.parse_args()

    images = load_poses(args.sparse_dir, args.camera)
    if len(images) < 3:
        raise SystemExit(f"only {len(images)} images matched; check --camera")

    time_table = load_time_table(args.times) if args.times else None
    times = image_times(images, time_table, args.fps)
    keep = [i for i, t in enumerate(times) if t is not None]
    if len(keep) < 3:
        raise SystemExit("no timestamps: name images by time, pass --times frames.csv, or pass --fps")
    if len(keep) < len(images):
        print(f"warning: {len(images) - len(keep)} images without a timestamp were skipped")
    images = [images[i] for i in keep]
    t = np.array([times[i] for i in keep])

    order = np.argsort(t, kind="stable")
    images = [images[i] for i in order]
    t = t[order]
    unique = np.r_[True, np.diff(t) > 0]
    images = [im for im, u in zip(images, unique) if u]
    t = t[unique]

    centers, rotations = camera_to_world(images)
    ranges, median_dt = split_segments(t, args.gap)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or Path(args.sparse_dir).resolve().parent.parent.name

    segments = []
    tum_lines, vel_lines = [], []
    for start, end in ranges:
        if end - start < 3:
            continue
        ts = t[start:end]
        c_s, v_w, v_b, w_b = velocities(ts, centers[start:end], rotations[start:end], args.window, args.order)
        segments.append({"t": ts, "c": c_s, "v": v_w, "w": w_b})
        q = rotations[start:end].as_quat()
        for k in range(end - start):
            p = centers[start + k]
            tum_lines.append(f"{ts[k]:.9f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                             f"{q[k, 0]:.9f} {q[k, 1]:.9f} {q[k, 2]:.9f} {q[k, 3]:.9f}")
            vel_lines.append([f"{ts[k]:.9f}", images[start + k]["name"],
                              *[f"{x:.6f}" for x in v_w[k]], *[f"{x:.6f}" for x in v_b[k]],
                              *[f"{x:.6f}" for x in w_b[k]], f"{np.linalg.norm(v_w[k]):.6f}"])

    if not segments:
        raise SystemExit("no segment with at least 3 frames after gap splitting; try a larger --gap")

    (out_dir / f"{name}_traj_tum.txt").write_text(
        "# timestamp tx ty tz qx qy qz qw (camera-to-world)\n" + "\n".join(tum_lines) + "\n")
    with open(out_dir / f"{name}_velocity.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "image", "vx_world", "vy_world", "vz_world",
                         "vx_cam", "vy_cam", "vz_cam", "wx_cam", "wy_cam", "wz_cam", "speed"])
        writer.writerows(vel_lines)

    plot(out_dir, name, args.unit, t[0], segments, "xyz".index(args.up))

    all_c = np.concatenate([s["c"] for s in segments])
    all_speed = np.concatenate([np.linalg.norm(s["v"], axis=1) for s in segments])
    all_w = np.degrees(np.concatenate([np.linalg.norm(s["w"], axis=1) for s in segments]))
    path_length = sum(np.linalg.norm(np.diff(s["c"], axis=0), axis=1).sum() for s in segments)
    print(f"{name}: {len(t)} poses, {len(segments)} segment(s), duration {t[-1] - t[0]:.1f} s, "
          f"median dt {median_dt * 1000:.1f} ms")
    print(f"path length {path_length:.2f} {args.unit}, extent {np.ptp(all_c, axis=0).round(2)} {args.unit}")
    print(f"speed  median {np.median(all_speed):.3f}  p95 {np.percentile(all_speed, 95):.3f}  "
          f"max {all_speed.max():.3f} {args.unit}/s")
    print(f"|omega| median {np.median(all_w):.1f}  p95 {np.percentile(all_w, 95):.1f} deg/s")
    print(f"wrote {out_dir}/{name}_trajectory.png, {name}_traj_tum.txt, {name}_velocity.csv")


if __name__ == "__main__":
    main()
