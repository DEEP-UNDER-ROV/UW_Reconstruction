#!/usr/bin/env python3
import argparse
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import moderngl
import numpy as np
from matplotlib import colormaps, font_manager
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from plot_trajectory_speed import load_run, gravity_frame, imu_up, make_frame, apply_view_args, load_cloud, crop_to_trajectory, segments_by_gap
from plot_trajectory_speed import pretty_name
from animate_trajectory import load_all_frames


POINT_VS = """
#version 330
uniform mat4 mvp;
uniform float point_size;
in vec3 in_pos;
in vec3 in_color;
out vec3 color;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    gl_PointSize = point_size;
    color = in_color;
}
"""

POINT_FS = """
#version 330
uniform int round_points;
in vec3 color;
out vec4 frag;
void main() {
    if (round_points == 1) {
        vec2 d = gl_PointCoord - vec2(0.5);
        if (dot(d, d) > 0.25) discard;
    }
    frag = vec4(color, 1.0);
}
"""

LINE_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
in vec3 in_color;
out vec3 v_color;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_color = in_color;
}
"""

LINE_GS = """
#version 330
layout(lines) in;
layout(triangle_strip, max_vertices = 4) out;
uniform vec2 viewport;
uniform float width;
in vec3 v_color[];
out vec3 g_color;
void main() {
    vec4 a = gl_in[0].gl_Position;
    vec4 b = gl_in[1].gl_Position;
    if (a.w <= 0.0 || b.w <= 0.0) return;
    vec2 sa = a.xy / a.w * viewport;
    vec2 sb = b.xy / b.w * viewport;
    vec2 dir = sb - sa;
    if (length(dir) < 1e-6) dir = vec2(1.0, 0.0);
    vec2 n = normalize(vec2(-dir.y, dir.x)) * width;
    vec2 off_a = n / viewport * a.w;
    vec2 off_b = n / viewport * b.w;
    g_color = v_color[0]; gl_Position = a + vec4(off_a, 0.0, 0.0); EmitVertex();
    g_color = v_color[0]; gl_Position = a - vec4(off_a, 0.0, 0.0); EmitVertex();
    g_color = v_color[1]; gl_Position = b + vec4(off_b, 0.0, 0.0); EmitVertex();
    g_color = v_color[1]; gl_Position = b - vec4(off_b, 0.0, 0.0); EmitVertex();
    EndPrimitive();
}
"""

LINE_FS = """
#version 330
in vec3 g_color;
out vec4 frag;
void main() { frag = vec4(g_color, 1.0); }
"""


def perspective(fov_deg, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fov_deg) / 2)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up):
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def font(size):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    return ImageFont.truetype(path, size)


def fit_image(img, box_w, box_h):
    if img is None:
        return None
    scale = min(box_w / img.width, box_h / img.height)
    return img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.BILINEAR)


def load_rgb(roots, name):
    for root in ([roots] if isinstance(roots, str) else roots):
        path = Path(root) / name
        if path.exists():
            try:
                return Image.open(path).convert("RGB")
            except Exception:
                return None
    return None


def make_speed_panel(t, speed_broken, gaps, vmax, width, height, unit, dpi=100):
    images = []
    for coloured in (False, True):
        fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        ax = fig.add_axes([0.11, 0.2, 0.86, 0.72])
        for g0, g1 in gaps:
            ax.axvspan(g0, g1, color="0.92", lw=0, zorder=0)
        ax.plot(t, speed_broken, color="C0" if coloured else "0.78", lw=1.6 if coloured else 1.0)
        ax.set_xlim(0, t[-1])
        ax.set_ylim(0, max(vmax * 1.15, np.nanmax(speed_broken) * 1.02))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"Speed ({unit}/s)")
        ax.grid(True, color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        if gaps:
            ax.text(0.995, 0.96, "grey: frames not in this model", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8, color="0.45")
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        x0 = ax.transData.transform((0, 0))[0]
        x1 = ax.transData.transform((t[-1], 0))[0]
        bbox = ax.get_window_extent()
        plt.close(fig)
    top = height - bbox.y1
    bottom = height - bbox.y0
    return images[0], images[1], x0, x1, int(top), int(bottom)


def make_colorbar(vmax, cmap_name, unit, height, dpi=100):
    fig = plt.figure(figsize=(1.3, height / dpi), dpi=dpi)
    ax = fig.add_axes([0.12, 0.05, 0.18, 0.9])
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=cmap_name), cax=ax,
                 label=f"Speed ({unit}/s)")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    parser = argparse.ArgumentParser(description="GPU video: ROV path around the full reconstruction")
    parser.add_argument("name")
    parser.add_argument("--dir", default="plots/trajectory")
    parser.add_argument("--cloud", default=None, help="sparse folder or .ply")
    parser.add_argument("--pitch", type=float, default=0.0, help="extra tilt about the side (y) axis, degrees")
    parser.add_argument("--roll", type=float, default=0.0, help="extra tilt about the long (x) axis, degrees")
    parser.add_argument("--yaw", type=float, default=0.0, help="extra turn about the vertical axis, degrees")
    parser.add_argument("--view", default=None, help="view .json from view_editor.py")
    parser.add_argument("--level", choices=("gravity", "wreck", "plane"), default="gravity",
                        help="wreck: make the cloud's long axis horizontal; plane: make its best-fit plane horizontal")
    parser.add_argument("--imu", default=None)
    parser.add_argument("--frames", default=None, help="frames.csv of the raw recording")
    parser.add_argument("--raw-images", action="append", default=[],
                        help="image root(s) for --frames, tried in order, e.g. the pinax_clahe images folder; "
                             "the folder of frames.csv is always the last fallback")
    parser.add_argument("--camera", default="infra1")
    parser.add_argument("--images", default=None, help="registered image root, used if --frames is not given")
    parser.add_argument("--out", default=None)
    parser.add_argument("--speed", type=float, default=1.0, help="1 = real time")
    parser.add_argument("--seconds", type=float, default=0.0, help="force video length")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--rotate", type=float, default=90.0, help="degrees of orbit over the video")
    parser.add_argument("--elev", type=float, default=25.0)
    parser.add_argument("--azim", type=float, default=-60.0)
    parser.add_argument("--fov", type=float, default=35.0)
    parser.add_argument("--zoom", type=float, default=1.0, help=">1 moves the view closer")
    parser.add_argument("--point-size", type=float, default=2.0, help="cloud point size in pixels")
    parser.add_argument("--path-width", type=float, default=3.0, help="path width in pixels")
    parser.add_argument("--max-points", type=int, default=0, help="0 = keep all points")
    parser.add_argument("--max-error", type=float, default=2.0)
    parser.add_argument("--min-track", type=int, default=3)
    parser.add_argument("--margin", type=float, default=0.0, help="crop cloud to path box + this many m; 0 = keep all")
    parser.add_argument("--cloud-style", choices=("grey", "rgb"), default="rgb")
    parser.add_argument("--vmax", type=float, default=0.0)
    parser.add_argument("--gap", type=float, default=3.0)
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--unit", default="m")
    parser.add_argument("--tz", default="Asia/Jakarta")
    parser.add_argument("--title", default=None)
    parser.add_argument("--crf", type=int, default=18)
    args = parser.parse_args()
    view = apply_view_args(args)

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is required")

    t, positions, rotations, speed, names = load_run(args.dir, args.name)
    up = imu_up(args.imu, t, rotations) if args.imu else None
    xyz_raw = rgb_raw = None
    if args.cloud:
        xyz_raw, rgb_raw = load_cloud(args.cloud, args.max_error, args.min_track, args.max_points or 10**12)
    origin, R = make_frame(positions, rotations, up, xyz_raw, args.level, args.pitch, args.roll, args.yaw)
    p = ((positions - origin) @ R.T).astype(np.float32)
    R_wc = Rotation.from_matrix(R) * rotations
    t_abs0 = t[0]
    t = t - t[0]
    vmax = args.vmax or float(np.percentile(speed, 98))
    cmap = colormaps[args.cmap]
    tz = ZoneInfo(args.tz)
    label = args.title or f"{pretty_name(args.name)}: ROV path"

    cloud_p = np.zeros((0, 3), np.float32)
    cloud_c = np.zeros((0, 3), np.float32)
    if args.cloud:
        xyz, rgb = xyz_raw, rgb_raw
        cloud_p, cloud_c = crop_to_trajectory((xyz - origin) @ R.T, rgb, p, args.margin)
        if args.cloud_style == "grey":
            cloud_c = np.full_like(cloud_p, 0.55)
        cloud_p, cloud_c = cloud_p.astype(np.float32), cloud_c.astype(np.float32)
        print(f"cloud: {len(cloud_p)} points")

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
    n_frames = max(2, int(round(t[-1] / speed_factor * args.fps)))
    video_time = np.minimum(np.arange(n_frames) / args.fps * speed_factor, t[-1])
    frame_index = np.clip(np.searchsorted(t, video_time, side="right") - 1, 0, len(t) - 1)
    lost = (video_time - t[frame_index] > gap_seconds) & (frame_index < len(t) - 1)
    print(f"dive {t[-1]:.0f} s at {speed_factor:g}x -> video {n_frames / args.fps:.0f} s, {n_frames} frames")

    raw_stamps = raw_files = None
    raw_roots = []
    if args.frames:
        raw_stamps, raw_files = load_all_frames(args.frames, args.camera)
        raw_roots = list(args.raw_images) + [str(Path(args.frames).parent)]
    show_image = raw_stamps is not None or args.images is not None

    W, H = args.width, args.height
    title_h = int(0.065 * H)
    if show_image:
        view_w = int(W * 0.60)
        right_w = W - view_w
    else:
        view_w, right_w = W, 0
    view_h = H - title_h
    speed_h = int(0.36 * H) if show_image else int(0.26 * H)
    if not show_image:
        view_h -= speed_h

    ctx = None
    for backend in ("egl", None):
        try:
            ctx = moderngl.create_standalone_context(backend=backend) if backend else moderngl.create_standalone_context()
            break
        except Exception:
            continue
    if ctx is None:
        raise SystemExit("could not create an OpenGL context (EGL)")
    print(f"OpenGL: {ctx.info['GL_RENDERER']}")
    ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)

    msaa = ctx.framebuffer(color_attachments=[ctx.renderbuffer((view_w, view_h), samples=4)],
                           depth_attachment=ctx.depth_renderbuffer((view_w, view_h), samples=4))
    resolve = ctx.framebuffer(color_attachments=[ctx.renderbuffer((view_w, view_h))])

    point_prog = ctx.program(vertex_shader=POINT_VS, fragment_shader=POINT_FS)
    line_prog = ctx.program(vertex_shader=LINE_VS, geometry_shader=LINE_GS, fragment_shader=LINE_FS)

    def vao_for(prog, positions_, colors_):
        data = np.hstack([positions_, colors_]).astype(np.float32)
        vbo = ctx.buffer(data.tobytes())
        return ctx.vertex_array(prog, [(vbo, "3f 3f", "in_pos", "in_color")]), len(data)

    cloud_vao, cloud_n = (vao_for(point_prog, cloud_p, cloud_c) if len(cloud_p) else (None, 0))

    seg_valid = ~gap_break[1:]
    seg_a, seg_b = p[:-1][seg_valid], p[1:][seg_valid]
    seg_speed = 0.5 * (speed[:-1] + speed[1:])[seg_valid]
    seg_color = cmap(np.clip(seg_speed / vmax, 0, 1))[:, :3]
    seg_pos = np.stack([seg_a, seg_b], axis=1).reshape(-1, 3)
    seg_col = np.repeat(seg_color, 2, axis=0)
    trail_vao, _ = vao_for(line_prog, seg_pos, seg_col)
    ghost_vao, _ = vao_for(line_prog, seg_pos, np.full_like(seg_pos, 0.82))
    valid_before = np.concatenate([[0], np.cumsum(seg_valid)])

    marker_buf = ctx.buffer(reserve=4 * 6 * 4)
    marker_vao = ctx.vertex_array(point_prog, [(marker_buf, "3f 3f", "in_pos", "in_color")])
    arrow_buf = ctx.buffer(reserve=2 * 6 * 4)
    arrow_vao = ctx.vertex_array(line_prog, [(arrow_buf, "3f 3f", "in_pos", "in_color")])

    everything = np.vstack([p, cloud_p]) if len(cloud_p) else p
    lo = np.minimum(np.percentile(everything, 0.5, axis=0), p.min(axis=0))
    hi = np.maximum(np.percentile(everything, 99.5, axis=0), p.max(axis=0))
    center = 0.5 * (lo + hi)
    radius = 0.5 * np.linalg.norm(hi - lo)
    distance = radius / np.tan(np.radians(args.fov) / 2) / args.zoom * 1.25
    if view:
        center = np.array(view.get("target", center), dtype=float)
        distance = float(view.get("distance", distance))
        args.azim = view.get("azim", args.azim)
        args.elev = view.get("elev", args.elev)
        args.rotate = view.get("rotate", args.rotate)
        if "fov" in view and abs(view["fov"] - args.fov) > 1e-6:
            args.fov = view["fov"]
        print(f"camera from view: target {np.round(center, 2)}, distance {distance:.2f}, "
              f"azim {args.azim}, elev {args.elev}, rotate {args.rotate}")
    proj = perspective(args.fov, view_w / view_h, distance * 0.01, distance * 10 + radius * 4)
    arrow_len = 0.05 * radius * 2

    speed_grey, speed_blue, sx0, sx1, s_top, s_bottom = make_speed_panel(
        t, np.where(gap_break, np.nan, speed), gaps, vmax, right_w if show_image else W, speed_h, args.unit)
    colorbar = make_colorbar(vmax, args.cmap, args.unit, int(view_h * 0.55))

    f_title = font(int(0.024 * H))
    f_small = font(int(0.015 * H))

    out = Path(args.out) if args.out else Path(args.dir) / f"{args.name}_animation_gpu.mp4"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf),
         "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE)

    image_cache = {}
    start = time.time()
    for i in range(n_frames):
        k = int(frame_index[i])
        now = float(video_time[i])
        is_lost = bool(lost[i])

        azim = np.radians(args.azim + args.rotate * i / max(1, n_frames - 1))
        elev = np.radians(args.elev)
        eye = center + distance * np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
        mvp = (proj @ look_at(eye.astype(np.float32), center.astype(np.float32),
                              np.array([0, 0, 1], np.float32))).astype(np.float32)

        msaa.use()
        ctx.clear(1.0, 1.0, 1.0, 1.0, depth=1.0)
        for prog in (point_prog, line_prog):
            prog["mvp"].write(mvp.T.tobytes())
        line_prog["viewport"].value = (view_w / 2, view_h / 2)

        if cloud_vao is not None:
            point_prog["point_size"].value = args.point_size
            point_prog["round_points"].value = 0
            cloud_vao.render(moderngl.POINTS, vertices=cloud_n)

        line_prog["width"].value = 0.6
        ghost_vao.render(moderngl.LINES)
        n_done = int(valid_before[k])
        if n_done > 0:
            line_prog["width"].value = args.path_width / 2
            trail_vao.render(moderngl.LINES, vertices=2 * n_done)

        ctx.disable(moderngl.DEPTH_TEST)
        head = p[k]
        forward = R_wc[k].apply([0.0, 0.0, 1.0]).astype(np.float32)
        if not is_lost:
            arrow = np.array([[*head, 0.85, 0.1, 0.1], [*(head + forward * arrow_len), 0.85, 0.1, 0.1]], np.float32)
            arrow_buf.write(arrow.tobytes())
            line_prog["width"].value = args.path_width * 0.8
            arrow_vao.render(moderngl.LINES, vertices=2)
        fill = (1.0, 1.0, 1.0) if is_lost else (0.9, 0.1, 0.1)
        markers = np.array([[*head, 0.0, 0.0, 0.0], [*head, *fill]], np.float32)
        point_prog["round_points"].value = 1
        point_prog["point_size"].value = 0.018 * H
        marker_buf.write(markers[0].tobytes())
        marker_vao.render(moderngl.POINTS, vertices=1)
        point_prog["point_size"].value = 0.013 * H
        marker_buf.write(markers[1].tobytes())
        marker_vao.render(moderngl.POINTS, vertices=1)
        ctx.enable(moderngl.DEPTH_TEST)

        ctx.copy_framebuffer(resolve, msaa)
        view = np.frombuffer(resolve.read(components=3), dtype=np.uint8).reshape(view_h, view_w, 3)[::-1]

        frame = Image.new("RGB", (W, H), "white")
        frame.paste(Image.fromarray(view), (0, title_h))
        cb = Image.fromarray(colorbar)
        frame.paste(cb, (view_w - cb.width - 10, title_h + (view_h - cb.height) // 2))
        draw = ImageDraw.Draw(frame)

        clock = datetime.fromtimestamp(t_abs0 + now, tz)
        minutes, seconds = divmod(now, 60)
        status = "" if is_lost else f"{speed[k]:.2f} {args.unit}/s"
        playback = "real time" if abs(speed_factor - 1) < 1e-6 else f"{speed_factor:.0f}x"
        text = (f"{label}    {clock:%d %b %Y  %H:%M:%S}.{clock.microsecond // 100000} {clock:%Z}"
                f"    (+{int(minutes):02d}:{seconds:04.1f})    " + (f"{status}    " if status else "") + f"[{playback}]")
        draw.text((W / 2, title_h / 2), text, fill=(20, 20, 20), font=f_title, anchor="mm")

        if show_image:
            panel_x = view_w
            if raw_stamps is not None:
                j = max(0, int(np.searchsorted(raw_stamps, t_abs0 + now, side="right")) - 1)
                key, root, caption_name, stamp = raw_files[j], raw_roots, raw_files[j], raw_stamps[j]
                caption = f"{caption_name}  (stamp {stamp:.3f})" + ("  (not in this model)" if is_lost else "")
            else:
                key, root = names[k], args.images
                caption = f"{names[k]}  (stamp {t_abs0 + t[k]:.3f})" 
            if key not in image_cache:
                if len(image_cache) > 64:
                    image_cache.clear()
                image_cache[key] = fit_image(load_rgb(root, key), right_w - 60, H - title_h - speed_h - 90)
            img = image_cache[key]
            img_top = title_h + 40
            draw.text((panel_x + right_w / 2, img_top - 8), caption, fill=(40, 40, 40), font=f_small, anchor="mb")
            if img is not None:
                frame.paste(img, (int(panel_x + (right_w - img.width) / 2), img_top))
            speed_x, speed_y = panel_x, H - speed_h
        else:
            speed_x, speed_y = 0, H - speed_h

        panel = speed_grey.copy()
        cursor_x = int(round(sx0 + (sx1 - sx0) * now / max(t[-1], 1e-9)))
        cut = max(int(sx0), min(cursor_x, panel.shape[1]))
        panel[:, :cut] = speed_blue[:, :cut]
        panel_img = Image.fromarray(panel)
        pd = ImageDraw.Draw(panel_img)
        pd.line([(cursor_x, s_top), (cursor_x, s_bottom)], fill=(128, 128, 128) if is_lost else (220, 30, 30), width=2)
        frame.paste(panel_img, (speed_x, speed_y))

        ffmpeg.stdin.write(frame.tobytes())
        if i % 30 == 0 or i == n_frames - 1:
            elapsed = time.time() - start
            eta = elapsed / (i + 1) * (n_frames - i - 1)
            print(f"\r  {i + 1}/{n_frames}  {(i + 1) / max(elapsed, 1e-9):.1f} frames/s  eta {eta:.0f} s",
                  end="", flush=True)

    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
