#!/usr/bin/env python3
# stereo depth from the rectified infra pair -> range per colour pixel -> fit and remove the water
#   I = J exp(-bd z) + Binf (1 - exp(-bb z))      per channel, linear intensity, z in metres
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.optimize import curve_fit

EXT = (".png", ".jpg", ".jpeg")


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def load_rig(path):
    cams = {c["image_prefix"].rstrip("/"): c for c in json.load(open(path))[0]["cameras"]}
    for name in ("infra1", "infra2", "rgb"):
        if name not in cams:
            raise SystemExit(f"{path} has no {name}, water correction needs the tri camera rig")
    k1, k2 = cams["infra1"]["camera_params"][:4], cams["infra2"]["camera_params"][:4]
    R2 = rotation(cams["infra2"]["cam_from_rig_rotation"])
    t2 = np.array(cams["infra2"]["cam_from_rig_translation"])
    if not np.allclose(k1, k2, atol=1e-3) or np.abs(R2 - np.eye(3)).max() > 1e-3 or abs(t2[1]) > 5e-4 or abs(t2[2]) > 5e-4:
        raise SystemExit("infra pair is not rectified, run this on the pinax layout")
    return {"f": k1[0], "cx": k1[2], "cy": k1[3], "baseline": abs(t2[0]),
            "Kc": cams["rgb"]["camera_params"][:4],
            "Rc": rotation(cams["rgb"]["cam_from_rig_rotation"]),
            "tc": np.array(cams["rgb"]["cam_from_rig_translation"])}


def to_linear(img8):
    x = img8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb8(x):
    x = np.clip(x, 0.0, 1.0)
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.round(y * 255.0).astype(np.uint8)


class Ranger:
    def __init__(self, rig, size_rgb, zmin, zmax, min_texture, clahe):
        self.rig, self.size_rgb, self.zmin, self.zmax = rig, size_rgb, zmin, zmax
        self.min_texture, self.clahe = min_texture, clahe
        ndisp = int(np.ceil(rig["f"] * rig["baseline"] / zmin / 16.0)) * 16
        self.sgbm = dict(minDisparity=0, numDisparities=ndisp, blockSize=5, P1=8 * 25, P2=32 * 25,
                         disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                         mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def __call__(self, left, right, mask_left=None):
        rig = self.rig
        if self.clahe > 0:
            # underwater infra images are flat, local contrast is what the matcher needs
            eq = cv2.createCLAHE(clipLimit=self.clahe, tileGridSize=(8, 8))
            left, right = eq.apply(left), eq.apply(right)
        disp = cv2.StereoSGBM_create(**self.sgbm).compute(left, right).astype(np.float32) / 16.0
        valid = disp > 0.5
        # flat or noise-only patches match anything, drop them
        smooth = cv2.GaussianBlur(left.astype(np.float32), (0, 0), 1.5)
        mean = cv2.boxFilter(smooth, -1, (15, 15))
        texture = np.sqrt(np.maximum(cv2.boxFilter(smooth * smooth, -1, (15, 15)) - mean * mean, 0))
        valid &= texture > self.min_texture
        # a real surface is locally consistent, isolated disparities are not
        med = cv2.medianBlur(disp, 5)
        valid &= np.abs(disp - med) < 1.0
        if mask_left is not None:
            valid &= mask_left > 0
        depth = np.where(valid, rig["f"] * rig["baseline"] / np.maximum(disp, 0.5), 0.0)
        valid &= (depth > self.zmin) & (depth < self.zmax)

        # 2x nearest upsample so the forward splat into the bigger colour image leaves no gaps
        s = 2
        depth = cv2.resize(depth, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        valid = cv2.resize(valid.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0
        v, u = np.nonzero(valid)
        z = depth[v, u]
        x = ((u + 0.5) / s - 0.5 - rig["cx"]) / rig["f"] * z
        y = ((v + 0.5) / s - 0.5 - rig["cy"]) / rig["f"] * z
        P = np.stack([x, y, z], 1) @ rig["Rc"].T + rig["tc"]
        fx, fy, cx, cy = rig["Kc"]
        w, h = self.size_rgb
        front = P[:, 2] > 0.05
        P = P[front]
        uc = np.round(fx * P[:, 0] / P[:, 2] + cx).astype(int)
        vc = np.round(fy * P[:, 1] / P[:, 2] + cy).astype(int)
        inside = (uc >= 0) & (uc < w) & (vc >= 0) & (vc < h)
        rng = np.full(h * w, np.inf, np.float32)
        np.minimum.at(rng, vc[inside] * w + uc[inside], np.linalg.norm(P[inside], axis=1).astype(np.float32))
        rng = rng.reshape(h, w)
        measured = np.isfinite(rng)
        rng[~measured] = 0
        return rng, measured


LOW = 8


def to_low(rng, measured):
    h, w = rng.shape
    size = (w // LOW, h // LOW)
    weight = cv2.resize(measured.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    low = cv2.resize(np.where(measured, rng, 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    low = np.where(weight > 0.15, low / np.maximum(weight, 1e-6), 0)
    weight = np.where(weight > 0.15, weight, 0)
    # cells far off their neighbourhood are leftover mismatches
    ok = weight > 0
    if ok.sum() > 20:
        local = cv2.medianBlur(np.where(ok, low, float(np.median(low[ok]))).astype(np.float32), 5)
        bad = ok & (np.abs(low - local) > 0.25 * local)
        weight[bad] = 0
        low[bad] = 0
    return low.astype(np.float16), weight.astype(np.float16)


def fill_low(lows, weights, thumbs, i, temporal, fallback):
    own = lows[i].astype(np.float32)
    w_own = weights[i].astype(np.float32)
    num, den = own * w_own, w_own.copy()
    h, w = own.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for k in range(1, temporal + 1):
        for j in (i - k, i + k):
            if not 0 <= j < len(lows):
                continue
            # the rov moves, so follow the image motion before borrowing a neighbour's range
            flow = cv2.calcOpticalFlowFarneback(thumbs[i], thumbs[j], None, 0.5, 3, 13, 3, 5, 1.1, 0)
            mx, my = gx + flow[..., 0], gy + flow[..., 1]
            wj = weights[j].astype(np.float32)
            w_warp = cv2.remap(wj, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            r_warp = cv2.remap(lows[j].astype(np.float32) * wj, mx, my, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0) / np.maximum(w_warp, 1e-6)
            ok = w_warp > 0.3
            # where this frame has its own depth, a neighbour only counts if it agrees
            ok &= (w_own <= 0) | (np.abs(r_warp - own) < 0.15 * own)
            g = np.where(ok, w_warp * 0.7 / k, 0)
            num += g * r_warp
            den += g
    if den.max() <= 0:
        return np.full(num.shape, fallback, np.float32), 0.0
    # normalised convolution over growing scales, fine scales win wherever they have data
    out_num, out_den = np.zeros_like(num), np.zeros_like(den)
    for level, sigma in enumerate((1, 2, 4, 8, 16, 32, 64)):
        a = 16.0 ** -level
        out_num += a * cv2.GaussianBlur(num, (0, 0), sigma)
        out_den += a * cv2.GaussianBlur(den, (0, 0), sigma)
    filled = np.where(out_den > 1e-12, out_num / np.maximum(out_den, 1e-12), fallback)
    return filled.astype(np.float32), float((w_own > 0).mean())


def upsample(low, guide8, zmin, zmax):
    # fast guided filter, the colour image keeps the range edges where the image has edges
    h, w = guide8.shape[:2]
    guide = cv2.cvtColor(guide8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g = cv2.resize(guide, (low.shape[1], low.shape[0]), interpolation=cv2.INTER_AREA)
    k = (5, 5)
    mg, mp = cv2.blur(g, k), cv2.blur(low, k)
    a = (cv2.blur(g * low, k) - mg * mp) / (cv2.blur(g * g, k) - mg * mg + 2e-3)
    b = mp - a * mg
    a, b = cv2.blur(a, k), cv2.blur(b, k)
    full = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR) * guide + cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    plain = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(np.clip(full, 0.8 * plain, 1.25 * plain), zmin, zmax)


def backscatter(z, binf, bb):
    return binf * (1.0 - np.exp(-bb * z))


def direct(z, j, bd):
    return j * np.exp(-bd * z)


def fit_water(samples_z, samples_rgb, bins):
    order = np.argsort(samples_z)
    z, rgb = samples_z[order], samples_rgb[order]
    edges = np.linspace(0, len(z), bins + 1).astype(int)
    zc = np.array([np.median(z[a:b]) for a, b in zip(edges[:-1], edges[1:])])
    params, curves = [], []
    for c in range(3):
        dark = np.array([np.percentile(rgb[a:b, c], 1) for a, b in zip(edges[:-1], edges[1:])])
        try:
            (binf, bb), _ = curve_fit(backscatter, zc, dark, p0=[max(dark.max(), 1e-3), 0.5],
                                      bounds=([0, 1e-3], [1, 10]))
        except RuntimeError:
            binf, bb = float(dark.max()), 1.0
        sig = np.array([np.median(np.clip(rgb[a:b, c] - backscatter(z[a:b], binf, bb), 0, None))
                        for a, b in zip(edges[:-1], edges[1:])])
        try:
            (j, bd), _ = curve_fit(direct, zc, sig, p0=[max(sig.max(), 1e-3), 0.3], bounds=([0, 0], [10, 10]))
        except RuntimeError:
            j, bd = float(sig.mean()), 0.0
        params.append({"B_inf": float(binf), "beta_B": float(bb), "J_mean": float(j), "beta_D": float(bd)})
        curves.append((dark, sig))
    return params, zc, curves


def plot_fit(path, zc, curves, params):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    zz = np.linspace(zc.min(), zc.max(), 100)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for c, (ax, name) in enumerate(zip(axes, ("red", "green", "blue"))):
        dark, sig = curves[c]
        p = params[c]
        ax.plot(zc, sig, "o", ms=4, color="#2a6f97", label="signal (median)")
        ax.plot(zz, direct(zz, p["J_mean"], p["beta_D"]), lw=2, color="#2a6f97")
        ax.plot(zc, dark, "s", ms=4, color="#c1666b", label="backscatter (dark 1%)")
        ax.plot(zz, backscatter(zz, p["B_inf"], p["beta_B"]), lw=2, color="#c1666b")
        ax.set_title(f"{name}: beta_D {p['beta_D']:.2f}/m, beta_B {p['beta_B']:.2f}/m, B_inf {p['B_inf']:.3f}",
                     fontsize=9)
        ax.set_xlabel("range [m]")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("linear intensity")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work")
    p.add_argument("--fit-frames", type=int, default=300)
    p.add_argument("--samples-per-frame", type=int, default=4000)
    p.add_argument("--bins", type=int, default=24)
    p.add_argument("--zmin", type=float, default=0.3)
    p.add_argument("--clahe", type=float, default=3.0)
    p.add_argument("--zmax", type=float, default=6.0)
    p.add_argument("--max-gain", type=float, default=5.0)
    p.add_argument("--min-texture", type=float, default=3.0)
    p.add_argument("--temporal", type=int, default=3)
    p.add_argument("--no-white-balance", action="store_true")
    p.add_argument("--save-range", action="store_true")
    p.add_argument("--params")
    p.add_argument("--force", action="store_true")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = p.parse_args()

    rig = load_rig(os.path.join(args.work, "rig_config.json"))
    src = {n: os.path.join(args.work, "images", n) for n in ("infra1", "infra2", "rgb")}
    frames = sorted(f for f in os.listdir(src["rgb"]) if f.lower().endswith(EXT))
    first = cv2.imread(os.path.join(src["rgb"], frames[0]))
    ranger = Ranger(rig, (first.shape[1], first.shape[0]), args.zmin, args.zmax, args.min_texture, args.clahe)

    def load_mask(name):
        path = os.path.join(args.work, "masks", f"{name}_mask.png")
        return cv2.imread(path, 0) if os.path.isfile(path) else None
    mask_left, mask_rgb = load_mask("infra1"), load_mask("rgb")

    def frame_range(name):
        left = cv2.imread(os.path.join(src["infra1"], name), 0)
        right = cv2.imread(os.path.join(src["infra2"], name), 0)
        return ranger(left, right, mask_left)

    out_dir = os.path.join(args.work, "water")
    os.makedirs(out_dir, exist_ok=True)

    fit_set = set(frames[::max(1, len(frames) // args.fit_frames)])
    if args.save_range:
        os.makedirs(os.path.join(out_dir, "range"), exist_ok=True)

    def first_pass(name):
        rng, measured = frame_range(name)
        grey = cv2.imread(os.path.join(src["rgb"], name), 0)
        thumb = cv2.equalizeHist(cv2.resize(grey, (grey.shape[1] // LOW, grey.shape[0] // LOW),
                                            interpolation=cv2.INTER_AREA))
        if mask_rgb is not None:
            measured &= mask_rgb > 0
        if args.save_range:
            cv2.imwrite(os.path.join(out_dir, "range", name),
                        np.where(measured, np.clip(rng * 1000, 0, 65535), 0).astype(np.uint16))
        return to_low(rng, measured) + (thumb,)

    with ThreadPoolExecutor(args.workers) as pool:
        passed = list(pool.map(first_pass, frames))
    lows, weights, thumbs = [p[0] for p in passed], [p[1] for p in passed], [p[2] for p in passed]
    index = {name: i for i, name in enumerate(frames)}
    coverage = np.array([float((w > 0).mean()) for w in weights])
    with_depth = [l[w > 0] for l, w in zip(lows, weights) if (w > 0).any()]
    if not with_depth:
        raise SystemExit("stereo depth failed on every frame")
    typical = float(np.median(np.concatenate(with_depth).astype(np.float32)))
    print(f"stereo depth: median coverage {100 * np.median(coverage):.0f}%, "
          f"{int((coverage < 0.05).sum())}/{len(frames)} frames with almost none, typical range {typical:.2f} m")

    with open(os.path.join(out_dir, "coverage.csv"), "w") as f:
        f.write("index,frame,coverage\n")
        f.writelines(f"{i},{n},{c:.4f}\n" for i, (n, c) in enumerate(zip(frames, coverage)))
    # stretches of the dive where stereo sees a surface, those are the parts worth processing
    k = 15
    padded = np.pad(coverage, k // 2, mode="edge")
    smooth = np.array([np.median(padded[i:i + k]) for i in range(len(coverage))])
    good, runs, start = smooth >= 0.15, [], None
    for i, g in enumerate(list(good) + [False]):
        if g and start is None:
            start = i
        elif not g and start is not None:
            if i - start >= 40:
                runs.append((start, i - 1, float(np.median(coverage[start:i]))))
            start = None
    if runs and len(runs) > 1 or (runs and runs[0][1] - runs[0][0] + 1 < len(frames)):
        print("stretches with stereo depth (first:last index, frames, median coverage):")
        for a, b, c in sorted(runs, key=lambda r: r[0] - r[1])[:8]:
            print(f"  {a}:{b + 1}  {b - a + 1} frames  {100 * c:.0f}%   {frames[a]} .. {frames[b]}")

    if (np.median(coverage) < 0.10 or (coverage < 0.05).mean() > 0.4) and not args.force:
        raise SystemExit("stereo depth is far too sparse over the whole dive, nothing written. "
                         "process one of the stretches above with SLICE=first:last (--force to go on anyway)")

    if args.params:
        params = json.load(open(args.params))["channels"]
    else:
        # sample every pixel, not only the ones stereo liked, or the textured bright spots bias the fit
        def sample(name):
            i = index[name]
            if coverage[i] < 0.3:
                return None
            img8 = cv2.imread(os.path.join(src["rgb"], name))
            low, _ = fill_low(lows, weights, thumbs, i, args.temporal, typical)
            rng = upsample(low, img8, args.zmin, args.zmax)
            ok = np.ones(rng.shape, bool) if mask_rgb is None else mask_rgb > 0
            v, u = np.nonzero(ok)
            pick = np.random.default_rng(i).choice(len(v), min(args.samples_per_frame, len(v)), replace=False)
            return rng[v[pick], u[pick]], to_linear(img8[..., ::-1])[v[pick], u[pick]]

        with ThreadPoolExecutor(args.workers) as pool:
            got = [g for g in pool.map(sample, sorted(fit_set)) if g is not None]
        if len(got) < 5:
            raise SystemExit("too few frames with stereo depth to fit the water")
        z = np.concatenate([g[0] for g in got])
        rgb = np.concatenate([g[1] for g in got])
        lo, hi = np.percentile(z, [5, 95])
        print(f"fit on {len(got)}/{len(fit_set)} frames, {len(z)} samples, range 5-95%: {lo:.2f} to {hi:.2f} m")
        if hi - lo < 0.5:
            print("WARN   less than 0.5 m of range spread, the attenuation is poorly constrained")
        params, zc, curves = fit_water(z, rgb, args.bins)

        # this fit assumes the average surface colour is the same at every range. two halves of the dive
        # should then agree, if they do not the numbers are not to be trusted
        stable = True
        if len(got) >= 20:
            half = len(got) // 2
            halves = []
            for part in (got[:half], got[half:]):
                zp, cp = np.concatenate([g[0] for g in part]), np.concatenate([g[1] for g in part])
                halves.append([c["beta_D"] for c in fit_water(zp, cp, max(8, args.bins // 2))[0]])
            print("beta_D first half / second half / all: "
                  + "  ".join(f"{a:.2f}/{b:.2f}/{c['beta_D']:.2f}" for a, b, c in zip(halves[0], halves[1], params)))
            stable = all(abs(a - b) <= 0.15 + 0.5 * c["beta_D"] for a, b, c in zip(halves[0], halves[1], params))
            if not stable:
                print("WARN   the two halves disagree, the attenuation fit is unreliable on this footage. "
                      "check water_fit.png, or pass known values with --params")
        json.dump({"model": "I = J exp(-beta_D z) + B_inf (1 - exp(-beta_B z)), linear rgb, z in metres",
                   "halves_agree": bool(stable), "range_5_95": [float(lo), float(hi)], "channels": params},
                  open(os.path.join(out_dir, "water_params.json"), "w"), indent=2)
        plot_fit(os.path.join(out_dir, "water_fit.png"), zc, curves, params)

    for name, c in zip("RGB", params):
        print(f"{name}: beta_D {c['beta_D']:.3f} /m  beta_B {c['beta_B']:.3f} /m  B_inf {c['B_inf']:.4f}")

    binf = np.array([c["B_inf"] for c in params], np.float32)
    bb = np.array([c["beta_B"] for c in params], np.float32)
    bd = np.array([c["beta_D"] for c in params], np.float32)
    jm = np.array([c["J_mean"] for c in params], np.float32)
    wb = np.ones(3, np.float32) if args.no_white_balance or jm.min() <= 0 else jm.mean() / jm

    dst_root = os.path.join(args.work, "images_water")
    os.makedirs(os.path.join(dst_root, "rgb"), exist_ok=True)
    # colmap does not walk into linked folders, so link every file
    for n in ("infra1", "infra2"):
        folder = os.path.join(dst_root, n)
        if os.path.islink(folder):
            os.remove(folder)
        os.makedirs(folder, exist_ok=True)
        for f in os.listdir(src[n]):
            link = os.path.join(folder, f)
            if not os.path.lexists(link):
                os.symlink(os.path.join("..", "..", "images", n, f), link)
    def correct(name):
        img8 = cv2.imread(os.path.join(src["rgb"], name))
        low, own = fill_low(lows, weights, thumbs, index[name], args.temporal, typical)
        z = upsample(low, img8, args.zmin, args.zmax)[..., None]
        lin = to_linear(img8[..., ::-1])
        gain = np.minimum(np.exp(bd * z), args.max_gain)
        out = np.clip(lin - binf * (1.0 - np.exp(-bb * z)), 0, None) * gain * wb
        cv2.imwrite(os.path.join(dst_root, "rgb", name), to_srgb8(out)[..., ::-1])
        return own

    with ThreadPoolExecutor(args.workers) as pool:
        own = np.array(list(pool.map(correct, frames)))
    print(f"corrected {len(frames)} colour images into {dst_root}/rgb, "
          f"{int((own < 0.05).sum())} of them from neighbouring frames or the typical range")


if __name__ == "__main__":
    main()
